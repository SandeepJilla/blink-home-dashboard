"""Count adults, children and pets in a video clip, entirely on this computer.

Two public models do the work, downloaded once (about 125 MB):
  YOLOX-s (Apache 2.0) finds people, cats and dogs in a frame.
  CLIP ViT-B/32 (MIT) judges whether a person looks like an adult or a child.
No faces are recognised and nobody is identified.
"""

import hashlib
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODELS = {
    "yolox_s.onnx": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
    "clip_vision.onnx": (
        "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/"
        "6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_quantized.onnx",
        "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    ),
}
# "looks like a child" minus "looks like an adult", as a CLIP text direction
AGE = np.fromfile(Path(__file__).parent / "age_direction.bin", "<f4")
ADULT_BELOW, CHILD_ABOVE = 0.007, 0.013  # in between counts as unclear

PERSON = 0  # COCO class numbers
# cat, dog, and what they get mistaken for from above: horse, sheep, cow, bear
PETS = (15, 16, 17, 18, 19, 21)
MIN_SCORE, MIN_PET_SCORE = 0.45, 0.3
MIN_AGE_HEIGHT = 50  # pixels; smaller people are too blurry to judge
FRAMES_PER_SECOND = 3
MAX_FRAMES = 180

SIZE = 640
MEAN = np.array([0.48145466, 0.4578275, 0.40821073])
STD = np.array([0.26862954, 0.26130258, 0.27577711])


def digest(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(
            hashlib, "file_digest"
        ) else hashlib.sha256(handle.read()).hexdigest()


def steady(counts):
    """The highest count seen in at least two frames, so one bad frame is ignored."""
    ranked = sorted(counts, reverse=True)
    return ranked[1] if len(ranked) > 1 else sum(ranked)


def inside(box, other):
    """The share of `box` that lies within `other`."""
    x, y, w, h = box
    a, b, c, d = other
    across = max(0, min(x + w, a + c) - max(x, a))
    down = max(0, min(y + h, b + d) - max(y, b))
    return across * down / (w * h)


class Detector:
    def __init__(self, folder):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2  # leave the computer usable
        self.finder, self.ager = (
            ort.InferenceSession(
                str(Path(folder) / name), options, providers=["CPUExecutionProvider"]
            )
            for name in MODELS
        )
        grids, steps = [], []
        for step in (8, 16, 32):
            side = SIZE // step
            rows, cols = np.mgrid[:side, :side]
            grids.append(np.stack([cols, rows], -1).reshape(-1, 2))
            steps.append(np.full((side * side, 1), step))
        self.grid, self.step = np.concatenate(grids), np.concatenate(steps)

    def find(self, frame):
        """Return [(class, box)] with box = x, y, width, height."""
        height, width = frame.shape[:2]
        scale = SIZE / max(height, width)
        small = cv2.resize(frame, (round(width * scale), round(height * scale)))
        square = np.full((SIZE, SIZE, 3), 114, np.uint8)
        square[: small.shape[0], : small.shape[1]] = small
        out = self.finder.run(
            None, {"images": square.transpose(2, 0, 1)[None].astype(np.float32)}
        )[0][0]
        scores = out[:, 5:] * out[:, 4:5]
        kinds, best = scores.argmax(1), scores.max(1)
        keep = ((kinds == PERSON) & (best > MIN_SCORE)) | (
            np.isin(kinds, PETS) & (best > MIN_PET_SCORE)
        )
        size = np.exp(out[keep, 2:4]) * self.step[keep]
        corner = (out[keep, :2] + self.grid[keep]) * self.step[keep] - size / 2
        boxes = np.concatenate([corner, size], 1) / scale
        # cats and dogs share a group, so one pet isn't counted as both
        groups = (kinds[keep] != PERSON).astype(int)
        if not len(boxes):
            return []
        chosen = cv2.dnn.NMSBoxesBatched(
            boxes.tolist(), best[keep].tolist(), groups.tolist(), MIN_PET_SCORE, 0.5
        )
        chosen = np.ravel(chosen)
        people = [boxes[i] for i in chosen if groups[i] == 0]
        sure = best[keep]
        return [
            (int(groups[i]), boxes[i])
            for i in chosen
            # a faint "pet" lying within a person is usually their bag or clothes
            if groups[i] == 0
            or sure[i] > MIN_SCORE
            or not any(inside(boxes[i], person) > 0.7 for person in people)
        ]

    def childlike(self, frame, box):
        """Higher means more like a child."""
        x, y, w, h = box
        height, width = frame.shape[:2]
        crop = frame[
            int(max(0, y - h * 0.05)) : int(min(height, y + h * 1.05)),
            int(max(0, x - w * 0.05)) : int(min(width, x + w * 1.05)),
        ]
        side = max(crop.shape[:2])
        square = np.full((side, side, 3), 114, np.uint8)
        top, left = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
        square[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
        image = cv2.resize(square, (224, 224), interpolation=cv2.INTER_CUBIC)
        pixels = ((image[:, :, ::-1] / 255.0 - MEAN) / STD).transpose(2, 0, 1)
        out = self.ager.run(None, {"pixel_values": pixels[None].astype(np.float32)})
        vector = out[0][0]
        return float(vector @ AGE / np.linalg.norm(vector))

    def count(self, frames):
        """Count who appears, from the frame with the most people at once."""
        people, pets, ages = [], [], {}
        for frame in frames:
            found = self.find(frame)
            boxes = [box for group, box in found if group == 0]
            people.append(len(boxes))
            pets.append(len(found) - len(boxes))
            if boxes and min(box[3] for box in boxes) >= MIN_AGE_HEIGHT:
                ages.setdefault(len(boxes), []).append(
                    sorted(self.childlike(frame, box) for box in boxes)
                )
        total = steady(people)
        # average each person's score over the frames that show everyone
        scores = np.mean(ages[total], 0) if total and total in ages else []
        adults = int(sum(score < ADULT_BELOW for score in scores))
        children = int(sum(score > CHILD_ABOVE for score in scores))
        return {
            "adults": adults,
            "children": children,
            "unclear": total - adults - children,
            "pets": steady(pets),
        }

    def count_video(self, data):
        handle, path = tempfile.mkstemp(suffix=".mp4")
        try:
            with os.fdopen(handle, "wb") as out:
                out.write(data)
            return self.count(read_frames(path))
        finally:
            os.unlink(path)


def read_frames(path):
    video = cv2.VideoCapture(path)
    try:
        rate = video.get(cv2.CAP_PROP_FPS)
        gap = max(1, round((rate if 1 <= rate <= 120 else 24) / FRAMES_PER_SECOND))
        index = given = 0
        while given < MAX_FRAMES and video.grab():
            if index % gap == 0:
                ok, frame = video.retrieve()
                if ok:
                    given += 1
                    yield frame
            index += 1
        if not given:
            raise ValueError("no readable frames in the video")
    finally:
        video.release()
