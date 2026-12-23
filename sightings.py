"""Works through each new clip and keeps the daily totals."""

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone

from aiohttp import ClientSession, ClientTimeout

LOG = logging.getLogger("dashboard")
KEEP_DAYS = 90
SHOW_DAYS = 2  # today and yesterday; older clips aren't checked
VISIT_GAP = 180  # clips on one camera this close together (seconds) are one visit
TRIES = 3
KINDS = ("adults", "children", "unclear", "pets")


def when(text):
    """ISO text to a timestamp; Blink's times are UTC. None if unreadable."""
    try:
        moment = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def visits(records):
    """Merge clips recorded close together, so someone lingering counts once."""
    merged, latest = [], {}
    for record in sorted(records, key=lambda r: r["at"]):
        previous = latest.get(record["camera"])
        if previous and record["at"] - previous["last"] <= VISIT_GAP:
            previous["last"] = record["at"]
            # take the people from the clip showing the most, clearest ages first
            def rank(r):
                people = r["adults"] + r["children"] + r["unclear"]
                return people, -r["unclear"]

            if rank(record) > rank(previous):
                for kind in ("adults", "children", "unclear"):
                    previous[kind] = record[kind]
            previous["pets"] = max(previous["pets"], record["pets"])
        else:
            visit = {**record, "last": record["at"]}
            latest[record["camera"]] = visit
            merged.append(visit)
    return merged


def window_start(now):
    """Local midnight at the start of the oldest day shown."""
    first = datetime.fromtimestamp(now).date() - timedelta(SHOW_DAYS - 1)
    return datetime(first.year, first.month, first.day).timestamp()


def daily(records, now):
    """Totals for each local calendar day shown, newest first."""
    totals = {}
    for visit in visits(records):
        day = datetime.fromtimestamp(visit["at"]).date()
        row = totals.setdefault(day, dict.fromkeys(KINDS, 0))
        for kind in KINDS:
            row[kind] += visit[kind]
    today = datetime.fromtimestamp(now).date()
    days = [today - timedelta(n) for n in range(SHOW_DAYS)]
    result = []
    for day in days:
        row = totals.get(day, dict.fromkeys(KINDS, 0))
        people = row["adults"] + row["children"] + row["unclear"]
        result.append({"date": day.isoformat(), "people": people, **row})
    return result


class Sightings:
    def __init__(self, folder, read, write):
        self.file = folder / "sightings.json"
        self.models = folder / "models"
        self.write = write
        self.done = read(self.file, {})  # clip key -> counts, or {"failed": true}
        self.waiting = {}  # clip key -> clip
        self.tries = {}
        self.detector = None
        self.note = None
        self.setup_error = False

    @staticmethod
    def key(clip):
        at = when(clip["time"])
        return None if at is None else f"{clip['camera']}|{int(at)}"

    def offer(self, clips):
        """Queue any clip that hasn't been checked yet."""
        start = window_start(time.time())
        for clip in clips:
            key = self.key(clip)
            if key and when(clip["time"]) >= start and key not in self.done:
                self.waiting[key] = clip

    def clear_queue(self):
        self.waiting, self.tries = {}, {}

    def summary(self, now=None):
        now = now or time.time()
        start = window_start(now)
        records = [r for r in self.done.values() if "at" in r]
        return {
            "days": daily(records, now),
            "waiting": len(self.waiting),
            "failed": sum(
                "failed" in r and r["seen"] >= start for r in self.done.values()
            ),
            "note": self.note,
        }

    async def prepare(self):
        """Load the detector, downloading its models the first time."""
        try:
            import detect
        except ImportError as err:
            LOG.warning("Counting is off: %r", err)
            self.note = (
                "Counting needs a few more parts. Stop the app, run the install "
                "command from the README again, then restart."
            )
            self.setup_error = True
            return False
        try:
            for name, (url, checksum) in detect.MODELS.items():
                path = self.models / name
                if path.exists() and await asyncio.to_thread(detect.digest, path) == checksum:
                    continue
                await self.download(url, path, checksum, detect.digest)
        except Exception as err:
            LOG.warning("Model download failed: %r", err)
            self.note = "Couldn't download the detection models. Trying again shortly."
            return False
        try:
            self.detector = await asyncio.to_thread(detect.Detector, self.models)
        except Exception as err:
            LOG.warning("Counting is off: %r", err)
            self.note = "The detection models couldn't start on this computer."
            self.setup_error = True
            return False
        self.note = None
        return True

    async def download(self, url, path, checksum, digest):
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        part = path.with_suffix(".part")
        limits = ClientTimeout(total=None, connect=30, sock_read=60)
        async with ClientSession(timeout=limits, trust_env=True) as http:
            async with http.get(url) as response:
                response.raise_for_status()
                size, got = response.content_length or 0, 0
                with open(part, "wb") as out:
                    async for chunk in response.content.iter_chunked(1 << 18):
                        out.write(chunk)
                        got += len(chunk)
                        share = f" {got * 100 // size}%" if size else ""
                        self.note = f"First-time setup: downloading detection models{share}."
        if await asyncio.to_thread(digest, part) != checksum:
            part.unlink()
            raise ValueError(f"{path.name} did not match its checksum")
        part.replace(path)

    async def step(self, fetch):
        """Check one clip, newest first. Returns False if there was nothing to do."""
        start = window_start(time.time())  # moves on at midnight
        self.waiting = {
            k: c for k, c in self.waiting.items() if when(c["time"]) >= start
        }
        if self.setup_error or not self.waiting:
            return False
        if not self.detector and not await self.prepare():
            return False
        if not self.waiting:
            return False
        fewest = min(self.tries.get(k, 0) for k in self.waiting)
        key = max(
            (k for k in self.waiting if self.tries.get(k, 0) == fewest),
            key=lambda k: when(self.waiting[k]["time"]),
        )
        clip = self.waiting[key]
        at = when(clip["time"])
        try:
            _, data = await fetch(clip)
            counts = await asyncio.to_thread(self.detector.count_video, data)
            record = {"at": at, "camera": clip["camera"], **counts}
        except Exception as err:
            LOG.warning("Couldn't check a clip: %r", err)
            self.tries[key] = self.tries.get(key, 0) + 1
            if self.tries[key] < TRIES:
                return False  # pause before trying anything else
            record = {"failed": True, "seen": at}
        self.waiting.pop(key, None)
        self.tries.pop(key, None)
        oldest = time.time() - KEEP_DAYS * 86400
        self.done[key] = record
        self.done = {
            k: r for k, r in self.done.items() if r.get("at", r.get("seen", 0)) > oldest
        }
        self.write(self.file, self.done)
        return True
