"""Blink dashboard: a local web page showing battery, location and sensors.

    python app.py          your real cameras
    python app.py --demo   made-up cameras, no Blink account needed

Only listens on this computer (127.0.0.1). Blink has no official API; this
uses the community library blinkpy.
"""

import argparse
import asyncio
import contextlib
import json
import logging
import math
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout, web
from blinkpy import api
from blinkpy.auth import Auth, BlinkTwoFARequiredError
from blinkpy.blinkpy import Blink

from sightings import Sightings, when

HERE = Path(__file__).parent
DATA = Path(os.environ.get("BLINK_DASHBOARD_DATA", Path.home() / ".blink-dashboard"))
COUNT_PAUSE = 15  # seconds between looks for uncounted clips when idle
POLL_SECONDS = 60  # how often Blink is asked; much faster risks being throttled
MIN_REFRESH_GAP = 15  # for the "Refresh now" button
VIDEO_TIMEOUT = 90
HISTORY_DAYS = 7  # how far back to look for clips at startup
MAX_PAGES = 20  # of the clip list, about 200 clips each
LOG = logging.getLogger("dashboard")

WIRED = {"owl", "hawk", "superior"}  # Mini, Mini 2, Wired Floodlight


# ---------- small helpers ----------


def read_json(path, default):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default
    except (OSError, ValueError) as err:
        LOG.warning("Ignoring unreadable %s: %s", path, err)
        return default


def write_private(path, data):
    """Write JSON atomically, readable by this user only."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(data, handle, indent=2)
    tmp.replace(path)


def number(value):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    return value if ok else None


def newest(clips):
    """The most recent of some {"time": ISO text, ...} clips, or None."""

    return max(
        (clip for clip in clips if clip),
        key=lambda clip: when(clip["time"]) or 0,
        default=None,
    )


def describe(name, camera, system, home, clip=None):
    """Turn a blinkpy camera into the plain dict the page uses.

    `home` is the camera's entry on Blink's home screen response, which fills
    gaps for models that leave a value out of their own details.
    """
    home = home or {}
    signals = home.get("signals") or {}
    wired = camera.product_type in WIRED

    raw = str(camera.battery_state or home.get("battery") or "").lower()
    if wired:
        battery = "wired"
    elif raw in ("ok", "low"):
        battery = raw
    else:
        battery = "unknown"

    volts = None if wired else number(camera.battery_voltage)
    status = str(home.get("status") or camera.status or "").lower()
    online = {"done": True, "online": True, "offline": False}.get(status)

    temp = number(camera.temperature_calibrated)
    if temp is None:
        temp = number(camera.temperature)
    if temp is None:
        temp = number(signals.get("temp"))

    # Blink sends either dBm (negative) or a bar count (0-5).
    wifi = number(camera.wifi_strength)
    dbm = wifi if wifi is not None and wifi < 0 else None
    bars = number(signals.get("wifi"))
    if bars is None and dbm is None:
        bars = wifi

    enabled = camera.motion_enabled
    return {
        "id": camera.camera_id or name,
        "name": name,
        "system": system.name,
        "model": camera.product_type,
        "online": online,
        "battery": battery,
        "volts": round(volts / 100, 2) if volts else None,
        "temp_f": temp,
        "wifi_dbm": dbm,
        "wifi_bars": bars,
        "motion_enabled": enabled if isinstance(enabled, bool) else None,
        "motion_now": bool(camera.motion_detected),
        "last_motion": clip["time"] if clip else None,
        "armed": system.arm,
    }


# ---------- where the data comes from ----------


class SavedSessionAuth(Auth):
    """Never replay a login without a password.

    blinkpy falls back to a full login when a token refresh fails. With no
    password that can only fail, and repeating it could lock the account.
    """

    async def _oauth_login_flow(self):
        if not self.data.get("password"):
            return False
        return await super()._oauth_login_flow()


class UserError(Exception):
    """A problem worth showing to the person as is."""


class BlinkSource:
    demo = False

    def __init__(self):
        self.session_file = DATA / "session.json"
        self.locations_file = DATA / "locations.json"
        self.locations = read_json(self.locations_file, {})
        self.state = "connecting"  # connecting, login, code, ok
        self.message = None
        self.error = None
        self.updated = None
        self.cameras = []
        self.blink = None
        self.http = None
        self.clips = {}  # camera name -> its newest clip
        self.video = None  # the last one fetched: (camera id, time, type, bytes)
        self.last_try = 0
        self.lock = asyncio.Lock()
        self.checked_to = None  # clips in the cloud are listed up to this time
        self.sightings = Sightings(DATA, read_json, write_private)

    # -- background loop

    async def run(self):
        await asyncio.gather(self.watch(), self.count())

    async def watch(self):
        while True:
            async with self.lock:
                await self.tick()
            await asyncio.sleep(POLL_SECONDS)

    async def count(self):
        """Check clips for people and pets, one at a time, in the background."""
        while True:
            busy = False
            if self.state == "ok" and not self.error:
                try:
                    busy = await self.sightings.step(self.fetch_locked)
                except Exception:
                    LOG.exception("Counting failed")
            await asyncio.sleep(1 if busy else COUNT_PAUSE)

    async def fetch_locked(self, clip):
        async with self.lock:
            return await self.fetch(clip)

    async def tick(self):
        if self.state == "ok":
            await self.poll()
        elif self.state != "code":
            await self.restore()

    async def restore(self):
        saved = read_json(self.session_file, None)
        if not saved:
            self.state = "login"
            return
        try:
            await self.open(saved)
            await self.blink.auth.startup()
            await self.finish()
        except Exception as err:  # blinkpy raises many kinds
            LOG.warning("Could not restore session: %r", err)
            self.state = "login"
            self.message = (
                "Couldn't reconnect to Blink with your saved sign-in. "
                "Trying again every minute, or sign in again."
            )

    async def poll(self):
        self.last_try = time.monotonic()
        try:
            auth = self.blink.auth
            if auth.expiration_date and auth.expiration_date - time.time() < 300:
                await auth.startup()
                self.save_session()
            await self.blink.refresh(force=True)
            for system in self.blink.sync.values():
                if system.camera_list and not system.cameras:
                    await system.start()  # it didn't answer at sign-in
            await self.load_clips()
            self.collect()
        except Exception as err:
            LOG.warning("Refresh failed: %r", err)
            self.error = "Couldn't reach Blink. Showing the last known values."

    # -- signing in

    async def open(self, login):
        await self.close()
        self.http = ClientSession(timeout=ClientTimeout(total=60))
        self.blink = Blink(session=self.http)
        self.blink.auth = SavedSessionAuth(
            login, no_prompt=True, session=self.http, callback=self.save_session
        )

    async def close(self):
        if self.http:
            await self.http.close()
        self.http = self.blink = None

    async def login(self, username, password):
        async with self.lock:
            self.message = None
            try:
                await self.open({"username": username, "password": password})
                await self.blink.auth.startup()
                await self.finish()
            except BlinkTwoFARequiredError:
                self.state = "code"
            except (ClientError, TimeoutError) as err:
                self.state = "login"
                raise UserError("Couldn't reach Blink. Check your connection.") from err
            except UserError:
                self.state = "login"
                raise
            except Exception as err:
                LOG.warning("Login failed: %r", err)
                self.state = "login"
                raise UserError(
                    "Blink didn't accept that sign-in. Check the email and password."
                ) from err

    async def code(self, code):
        async with self.lock:
            if self.state != "code":
                raise UserError("Start by signing in again.")
            try:
                accepted = await self.blink.auth.complete_2fa_login(code)
            except (ClientError, TimeoutError) as err:
                raise UserError("Couldn't reach Blink. Try the code again.") from err
            if not accepted:
                raise UserError("Blink didn't accept that code. Try again.")
            try:
                await self.finish()
            except Exception:
                self.state = "login"
                raise

    async def finish(self):
        """Signed in: remember the tokens (never the password), load cameras."""
        blink = self.blink
        blink.auth.data["password"] = None
        self.save_session()
        try:
            blink.setup_urls()
            await blink.get_homescreen()
            blink.last_refresh = int(time.time())
            if not await blink.setup_post_verify():
                raise RuntimeError("setup did not complete")
            self.clips, self.checked_to = {}, None
            self.sightings.clear_queue()
            await self.load_clips()
        except Exception as err:
            LOG.warning("Setup failed: %r", err)
            raise UserError(
                "Signed in, but Blink didn't return your cameras. Try again shortly."
            ) from err
        self.collect()
        self.state = "ok"
        self.message = None

    async def logout(self):
        async with self.lock:
            self.session_file.unlink(missing_ok=True)
            await self.close()
            self.state = "login"
            self.message = self.error = self.updated = None
            self.cameras = []
            self.clips = {}
            self.video = None
            self.sightings.clear_queue()

    def save_session(self):
        data = dict(self.blink.auth.login_attributes)
        data.pop("password", None)
        data.pop("username", None)
        write_private(self.session_file, data)

    # -- reading

    async def load_clips(self):
        """List cloud clips added since last time (at first, the past week)."""
        started = time.time()
        # overlap a little: a clip is listed only after it finishes uploading
        since = (
            self.checked_to - 900 if self.checked_to else started - HISTORY_DAYS * 86400
        )
        found, page_key = [], None
        for _ in range(MAX_PAGES):
            page = await api.request_clips(self.blink, since, page_key)
            if page is None:
                return  # try the same stretch again next time
            found += [
                {
                    "camera": clip.get("device_name"),
                    "time": clip.get("created_at"),
                    "path": clip["media"],
                }
                for clip in page["media"]
                if not clip.get("deleted")
            ]
            if page["pagination_key"] in (None, page_key):
                break
            page_key = page["pagination_key"]
        self.checked_to = started
        for clip in found:
            self.clips[clip["camera"]] = newest([clip, self.clips.get(clip["camera"])])
        self.sightings.offer(found)

    def newest_clip(self, name, system):
        """Look at the USB stick, then this refresh's clips, then earlier ones."""
        stored = [
            {
                "camera": name,
                "time": item.created_at.isoformat(),
                "item": item,
                "system": system,
            }
            for item in system._local_storage["manifest"]
            if item.name == name
        ]
        week_ago = time.time() - HISTORY_DAYS * 86400
        self.sightings.offer(c for c in stored if (when(c["time"]) or 0) > week_ago)
        recent = [
            {"camera": name, "time": record["time"], "path": record["clip"]}
            for record in system.last_records.get(name, [])
        ]
        return newest([*stored, *recent, self.clips.get(name)])

    def collect(self):
        home = {}
        for kind in ("cameras", "owls", "doorbells"):
            for item in self.blink.homescreen.get(kind) or []:
                home[str(item.get("id"))] = item
        self.cameras = []
        for system in self.blink.sync.values():
            for name, camera in system.cameras.items():
                clip = self.clips[name] = self.newest_clip(name, system)
                details = home.get(str(camera.camera_id))
                self.cameras.append(describe(name, camera, system, details, clip))
        self.updated = time.time()
        silent = [s.name for s in self.blink.sync.values() if not s.available]
        self.error = (
            f"Blink system {', '.join(silent)} isn't responding, so its "
            "readings may be old or missing."
            if silent
            else None
        )

    async def refresh(self):
        async with self.lock:
            if self.state == "ok" and (
                time.monotonic() - self.last_try >= MIN_REFRESH_GAP
            ):
                await self.poll()

    async def last_video(self, camera_id):
        """Return (content type, bytes) of a camera's newest clip."""
        async with self.lock:
            camera = next((c for c in self.cameras if c["id"] == camera_id), None)
            clip = self.clips.get(camera["name"]) if camera else None
            if not clip:
                raise UserError("There's no recent video for this camera.")
            if not self.video or self.video[:2] != (camera_id, clip["time"]):
                try:
                    kind, data = await self.fetch(clip)
                except UserError:
                    raise
                except Exception as err:
                    LOG.warning("Video failed: %r", err)
                    raise UserError("Couldn't get the video from Blink.") from err
                self.video = (camera_id, clip["time"], kind, data)
            return self.video[2:]

    async def fetch(self, clip):
        tries = 1
        if item := clip.get("item"):
            # On a USB stick: ask the sync module to upload it, then wait for it.
            path = item.url(clip["system"]._local_storage["last_manifest_id"])
            await item.prepare_download(self.blink)
            tries = 4
        else:
            path = clip["path"]
        for attempt in range(tries):
            if attempt:
                await asyncio.sleep(3)
            auth = self.blink.auth
            response = await auth.query(
                url=self.blink.urls.base_url + path,
                headers=auth.header,
                json_resp=False,
                timeout=VIDEO_TIMEOUT,
            )
            if response is not None and response.status == 200:
                data = await response.read()
                if data and response.content_type != "application/json":
                    return "video/mp4", data
        raise UserError(
            "Blink didn't send the video. It may have been deleted, "
            "or the sync module may be busy. Try again in a minute."
        )

    def set_location(self, camera_id, text):
        self.locations[camera_id] = text
        write_private(self.locations_file, self.locations)

    def snapshot(self):
        return {
            "state": self.state,
            "demo": self.demo,
            "message": self.message,
            "error": self.error,
            "updated": self.updated,
            "sightings": self.sightings.summary() if self.state == "ok" else None,
            "cameras": [
                {**camera, "location": self.locations.get(camera["id"], "")}
                for camera in self.cameras
            ],
        }


class DemoSource(BlinkSource):
    """Made-up cameras whose readings drift, for trying the page out."""

    demo = True

    def __init__(self):
        super().__init__()
        self.state = "ok"
        self.locations = {"1": "Front porch", "2": "Garage", "3": "Living room"}

    async def run(self):
        await asyncio.Event().wait()

    async def login(self, username, password):
        self.state = "ok"

    async def code(self, code):
        self.state = "ok"

    async def logout(self):
        self.state = "login"

    async def refresh(self):
        pass

    async def last_video(self, camera_id):
        return "video/webm", (HERE / "static" / "demo.webm").read_bytes()

    def set_location(self, camera_id, text):
        self.locations[camera_id] = text

    def snapshot(self):
        now = time.time()
        wave = math.sin(now / 20)
        moving = now % 40 < 10
        motion = now - now % 40

        def cam(cid, name, model, **values):
            return {
                "id": cid, "name": name, "system": "Home", "model": model,
                "online": True, "battery": "ok", "volts": None, "temp_f": None,
                "wifi_dbm": None, "wifi_bars": None, "motion_enabled": True,
                "motion_now": False, "last_motion": None, "armed": True, **values,
            }  # fmt: skip

        def iso(seconds):
            return datetime.fromtimestamp(seconds, timezone.utc).isoformat()

        self.updated = now
        self.cameras = [
            cam("1", "Front door", "catalina", volts=1.62,
                temp_f=round(58 + 4 * wave), wifi_dbm=round(-54 + 5 * wave),
                motion_now=moving, last_motion=iso(motion)),
            cam("2", "Garage", "catalina", battery="low", volts=1.31,
                temp_f=round(49 + 2 * wave), wifi_dbm=round(-76 + 3 * wave),
                last_motion=iso(now - 9000)),
            cam("3", "Mini", "owl", battery="wired", wifi_bars=4,
                motion_enabled=False, last_motion=iso(now - 90000)),
        ]  # fmt: skip
        days = [(3, 1, 0, 1), (5, 2, 1, 0)]
        return super().snapshot() | {
            "sightings": {
                "days": [
                    {
                        "date": (date.today() - timedelta(n)).isoformat(),
                        "people": adults + children + unclear,
                        "adults": adults,
                        "children": children,
                        "unclear": unclear,
                        "pets": pets,
                    }
                    for n, (adults, children, unclear, pets) in enumerate(days)
                ],
                "waiting": 0,
                "failed": 0,
                "note": None,
            }
        }


# ---------- web server ----------

SOURCE = web.AppKey("source", BlinkSource)
HOSTS = web.AppKey("hosts", set)


@web.middleware
async def guard(request, handler):
    """Refuse other websites: they can neither read this page nor act on it."""
    if request.host not in request.app[HOSTS]:
        raise web.HTTPForbidden(text="Open this page at http://localhost")
    if request.method == "POST" and request.content_type != "application/json":
        raise web.HTTPUnsupportedMediaType()
    try:
        response = await handler(request)
    except UserError as err:
        response = web.json_response({"error": str(err)}, status=400)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


async def body(request, *names):
    try:
        data = await request.json()
        values = [data[name] for name in names]
    except (ValueError, KeyError, TypeError) as err:
        raise UserError("Something was missing. Try again.") from err
    if not all(isinstance(value, str) for value in values):
        raise UserError("Something was missing. Try again.")
    return values


def reply(request):
    return web.json_response(request.app[SOURCE].snapshot())


async def index(request):
    return web.FileResponse(HERE / "static" / "index.html")


async def get_state(request):
    return reply(request)


async def post_login(request):
    username, password = await body(request, "username", "password")
    if not username.strip() or not password:
        raise UserError("Enter your Blink email and password.")
    await request.app[SOURCE].login(username.strip(), password)
    return reply(request)


async def post_code(request):
    (code,) = await body(request, "code")
    if not code.strip():
        raise UserError("Enter the code Blink sent you.")
    await request.app[SOURCE].code(code.strip())
    return reply(request)


async def post_logout(request):
    await request.app[SOURCE].logout()
    return reply(request)


async def post_refresh(request):
    await request.app[SOURCE].refresh()
    return reply(request)


async def post_video(request):
    (camera_id,) = await body(request, "id")
    kind, data = await request.app[SOURCE].last_video(camera_id)
    return web.Response(body=data, content_type=kind)


async def post_location(request):
    camera_id, text = await body(request, "id", "location")
    source = request.app[SOURCE]
    if camera_id not in {camera["id"] for camera in source.cameras}:
        raise UserError("That camera is no longer listed.")
    source.set_location(camera_id, text.strip()[:80])
    return reply(request)


async def background(app):
    task = asyncio.create_task(app[SOURCE].run())
    yield
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    await app[SOURCE].close()


def make_app(source, port):
    app = web.Application(middlewares=[guard])
    app[SOURCE] = source
    app[HOSTS] = {f"localhost:{port}", f"127.0.0.1:{port}"}
    app.cleanup_ctx.append(background)
    app.add_routes(
        [
            web.get("/", index),
            web.get("/api/state", get_state),
            web.post("/api/login", post_login),
            web.post("/api/code", post_code),
            web.post("/api/logout", post_logout),
            web.post("/api/refresh", post_refresh),
            web.post("/api/video", post_video),
            web.post("/api/location", post_location),
        ]
    )
    return app


def main():
    parser = argparse.ArgumentParser(description="Local dashboard for Blink cameras")
    parser.add_argument("--demo", action="store_true", help="show made-up cameras")
    parser.add_argument("--port", type=int, default=8321)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    async def build():
        return make_app(DemoSource() if args.demo else BlinkSource(), args.port)

    print(f"Open http://localhost:{args.port}   (Ctrl+C to stop)")
    web.run_app(build(), host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
