"""Runs the real blinkpy library against a fake Blink cloud."""

import asyncio
import json
import os
import stat
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient, TestServer
from blinkpy import api
from blinkpy.blinkpy import Blink
from blinkpy.helpers import util

import app as dash
from sightings import daily


class FakeBlink:
    """Just enough of Blink's servers. Change the fields to change the replies."""

    def __init__(self):
        self.battery = "ok"
        self.temp = 70
        self.down = False
        self.sync_down = False
        self.refreshes = 0
        self.usb = False
        noon = datetime.now().replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(1)
        self.newer = noon.astimezone(timezone.utc).isoformat()
        self.older = (noon - timedelta(hours=2)).astimezone(timezone.utc).isoformat()
        self.usb_times = [
            (noon + timedelta(hours=h)).astimezone(timezone.utc).isoformat() for h in (1, 2)]
        self.clip_status = 200
        self.requests = []

    def app(self):
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", self.handle)
        return app

    async def handle(self, request):
        path = request.path
        self.requests.append((request.method, path))
        if self.down:
            return web.Response(status=503, text="down")
        if path.endswith("/homescreen"):
            return web.json_response({
                "networks": [{"id": 1, "armed": True}],
                "sync_modules": [{"id": 5, "local_storage_enabled": True, "local_storage_compatible": True,
                                  "local_storage_status": "active"}] if self.usb else [],
                "cameras": [{"id": 10, "name": "Door", "status": "done", "battery": self.battery,
                             "signals": {"wifi": 4, "temp": self.temp}}],
                "owls": [{"id": 20, "name": "Mini", "network_id": 1, "type": "owl", "status": "online",
                          "enabled": True, "onboarded": True, "serial": "x", "thumbnail": ""}],
            })
        if path.endswith("/networks"):
            return web.json_response({"summary": {"1": {"name": "Home", "onboarded": True}}})
        if path.endswith("/camera/usage"):
            return web.json_response({"networks": [{"network_id": 1, "cameras": [{"id": 10, "name": "Door"}]}]})
        if path.endswith("/syncmodules"):
            return web.json_response({"syncmodule": {"id": 5, "network_id": 1, "serial": "s", "status": "online"}})
        if path.endswith("/signals"):
            return web.json_response({"temp": self.temp})
        if path.endswith("/config") or path.endswith("/camera/10"):
            return web.json_response({"camera": [{
                "id": 10, "name": "Door", "network_id": 1, "type": "catalina", "enabled": True,
                "battery_state": self.battery, "battery_voltage": 162, "wifi_strength": -58, "temperature": 1}]})
        if path.endswith("/network/1/update"):
            return web.json_response({"network": {"armed": True, "sync_module_error": self.sync_down}})
        if path.endswith(".mp4"):
            return web.Response(status=self.clip_status, body=b"video" + path.encode(), content_type="video/mp4")
        if "/command/" in path:
            return web.json_response({"status_code": 908, "complete": True})
        if path.endswith("/manifest/request"):
            return web.json_response({"id": 77, "network_id": 1})
        if path.endswith("/manifest/request/77"):
            return web.json_response({"manifest_id": "m1", "clips": [
                {"id": n, "camera_name": "Door", "size": 1, "created_at": self.usb_times[n - 1]}
                for n in (1, 2)]})
        if "/clip/request/" in path:
            if request.method == "POST":
                return web.json_response({"id": 78, "network_id": 1})
            return web.Response(body=b"usb" + path[-1].encode(), content_type="video/mp4")
        if path.endswith("/media"):
            return web.json_response({"media": [
                {"device_name": "Door", "media": "/a.mp4", "created_at": self.newer},
                {"device_name": "Door", "media": "/b.mp4", "created_at": self.older}]})
        return web.json_response({"message": "unhandled " + path}, status=404)


class DashboardTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.fake = FakeBlink()
        self.cloud = TestServer(self.fake.app())
        await self.cloud.start_server()
        self.addAsyncCleanup(self.cloud.close)

        def urls(blink):
            blink.urls = util.BlinkURLHandler("test")
            blink.urls.base_url = str(self.cloud.make_url("")).rstrip("/")

        async def signin(auth, email, password, csrf):
            return {"good": "SUCCESS", "2fa": "2FA_REQUIRED"}.get(password)

        async def token(auth, *args):
            return {"access_token": "T", "refresh_token": "R", "expires_in": 3600}

        async def refresh(auth, *args):
            self.fake.refreshes += 1
            return None if self.fake.down else await token(auth)

        async def verify(auth, csrf, code):
            return code == "123456"

        self.signin = mock.AsyncMock(side_effect=signin)
        patches = {
            "oauth_authorize_request": mock.AsyncMock(return_value=True),
            "oauth_get_signin_page": mock.AsyncMock(return_value="csrf"),
            "oauth_signin": self.signin,
            "oauth_get_authorization_code": mock.AsyncMock(return_value="c"),
            "oauth_exchange_code_for_token": token,
            "oauth_refresh_token": refresh,
            "oauth_verify_2fa": verify,
            "request_tier": mock.AsyncMock(return_value={"tier": "test", "account_id": 9}),
        }
        for name, fake in patches.items():
            self.enterContext(mock.patch.object(api, name, fake))
        self.enterContext(mock.patch.object(Blink, "setup_urls", urls))
        # blinkpy's pauses between requests protect Blink's servers, not our fake
        self.enterContext(mock.patch.object(util, "sleep", mock.AsyncMock()))
        self.enterContext(mock.patch.object(dash, "DATA", Path(folder.name) / "d"))
        self.enterContext(mock.patch.object(dash, "MIN_REFRESH_GAP", 0))
        self.enterContext(mock.patch.object(dash, "COUNT_PAUSE", 3600))  # tests call step()
        await self.start()

    async def start(self):
        self.source = dash.BlinkSource()
        server = TestServer(dash.make_app(self.source, 0))
        self.client = TestClient(server)
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        server.app[dash.HOSTS].add(f"127.0.0.1:{server.port}")
        while self.source.state == "connecting":
            await asyncio.sleep(0.01)

    async def post(self, path, **data):
        res = await self.client.post("/api/" + path, json=data)
        return res.status, await res.json()

    async def test_sign_in_and_readings(self):
        status, state = await self.post("login", username="a@b.c", password="good")
        self.assertEqual((status, state["state"]), (200, "ok"))
        door, mini = sorted(state["cameras"], key=lambda c: c["name"])
        self.assertEqual(
            (door["battery"], door["volts"], door["temp_f"], door["wifi_dbm"], door["online"], door["armed"]),
            ("ok", 1.62, 70, -58, True, True))
        self.assertEqual(door["last_motion"], self.fake.newer)
        self.assertEqual((mini["battery"], mini["online"]), ("wired", True))

    async def test_values_change_then_survive_an_outage(self):
        await self.post("login", username="a@b.c", password="good")
        self.fake.battery, self.fake.temp = "low", 55
        _, state = await self.post("refresh")
        door = next(c for c in state["cameras"] if c["name"] == "Door")
        self.assertEqual((door["battery"], door["temp_f"]), ("low", 55))
        self.fake.down = True
        _, state = await self.post("refresh")
        self.assertIn("last known", state["error"])
        self.assertEqual(len(state["cameras"]), 2)
        self.fake.down = False
        _, state = await self.post("refresh")
        self.assertIsNone(state["error"])

    async def test_cameras_appear_once_a_silent_system_answers(self):
        self.fake.sync_down = True
        _, state = await self.post("login", username="a@b.c", password="good")
        self.assertIn("Home isn't responding", state["error"])
        self.fake.sync_down = False
        _, state = await self.post("refresh")
        self.assertIsNone(state["error"])
        self.assertIn("Door", [c["name"] for c in state["cameras"]])

    async def video(self, camera_id):
        res = await self.client.post("/api/video", json={"id": camera_id})
        return res.status, await res.read()

    async def test_newest_cloud_video(self):
        await self.post("login", username="a@b.c", password="good")
        self.assertEqual(await self.video("10"), (200, b"video/a.mp4"))
        await self.video("10")
        self.assertNotIn(None, self.source.clips)
        self.assertEqual(self.fake.requests.count(("GET", "/a.mp4")), 1)  # kept, not refetched
        status, reply = await self.video("20")
        self.assertEqual(status, 400)
        self.assertIn(b"no recent video", reply)

    async def test_clips_are_counted_once(self):
        await self.post("login", username="a@b.c", password="good")
        seen = self.source.sightings
        self.assertEqual(len(seen.waiting), 2)
        counts = {"adults": 1, "children": 1, "unclear": 0, "pets": 1}
        seen.detector = mock.Mock(count_video=mock.Mock(return_value=counts))
        now = time.time()
        while await seen.step(self.source.fetch_locked):
            pass
        self.assertEqual([c.args[0] for c in seen.detector.count_video.call_args_list],
                         [b"video/a.mp4", b"video/b.mp4"])
        _, state = await self.post("refresh")  # lists the same clips again
        self.assertEqual(state["sightings"]["waiting"], 0)
        self.assertEqual(sum(d["people"] for d in state["sightings"]["days"]), 4)
        self.assertEqual(state["sightings"]["days"][0]["date"], time.strftime("%Y-%m-%d", time.localtime(now)))
        self.assertEqual(dash.BlinkSource().sightings.done, seen.done)  # survives a restart

    async def test_clips_before_yesterday_are_not_checked(self):
        self.fake.older = (datetime.now(timezone.utc) - timedelta(3)).isoformat()
        await self.post("login", username="a@b.c", password="good")
        self.assertEqual(len(self.source.sightings.waiting), 1)
        with mock.patch("sightings.time.time", return_value=time.time() + 3 * 86400):
            self.assertFalse(await self.source.sightings.step(self.source.fetch_locked))
        self.assertEqual(len(self.source.sightings.waiting), 0)

    async def test_unreadable_clip_is_dropped_after_three_tries(self):
        await self.post("login", username="a@b.c", password="good")
        seen = self.source.sightings
        seen.detector = mock.Mock(count_video=mock.Mock(side_effect=ValueError))
        for _ in range(6):
            await seen.step(self.source.fetch_locked)
        self.assertEqual((len(seen.waiting), seen.summary()["days"][0]["people"]), (0, 0))

    async def test_deleted_video_gives_a_message(self):
        await self.post("login", username="a@b.c", password="good")
        self.fake.clip_status = 404
        status, reply = await self.video("10")
        self.assertEqual(status, 400)
        self.assertIn(b"deleted", reply)

    async def test_newest_usb_video(self):
        self.fake.usb = True
        await self.post("login", username="a@b.c", password="good")
        _, state = await self.post("refresh")
        door = next(c for c in state["cameras"] if c["name"] == "Door")
        self.assertEqual(door["last_motion"], self.fake.usb_times[1])
        self.fake.requests.clear()
        self.assertEqual(await self.video("10"), (200, b"usb2"))
        self.assertEqual([m for m, p in self.fake.requests if "/clip/" in p], ["POST", "GET"])

    async def test_two_step_code(self):
        _, state = await self.post("login", username="a@b.c", password="2fa")
        self.assertEqual(state["state"], "code")
        self.assertEqual((await self.post("code", code="000000"))[0], 400)
        _, state = await self.post("code", code="123456")
        self.assertEqual(state["state"], "ok")

    async def test_wrong_password(self):
        status, state = await self.post("login", username="a@b.c", password="bad")
        self.assertEqual(status, 400)
        self.assertIn("didn't accept", state["error"])

    async def test_session_is_private_and_restored_without_password(self):
        await self.post("login", username="a@b.c", password="good")
        saved = dash.DATA / "session.json"
        self.assertNotIn("good", saved.read_text())
        self.assertNotIn("a@b.c", saved.read_text())
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(saved.stat().st_mode), 0o600)
        await self.start()
        self.assertEqual(self.source.state, "ok")
        self.assertEqual(self.signin.await_count, 1)

    async def test_failed_restore_keeps_session_and_never_replays_login(self):
        await self.post("login", username="a@b.c", password="good")
        self.fake.down = True
        await self.start()
        self.assertEqual(self.source.state, "login")
        self.assertTrue((dash.DATA / "session.json").exists())
        self.assertEqual(self.signin.await_count, 1)
        self.fake.down = False
        await self.source.tick()
        self.assertEqual(self.source.state, "ok")

    async def test_token_renewed_before_it_expires(self):
        await self.post("login", username="a@b.c", password="good")
        self.source.blink.auth.expiration_date = time.time() + 100
        _, state = await self.post("refresh")
        self.assertIsNone(state["error"])
        self.assertEqual(self.fake.refreshes, 1)

    async def test_location_saved_and_logout_clears_session(self):
        await self.post("login", username="a@b.c", password="good")
        await self.post("location", id="10", location=" Porch ")
        self.assertEqual(json.loads((dash.DATA / "locations.json").read_text()), {"10": "Porch"})
        self.assertEqual((await self.post("location", id="nope", location="x"))[0], 400)
        _, state = await self.post("logout")
        self.assertEqual((state["state"], state["cameras"]), ("login", []))
        self.assertFalse((dash.DATA / "session.json").exists())

    async def test_other_sites_are_refused(self):
        url = self.client.make_url("/api/state")
        async with ClientSession() as http:
            async with http.get(url, headers={"Host": "evil.example"}) as res:
                self.assertEqual(res.status, 403)
            async with http.post(self.client.make_url("/api/logout"), data="{}") as res:
                self.assertEqual(res.status, 415)


class CountingTest(unittest.TestCase):
    def clip(self, at, adults=0, children=0, unclear=0, pets=0, camera="Door"):
        return dict(at=at, camera=camera, adults=adults, children=children, unclear=unclear, pets=pets)

    def test_lingering_is_one_visit_and_returning_is_another(self):
        noon = time.mktime((2026, 3, 10, 12, 0, 0, 0, 0, -1))
        rows = daily([
            self.clip(noon, unclear=1), self.clip(noon + 60, adults=1, pets=1),
            self.clip(noon + 200, adults=1, children=1),  # same visit, more people
            self.clip(noon + 3600, adults=1),
            self.clip(noon - 86400, pets=2), self.clip(noon - 2 * 86400, adults=9),
        ], noon)
        self.assertEqual([r["date"] for r in rows], ["2026-03-10", "2026-03-09"])
        self.assertEqual(rows[0], dict(date="2026-03-10", people=3, adults=2, children=1, unclear=0, pets=1))
        self.assertEqual((rows[1]["people"], rows[1]["pets"]), (0, 2))


if __name__ == "__main__":
    unittest.main()
