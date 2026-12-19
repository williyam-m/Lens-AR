import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import h3
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import community
from app.core.frames import Catalog, build_procedural_catalog

API = "/api/community"
HERE = {"lat": 12.9716, "lon": 77.5946}


class CommunityTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(community, "DB", str(Path(tmp) / "community.db")))
        app = FastAPI()
        app.include_router(community.community_router(Catalog(build_procedural_catalog())))
        self.client = self.enterContext(TestClient(app))
        self.client.get(API + "/me")

    def socket(self):
        return self.client.websocket_connect(API + "/live", headers={"origin": "http://testserver"})

    def test_discovery_and_join_boundaries(self):
        centre = community.Location(**HERE).cell()

        def position(distance):
            lat, lon = h3.cell_to_latlng(next(iter(h3.grid_ring(centre, distance))))
            return {"lat": lat, "lon": lon}

        for mode in ["private", "public"]:
            with self.socket() as host:
                host.send_json(dict(type="host", mode=mode, title="Vote", location=HERE, radius=1))
                key = host.receive_json()["id"]
                host.send_json(dict(type="look", id="LK1000"))
                host.receive_json()
                host.send_bytes(b"\xff\xd8\xfftest")
                self.client.cookies.clear()
                self.client.get(API + "/me")
                nearby = self.client.post(API + "/nearby", json=position(1)).json()
                self.assertEqual(len(nearby), int(mode == "public"))
                self.assertEqual(self.client.post(API + "/nearby", json=position(2)).json(), [])
                if mode == "public":
                    with self.socket() as far:
                        far.send_json(dict(type="join", id=key, location=position(2)))
                        with self.assertRaises(WebSocketDisconnect):
                            far.receive_json()
                with self.socket() as viewer:
                    hello = dict(type="join", id=key)
                    if mode == "public":
                        hello.update(location=position(1))
                    viewer.send_json(hello)
                    self.assertEqual(viewer.receive_json()["gain"], 2)
                    self.assertEqual(viewer.receive_bytes(), b"\xff\xd8\xfftest")
                    viewer.send_json(dict(type="vote", id="LK1000"))
                    state = viewer.receive_json()
                    self.assertEqual(state["looks"][0]["votes"], 1)
                    self.assertEqual(state["gain"], 5)
                    viewer.send_json(dict(type="heart"))
                    self.assertEqual(viewer.receive_json()["gain"], 3)
                    viewer.send_json(dict(type="leave"))
                    self.assertEqual(viewer.receive()["type"], "websocket.close")
                host.send_json(dict(type="leave"))
                while host.receive()["type"] != "websocket.close":
                    pass
            self.assertEqual(self.client.post(API + "/nearby", json=HERE).json(), [])

    def test_live_chat_and_private_reports(self):
        host_id = self.client.cookies[community.COOKIE]
        with self.socket() as host:
            host.send_json(dict(type="host", mode="private", title="Choose"))
            key = host.receive_json()["id"]
            self.client.cookies.clear()
            self.client.get(API + "/me")
            viewer_id = self.client.cookies[community.COOKIE]

            def post(action, **data):
                return self.client.post(API + "/" + action, json=dict(room=key, **data)).status_code

            self.assertEqual(post("comment", text="Outside"), 403)
            self.assertEqual(post("report", reason="spam"), 403)
            with self.socket() as viewer:
                viewer.send_json(dict(type="join", id=key))
                self.assertEqual(viewer.receive_json()["comments"], [])
                host.receive_json()
                self.assertEqual(post("comment", text="   "), 422)
                self.assertEqual(post("comment", text="x" * 241), 422)
                self.assertEqual(post("comment", text="  Nice   frames  "), 200)
                state = viewer.receive_json()
                self.assertEqual(state["gain"], 0)
                item = state["comments"][0]
                self.assertEqual(item["text"], "Nice frames")
                self.assertFalse(item["creator"])
                self.assertNotIn(viewer_id, str(item))
                self.assertEqual(host.receive_json()["comments"], [item])
                self.assertEqual(post("comment", text="Too fast"), 429)
                self.assertEqual(post("comment/1/remove"), 403)
                self.assertEqual(post("report", reason="invalid"), 422)
                self.assertEqual(post("report", reason="spam", comment=1), 403)
                self.assertEqual(post("report", reason="spam", details="Private details"), 200)
                self.assertEqual(post("report", reason="spam"), 200)
                self.client.cookies.clear()
                self.client.cookies.set(community.COOKIE, host_id)
                self.assertEqual(post("report", reason="spam"), 403)
                self.assertEqual(post("report", reason="other", comment=1), 200)
                self.assertEqual(post("comment/1/remove"), 200)
                self.assertEqual(viewer.receive_json()["comments"], [])
                self.assertNotIn("Private details", str(host.receive_json()))
                self.assertEqual(post("report", reason="spam", comment=1), 404)
                viewer.send_json(dict(type="leave"))
                self.assertEqual(viewer.receive()["type"], "websocket.close")
            host.send_json(dict(type="leave"))
            while host.receive()["type"] != "websocket.close":
                pass
        with closing(community.connect()) as db:
            rows = db.execute("SELECT * FROM reports ORDER BY id").fetchall()
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["subject"], host_id)
            self.assertEqual(rows[0]["details"], "Private details")
            self.assertNotEqual(rows[0]["session"], key)
            self.assertEqual(rows[1]["subject"], viewer_id)
            self.assertEqual(rows[1]["evidence"], "Nice frames")

    def test_wallet_and_challenge(self):
        uid = self.client.cookies[community.COOKIE]
        for i in range(3):
            self.assertEqual(community.award(uid, "vote", str(i)), 15 if i == 2 else 5)
            self.assertEqual(community.award(uid, "vote", str(i)), 0)
        state = self.client.get(API + "/me").json()
        self.assertEqual(state["votesToday"], 3)
        self.assertEqual(len(state["badges"]), 2)
        self.assertEqual(state["leaders"][0]["earned"], 25)
        state = self.client.post(API + "/redeem", json={"reward": "coupon"}).json()
        self.assertEqual(state["points"], 0)
        self.assertEqual(self.client.post(API + "/redeem", json={"reward": "credit"}).status_code, 409)
        code = dict(code=state["wallet"][0]["code"])
        self.client.cookies.clear()
        self.assertEqual(self.client.post(API + "/apply", json=code).status_code, 409)
        self.client.cookies.set(community.COOKIE, uid)
        self.assertEqual(self.client.post(API + "/apply", json=code).status_code, 200)
        self.assertEqual(self.client.post(API + "/apply", json=code).status_code, 409)
