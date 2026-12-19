"""Offline contract tests. No AWS credentials or paid requests required."""
import io
import json
import unittest
from unittest.mock import patch

from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from app import main
from app.config import SAMPLE_FACES_DIR
from app.core import bedrock


class ModelStub:
    """Only front eyewear detection and removal may call AWS."""
    def __init__(self, wearing=False, stuck=False):
        self.wearing = wearing
        self.stuck = stuck
        self.calls = []

    def converse(self, **kw):
        self.calls.append(kw["modelId"])
        info = {"one_face": True, "eyewear": self.wearing, "hair": "short"}
        return {"output": {"message": {"content": [{"text": json.dumps(info)}]}}}

    def invoke_model(self, modelId, body, **kw):
        self.calls.append(modelId)
        data = json.loads(body)
        assert modelId == bedrock.REMOVE
        self.wearing = self.stuck
        return {"body": io.BytesIO(json.dumps({"images": [data["image"]]}).encode())}


class TestPortraits(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(main, "AI_ENABLED", True))
        self.enterContext(patch.object(main, "AI_RUNS", []))
        self.client = self.enterContext(TestClient(main.app))
        image = (SAMPLE_FACES_DIR / "face_1.jpg").read_bytes()
        self.file = {"file": ("portrait.jpg", image, "image/jpeg")}
        self.session = self.client.post("/api/session", files=self.file).json()
        self.sid = self.session["session"]
        self.url = "/api/session/" + self.sid + "/portraits"
        self.addCleanup(main.SESSIONS.pop, self.sid, None)

    def test_mesh_only_without_aws(self):
        with patch.object(main, "AI_ENABLED", False), patch.object(
                bedrock, "runtime", side_effect=AssertionError), patch.object(
                bedrock, "rotate_face", wraps=bedrock.rotate_face) as rotate:
            result = self.client.post(self.url)
            self.assertEqual(result.status_code, 200, result.text)
            self.assertCountEqual([call.args[1] for call in rotate.call_args_list], [-34, 34])
            self.assertEqual(len(result.json()), 3)

    def test_no_glasses_needs_one_check_only(self):
        models = ModelStub()
        with patch.object(bedrock, "runtime", return_value=models):
            self.assertEqual(self.client.post(self.url).status_code, 200)
            self.assertEqual(models.calls, [bedrock.VISION])

    def test_angles_and_cache(self):
        models = ModelStub(wearing=True)
        with patch.object(bedrock, "runtime", return_value=models):
            r = self.client.post(self.url)
            self.assertEqual(r.status_code, 200, r.text)
            views = r.json()
            self.assertEqual([v["view"] for v in views], ["front", "right", "left"])
            self.assertLess(views[1]["yaw"], -19)
            self.assertGreater(views[2]["yaw"], 19)
            self.assertEqual(self.client.post(self.url).json(), views)
            self.assertEqual(models.calls, [bedrock.VISION, bedrock.REMOVE, bedrock.VISION])
        for view in views:
            raw = self.client.get(view["url"])
            self.assertEqual(raw.status_code, 200)
            rendered = set()
            for f in self.session["picks"][:2]:
                url = f"/api/tryon/{self.sid}/{f['id']}?view={view['view']}"
                result = self.client.get(url)
                self.assertEqual(result.status_code, 200)
                self.assertNotEqual(result.content, raw.content)
                rendered.add(result.content)
            self.assertEqual(len(rendered), 2)
        angle = self.client.post(f"/api/session/{self.sid}/photo", files=self.file)
        self.assertEqual(angle.json()["index"], 1)

    def test_glasses_still_visible(self):
        models = ModelStub(wearing=True, stuck=True)
        with patch.object(bedrock, "runtime", return_value=models):
            self.assertEqual(self.client.post(self.url).status_code, 422)
            self.assertEqual(models.calls, [bedrock.VISION, bedrock.REMOVE, bedrock.VISION])
            self.assertEqual(self.client.get(self.url + "/front").status_code, 404)

    def test_access_denied_keeps_selfie_usable(self):
        error = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "internal"}}, "Converse")
        with patch.object(bedrock, "runtime", side_effect=error):
            r = self.client.post(self.url)
            self.assertEqual(r.status_code, 422)
            self.assertNotIn("internal", r.text)
        fid = self.session["picks"][0]["id"]
        self.assertEqual(self.client.get(f"/api/tryon/{self.sid}/{fid}").status_code, 200)
        self.assertEqual(self.client.get(f"/api/tryon/{self.sid}/{fid}?view=left").status_code, 404)
