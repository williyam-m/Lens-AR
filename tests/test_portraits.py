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
    """Echo geometry guides to exercise image I/O and pose checks without synthesis."""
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
        if modelId == bedrock.REMOVE:
            self.wearing = self.stuck
        elif modelId == bedrock.GENERATOR:
            assert data["mode"] == "image-to-image" and 0 < data["strength"] < 1
            assert "mask" not in data
        else:
            assert modelId == bedrock.INPAINT and data["mask"]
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

    def test_turn_preserves_features_and_repairs_near_temple(self):
        source = bedrock.analyze(bedrock.decode_image(self.file["file"][1]))
        front = bedrock.analyze(bedrock.studio_crop(source))
        for yaw in (-34, 34):
            with self.subTest(yaw=yaw):
                guide, mask = bedrock.turn_guide(front, yaw)
                turned = bedrock.analyze(guide)
                self.assertLess(abs(turned.yaw - yaw), 14)
                for x, y in turned.px([468, 473, 1, 13]).round().astype(int):
                    self.assertLess(mask[y, x], 20)
                x, y = front.px(234 if yaw > 0 else 454).round().astype(int)
                self.assertGreater(mask[y, x], 235)
                self.assertEqual(mask[0, 0], 0)

    def test_direct_rejects_front_echo_and_guided_reuses_clean_portrait(self):
        models = ModelStub(wearing=True)
        with patch.object(bedrock, "runtime", return_value=models):
            with patch.object(bedrock, "turn_guide", side_effect=AssertionError):
                r = self.client.post(self.url)
                self.assertEqual([v["view"] for v in r.json()], ["front"])
                self.assertEqual(models.calls.count(bedrock.GENERATOR), 2)
                self.assertNotIn(bedrock.INPAINT, models.calls)
                self.assertEqual(self.client.post(self.url).json(), r.json())
                self.assertEqual(models.calls.count(bedrock.GENERATOR), 2)
            views = self.client.post(self.url + "?guided=true").json()
            self.assertEqual(len(views), 3)
            self.assertEqual(models.calls.count(bedrock.REMOVE), 1)
            self.assertEqual(models.calls.count(bedrock.INPAINT), 2)

    def test_direct_requires_consistent_appearance(self):
        front = bedrock.analyze(bedrock.decode_image(self.file["file"][1]))
        image, _ = bedrock.turn_guide(bedrock.analyze(bedrock.studio_crop(front)), 34)
        with patch.object(bedrock, "edit", return_value=image) as edit, patch.object(
                bedrock, "inspect_portrait") as review:
            review.return_value = {"eyewear": False, "consistent": False}
            self.assertIsNone(bedrock.direct_side(None, None, front, "right", "short"))
            review.return_value["consistent"] = True
            self.assertIsNotNone(bedrock.direct_side(None, None, front, "right", "short"))
            self.assertEqual(edit.call_args.args[1], bedrock.GENERATOR)
            self.assertIs(review.call_args.kwargs["reference"], front.image)

    def test_angles_and_cache(self):
        models = ModelStub(wearing=True)
        with patch.object(bedrock, "runtime", return_value=models):
            r = self.client.post(self.url + "?guided=true")
            self.assertEqual(r.status_code, 200, r.text)
            views = r.json()
            self.assertEqual([v["view"] for v in views], ["front", "right", "left"])
            self.assertLess(views[1]["yaw"], -19)
            self.assertGreater(views[2]["yaw"], 19)
            self.assertEqual(self.client.post(self.url).json(), views)
            self.assertEqual(models.calls[:3], [bedrock.VISION, bedrock.REMOVE, bedrock.VISION])
            self.assertCountEqual(models.calls[3:], [bedrock.INPAINT, bedrock.VISION] * 2)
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

    def test_guided_failure_preserves_clean_front(self):
        models = ModelStub()
        with patch.object(bedrock, "runtime", return_value=models):
            views = self.client.post(self.url).json()
            error = ClientError({"Error": {"Code": "ModelErrorException"}}, "InvokeModel")
            with patch.object(bedrock, "edit", side_effect=error):
                self.assertEqual(self.client.post(self.url + "?guided=true").status_code, 422)
            self.assertEqual(self.client.get(views[0]["url"]).status_code, 200)
            self.assertEqual(self.client.post(self.url).json(), views)

    def test_glasses_still_visible(self):
        models = ModelStub(wearing=True, stuck=True)
        with patch.object(bedrock, "runtime", return_value=models):
            self.assertEqual(self.client.post(self.url).status_code, 422)
            self.assertNotIn(bedrock.INPAINT, models.calls)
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
