import json
import tempfile
import unittest
from pathlib import Path

import cv2

from app.config import CATALOG_DIR
from app.core.catalog_review import EXCLUDED_PHOTO_IDS
from app.core.frames import load_catalog


class CatalogReviewTest(unittest.TestCase):
    def test_excluded_and_missing_assets_are_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            rejected = next(iter(EXCLUDED_PHOTO_IDS))
            (directory / "catalog.json").write_text(json.dumps([
                {"id": rejected},
                {"id": "missing", "texture": "missing.png", "thumb": "missing.jpg", "lens_mask": "mask.png"},
            ]))
            catalog = load_catalog(directory)
            self.assertIsNone(catalog.get(rejected))
            self.assertIsNone(catalog.get("missing"))

    @unittest.skipUnless((CATALOG_DIR / "catalog.json").exists(), "Run catalogue ingestion first")
    def test_photo_assets(self):
        catalog = load_catalog()
        self.assertTrue(EXCLUDED_PHOTO_IDS.isdisjoint(catalog.by_id))
        photos = [f for f in catalog.frames if f.source == "photo"]
        self.assertTrue(photos)
        for frame in photos:
            with self.subTest(product=frame.id):
                texture = cv2.imread(frame.texture, cv2.IMREAD_UNCHANGED)
                mask = cv2.imread(frame.lens_mask, cv2.IMREAD_GRAYSCALE)
                self.assertIsNotNone(cv2.imread(frame.thumb))
                self.assertIsNotNone(texture)
                self.assertIsNotNone(mask)
                self.assertEqual(texture.shape, (*mask.shape, 4))
                self.assertTrue(texture[:, :, 3].any())
                self.assertTrue(mask.any())
                self.assertTrue(.35 <= frame.lens_cy <= .65)
                if frame.id == "214968":
                    last_lens_row = mask.nonzero()[0].max()
                    self.assertLess(texture.shape[0] - last_lens_row, 15)

    def test_lower_reflection_removed_without_clipping_rim(self):
        import numpy as np
        from scripts.ingest_catalog import clean_lower_edge

        tex = np.zeros((120, 300, 4), np.uint8)
        lens = np.zeros(tex.shape[:2], np.uint8)
        lens[10:88, 30:270] = 255
        tex[88:93, 30:270, 3] = 255
        tex[94:118, 60:64, 3] = 150
        end = clean_lower_edge(tex, lens)
        self.assertGreaterEqual(end, 93)
        self.assertLessEqual(end, 94)
        self.assertTrue((tex[92, 30:270, 3] == 255).all())
