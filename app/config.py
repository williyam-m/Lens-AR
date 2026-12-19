"""Runtime configuration. Every value can be overridden with a LENSAI_* environment variable."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
WEB_DIR = ROOT / "web"
CATALOG_DIR = Path(os.getenv("LENSAI_CATALOG_DIR", str(DATA_DIR / "catalog")))
SAMPLE_FACES_DIR = Path(os.getenv("LENSAI_SAMPLE_FACES_DIR", str(DATA_DIR / "sample_faces")))

FACE_MODEL = MODELS_DIR / "face_landmarker.task"
SEG_MODEL = MODELS_DIR / "selfie_multiclass.tflite"
MODEL_URLS = {
    FACE_MODEL.name: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    SEG_MODEL.name: "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
}

MAX_UPLOAD_BYTES = int(os.getenv("LENSAI_MAX_UPLOAD_BYTES", str(12 * 1024 * 1024)))
MAX_SIDE = int(os.getenv("LENSAI_MAX_SIDE", "1280"))
JPEG_QUALITY = int(os.getenv("LENSAI_JPEG_QUALITY", "90"))
RENDER_WORKERS = int(os.getenv("LENSAI_RENDER_WORKERS", str(min(8, os.cpu_count() or 4))))

# Cost model: measured CPU-seconds x on-demand vCPU price. 3.6 INR/h ~ one AWS c7g vCPU in ap-south-1.
VCPU_INR_PER_HOUR = float(os.getenv("LENSAI_VCPU_INR_PER_HOUR", "3.6"))

SESSION_TTL_S = int(os.getenv("LENSAI_SESSION_TTL_S", "1800"))
MAX_SESSIONS = int(os.getenv("LENSAI_MAX_SESSIONS", "200"))
MAX_PHOTOS_PER_SESSION = 3

# Anatomical constants used for metric scale.
IRIS_DIAMETER_MM = 11.7
IPD_RANGE_MM = (54.0, 72.0)
