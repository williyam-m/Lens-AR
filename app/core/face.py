"""Selfie analysis: landmarks, 3D head pose, metric scale, face shape, skin tone and lighting.

Everything runs on-device with MediaPipe (Face Landmarker + selfie segmenter) and OpenCV/NumPy.
No generative model or LLM is involved.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from app.config import FACE_MODEL, IPD_RANGE_MM, IRIS_DIAMETER_MM, SEG_MODEL
from app.core.geometry import (L_IRIS, L_IRIS_RING, R_IRIS, R_IRIS_RING, RIGID_IDS, Similarity,
                               canonical_model, euler_degrees, robust_similarity)


class FaceNotFound(ValueError):
    """Raised when no usable face is present in the selfie."""


@dataclass
class Light:
    direction: tuple[float, float]   # (x, y) in [-1, 1]; +x = light from image right, +y = from above
    brightness: float                # 0..1 mean skin luminance
    contrast: float                  # 0..1
    gain: tuple[float, float, float] # per-channel multiplier relative to neutral daylight
    kind: str                        # "warm" | "neutral" | "cool" | "dim"


@dataclass
class FaceAnalysis:
    image: np.ndarray                      # RGB uint8, upright
    landmarks: np.ndarray                  # (478, 3) Q-space (px, y-up, z-towards-camera px)
    sim: Similarity                        # canonical -> Q
    yaw: float
    pitch: float
    roll: float
    mm_per_px: float
    mm_per_unit: float                     # millimetres per canonical-model unit
    face_width_mm: float
    ipd_mm: float
    face_shape: str
    shape_metrics: dict
    skin_rgb: tuple[int, int, int]
    light: Light
    sharpness: float                       # 0..1 (1 = crisp)
    noise_sigma: float                     # grey-level noise std in 0..255 units
    hair_mask: np.ndarray | None           # float32 0..1, image size
    quality: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        return self.image.shape[1], self.image.shape[0]

    def px(self, idx) -> np.ndarray:
        """Image-space (x, y-down) pixel coordinates of landmark(s)."""
        p = self.landmarks[idx][..., :2].copy()
        p[..., 1] *= -1
        return p

    def summary(self) -> dict:
        return {
            "yaw": round(self.yaw, 1), "pitch": round(self.pitch, 1), "roll": round(self.roll, 1),
            "face_width_mm": round(self.face_width_mm, 1), "ipd_mm": round(self.ipd_mm, 1),
            "face_shape": self.face_shape, "skin_rgb": list(self.skin_rgb),
            "light": {"kind": self.light.kind, "brightness": round(self.light.brightness, 2),
                      "direction": [round(v, 2) for v in self.light.direction]},
            "quality": self.quality,
        }


class _Models:
    """Lazily created, lock-protected MediaPipe task instances (they are not thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._landmarker = None
        self._segmenter = None

    def _lm(self):
        if self._landmarker is None:
            opts = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(FACE_MODEL)), num_faces=3,
                min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
            self._landmarker = vision.FaceLandmarker.create_from_options(opts)
        return self._landmarker

    def _seg(self):
        if self._segmenter is None:
            opts = vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=str(SEG_MODEL)), output_category_mask=True)
            self._segmenter = vision.ImageSegmenter.create_from_options(opts)
        return self._segmenter

    def detect(self, rgb: np.ndarray):
        with self._lock:
            return self._lm().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))

    def segment(self, rgb: np.ndarray) -> np.ndarray:
        with self._lock:
            res = self._seg().segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        return res.category_mask.numpy_view().reshape(rgb.shape[0], rgb.shape[1]).copy()


MODELS = _Models()


def _variants(rgb: np.ndarray):
    """Progressively more aggressive pre-processing for messy selfies (dark, rotated, tiny face)."""
    yield rgb, 0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    yield cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0
    for k, rot in ((1, cv2.ROTATE_90_CLOCKWISE), (3, cv2.ROTATE_90_COUNTERCLOCKWISE), (2, cv2.ROTATE_180)):
        yield cv2.rotate(rgb, rot), k


def _unrotate(rgb_rot_shape, k: int, pts: np.ndarray) -> np.ndarray:
    """Map normalised landmarks detected on a k*90deg-clockwise-rotated image back to the original."""
    x, y = pts[:, 0].copy(), pts[:, 1].copy()
    if k == 1:   # rotated 90 CW: (x, y) <- (y, 1 - x)... invert
        return np.c_[y, 1 - x, pts[:, 2]]
    if k == 3:
        return np.c_[1 - y, x, pts[:, 2]]
    if k == 2:
        return np.c_[1 - x, 1 - y, pts[:, 2]]
    return pts


def _detect_landmarks(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (rgb_used, normalised landmarks (478,3), rotation_k)."""
    h, w = rgb.shape[:2]
    for variant, k in _variants(rgb):
        res = MODELS.detect(variant)
        if res.face_landmarks:
            # choose the largest face
            best = max(res.face_landmarks, key=lambda f: np.ptp([p.x for p in f]) * np.ptp([p.y for p in f]))
            pts = np.array([[p.x, p.y, p.z] for p in best], np.float64)
            if k:
                pts = _unrotate(variant.shape, k, pts)
                # z scale is relative to the (rotated) width; keep it relative to the original width
                rw = variant.shape[1]
                pts[:, 2] *= rw / w
                return rgb, pts, k
            return rgb, pts, 0
    raise FaceNotFound("No face detected. Use a well-lit, front-facing selfie with your whole face in frame.")


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114], np.float32)


def _face_shape(L: np.ndarray, mm_per_px: float) -> tuple[str, dict]:
    d = lambda a, b: float(np.linalg.norm(L[a] - L[b])) * mm_per_px  # noqa: E731
    length = d(10, 152)
    cheek = d(234, 454)
    jaw = d(172, 397)
    jaw_angle = d(58, 288)
    forehead = d(54, 284)
    m = {"length_mm": length, "cheek_mm": cheek, "jaw_mm": jaw_angle, "forehead_mm": forehead,
         "lw_ratio": length / cheek, "jaw_ratio": jaw_angle / cheek, "forehead_ratio": forehead / cheek,
         "chin_ratio": jaw / cheek}
    lw, jr, fr = m["lw_ratio"], m["jaw_ratio"], m["forehead_ratio"]
    if lw > 1.38:
        shape = "oblong"
    elif lw < 1.12 and jr > 0.80:
        shape = "round" if m["chin_ratio"] > 0.55 else "square"
    elif jr > 0.84 and abs(fr - jr) < 0.1:
        shape = "square"
    elif fr > jr + 0.12:
        shape = "heart"
    elif lw < 1.2:
        shape = "round"
    elif jr < 0.72 and fr < 0.72:
        shape = "diamond"
    else:
        shape = "oval"
    return shape, {k: round(v, 3) for k, v in m.items()}


def _estimate_light(rgb: np.ndarray, skin: np.ndarray, L_px: np.ndarray) -> tuple[Light, tuple[int, int, int]]:
    """Estimate skin colour and a coarse directional light model from the skin pixels."""
    f = rgb.astype(np.float32)
    lum = _luma(f)
    idx = skin > 0
    if idx.sum() < 500:  # segmentation failed - fall back to a landmark hull
        hull = cv2.convexHull(L_px[[10, 234, 152, 454]].astype(np.int32))
        m = np.zeros(skin.shape, np.uint8)
        cv2.fillConvexPoly(m, hull, 1)
        idx = m > 0
    px = f[idx]
    lo, hi = np.percentile(lum[idx], [10, 95])
    sel = (lum[idx] >= lo) & (lum[idx] <= hi)
    skin_rgb = np.median(px[sel], axis=0) if sel.any() else px.mean(0)
    brightness = float(lum[idx].mean() / 255)

    ys, xs = np.nonzero(idx)
    cx, cy = np.median(xs), np.median(ys)
    left = lum[idx][xs < cx].mean() if (xs < cx).any() else lum[idx].mean()
    right = lum[idx][xs >= cx].mean() if (xs >= cx).any() else lum[idx].mean()
    top = lum[idx][ys < cy].mean() if (ys < cy).any() else lum[idx].mean()
    bot = lum[idx][ys >= cy].mean() if (ys >= cy).any() else lum[idx].mean()
    mean = lum[idx].mean() + 1e-3
    dx = float(np.clip((right - left) / mean * 2.0, -1, 1))
    dy = float(np.clip((top - bot) / mean * 2.0, -1, 1))
    contrast = float(np.clip(lum[idx].std() / mean * 2.0, 0, 1))

    # Colour cast: compare against typical skin chromaticity (R:G:B ~ 1.0:0.78:0.65 after normalising).
    ref = np.array([1.0, 0.80, 0.68], np.float32)
    chroma = skin_rgb / (skin_rgb.max() + 1e-3)
    rb = float(skin_rgb[0] / (skin_rgb[2] + 1e-3))
    gain = np.clip(chroma / ref, 0.82, 1.18)
    gain = gain / gain.mean()
    kind = "dim" if brightness < 0.28 else ("warm" if rb > 1.75 else ("cool" if rb < 1.25 else "neutral"))
    return Light((dx, dy), brightness, contrast, tuple(float(g) for g in gain), kind), tuple(int(v) for v in skin_rgb)


def analyze(rgb: np.ndarray) -> FaceAnalysis:
    import time
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]
    rgb, norm, _k = _detect_landmarks(rgb)
    t_det = time.perf_counter()

    # Q space: x right (px), y up (px), z towards camera (px).
    Q = np.c_[norm[:, 0] * w, -norm[:, 1] * h, -norm[:, 2] * w]
    canon, _ = canonical_model()
    sim = robust_similarity(canon[RIGID_IDS], Q[RIGID_IDS])
    yaw, pitch, roll = euler_degrees(sim.R)

    # Metric scale from the iris (physiologically constant) with an IPD sanity check.
    def iris_d(ring):
        p = Q[list(ring)][:, :2]
        return max(np.linalg.norm(p[0] - p[2]), np.linalg.norm(p[1] - p[3]))
    d_iris = float(np.mean([iris_d(R_IRIS_RING), iris_d(L_IRIS_RING)]))
    mm_px = IRIS_DIAMETER_MM / max(d_iris, 1e-3)
    ipd_px = float(np.linalg.norm(Q[R_IRIS] - Q[L_IRIS]))
    ipd_mm = ipd_px * mm_px
    lo, hi = IPD_RANGE_MM
    conf = "high"
    if not lo <= ipd_mm <= hi:  # iris landmarks unreliable (squint, glasses glare) -> clamp to population range
        clamped = float(np.clip(ipd_mm, lo - 4, hi + 4))
        mm_px *= clamped / ipd_mm
        ipd_mm = clamped
        conf = "low"
    mm_per_unit = sim.s * mm_px

    L_img = np.c_[Q[:, 0], -Q[:, 1]]
    face_w_mm = float(np.linalg.norm(Q[234] - Q[454])) * mm_px
    shape, sm = _face_shape(Q, mm_px)

    # Segmentation -> skin / hair masks.
    t_seg0 = time.perf_counter()
    cat = MODELS.segment(rgb)
    skin = (cat == 3).astype(np.uint8)
    hair = cv2.GaussianBlur((cat == 1).astype(np.float32), (0, 0), 1.2)
    # Exclude eyes/brows/mouth/hairline from skin so the colour is clean.
    for ring in ([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
                 [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
                 [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]):
        cv2.fillPoly(skin, [L_img[ring].astype(np.int32)], 0)
    light, skin_rgb = _estimate_light(rgb, skin, L_img)

    # Sharpness / noise measured on the face crop at a fixed scale so they are resolution independent.
    x0, y0 = L_img[[234, 10]].min(0).astype(int)
    x1, y1 = L_img[[454, 152]].max(0).astype(int)
    crop = cv2.cvtColor(rgb[max(0, y0):max(1, y1), max(0, x0):max(1, x1)], cv2.COLOR_RGB2GRAY)
    if crop.size < 64:
        crop = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(crop, cv2.CV_32F).var()
    sharp = float(np.clip(np.log1p(lap) / np.log1p(900), 0, 1))
    hp = crop.astype(np.float32) - cv2.GaussianBlur(crop.astype(np.float32), (0, 0), 1.0)
    noise = float(np.clip(1.4826 * np.median(np.abs(hp - np.median(hp))), 0.3, 12.0))

    quality = {"warnings": [], "ipd_confidence": conf}
    face_frac = float(np.linalg.norm(Q[234] - Q[454]) / w)
    if face_frac < 0.18:
        quality["warnings"].append("Face is small in frame - move closer for a sharper fit.")
    if light.brightness < 0.28:
        quality["warnings"].append("Low light - try facing a window for the most realistic result.")
    if abs(yaw) > 45:
        quality["warnings"].append("Head turned a lot - realism is best below 45 degrees.")
    if abs(pitch) > 30:
        quality["warnings"].append("Chin is tilted a lot - try holding the camera at eye level.")
    if sharp < 0.35:
        quality["warnings"].append("Photo looks blurry - hold the phone steady.")
    quality["score"] = round(float(np.clip(1 - 0.25 * len(quality["warnings"]), 0.2, 1)), 2)

    t1 = time.perf_counter()
    return FaceAnalysis(
        image=rgb, landmarks=Q, sim=sim, yaw=yaw, pitch=pitch, roll=roll, mm_per_px=mm_px,
        mm_per_unit=mm_per_unit, face_width_mm=face_w_mm, ipd_mm=ipd_mm, face_shape=shape,
        shape_metrics=sm, skin_rgb=skin_rgb, light=light, sharpness=sharp, noise_sigma=noise,
        hair_mask=hair, quality=quality,
        timings_ms={"detect": round((t_det - t0) * 1e3), "segment": round((t1 - t_seg0) * 1e3),
                    "total": round((t1 - t0) * 1e3)})
