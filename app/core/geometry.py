"""3D head geometry: canonical face model, similarity fitting and rotation helpers.

Coordinate conventions
----------------------
*Canonical space* is MediaPipe's canonical face model (units ~= cm): +x towards the image right,
+y up, +z towards the camera.  *Observed space* ("Q space") is the image pixel grid lifted to 3D:
``Q = (x_px, -y_px, -z_mp * W)`` so it shares handedness with canonical space and a similarity
transform ``Q = s R C + t`` relates the two.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from app.config import MODELS_DIR

# Landmarks that barely move with expression - used for the rigid pose fit.
RIGID_IDS = np.array([
    10, 151, 9, 8, 168, 6, 197, 195, 5, 4,            # midline forehead -> nose
    33, 133, 362, 263, 130, 359,                       # eye corners
    127, 356, 234, 454, 162, 389, 21, 251, 54, 284,    # temples / sides
    116, 345, 123, 352, 50, 280, 103, 332, 67, 297,    # cheekbones / upper forehead
])

R_IRIS, L_IRIS = 468, 473             # subject's right iris (image left) and left iris
R_IRIS_RING, L_IRIS_RING = (469, 470, 471, 472), (474, 475, 476, 477)


@lru_cache(maxsize=1)
def canonical_model() -> tuple[np.ndarray, np.ndarray]:
    """Return (vertices[468,3], triangles[M,3]) of the canonical face mesh."""
    verts, tris = [], []
    with open(MODELS_DIR / "canonical_face_model.obj", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(v) for v in line.split()[1:4]])
            elif line.startswith("f "):
                tris.append([int(p.split("/")[0]) - 1 for p in line.split()[1:4]])
    return np.asarray(verts, np.float64), np.asarray(tris, np.int32)


@dataclass(frozen=True)
class Similarity:
    s: float
    R: np.ndarray  # 3x3
    t: np.ndarray  # 3

    def apply(self, pts: np.ndarray) -> np.ndarray:
        return self.s * pts @ self.R.T + self.t

    def inverse(self, pts: np.ndarray) -> np.ndarray:
        return ((pts - self.t) @ self.R) / self.s


def umeyama(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None) -> Similarity:
    """Least-squares similarity transform mapping ``src`` onto ``dst`` (Umeyama, 1991)."""
    w = np.ones(len(src)) if weights is None else np.asarray(weights, np.float64)
    w = w / w.sum()
    mu_s, mu_d = w @ src, w @ dst
    xs, xd = src - mu_s, dst - mu_d
    cov = (xd * w[:, None]).T @ xs
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (w * (xs ** 2).sum(1)).sum()
    s = float(np.trace(np.diag(D) @ S) / var_s)
    return Similarity(s=s, R=R, t=mu_d - s * R @ mu_s)


def robust_similarity(src: np.ndarray, dst: np.ndarray, iters: int = 3) -> Similarity:
    """Iteratively re-weighted Umeyama so a few bad landmarks cannot skew the pose."""
    sim = umeyama(src, dst)
    for _ in range(iters):
        res = np.linalg.norm(sim.apply(src) - dst, axis=1)
        scale = 1.4826 * np.median(res) + 1e-6
        w = 1.0 / np.maximum(1.0, res / (2.0 * scale))  # Huber-style weights
        sim = umeyama(src, dst, w)
    return sim


def euler_degrees(R: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees.

    Positive yaw = nose turned towards image right, positive pitch = looking up,
    positive roll = head tilted counter-clockwise in the image.
    """
    yaw = np.degrees(np.arcsin(np.clip(R[0, 2], -1, 1)))
    pitch = np.degrees(np.arctan2(R[1, 2], R[2, 2]))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return float(yaw), float(pitch), float(roll)
