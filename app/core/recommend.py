"""Pick 10 frames for a shopper from their selfie analysis - deterministic scoring, no LLM.

Score = size fit (frame width vs. face width, the dominant term) + face-shape/frame-shape
styling rules used by Lenskart opticians + small diversity re-ranking so the 10 picks are not
ten near-identical frames.
"""
from __future__ import annotations

from app.core.face import FaceAnalysis
from app.core.frames import Catalog, FrameSpec
from app.core.render import fit_report

# Contrast rule: angular frames soften round faces, round frames soften angular faces.
STYLE = {
    "round":   {"rectangle": 1.0, "square": 0.9, "wayfarer": 0.9, "hexagon": 0.7, "geometric": 0.7, "browline": 0.6},
    "square":  {"round": 1.0, "oval": 0.9, "aviator": 0.8, "cat-eye": 0.7, "panto": 0.7},
    "oval":    {"wayfarer": 1.0, "square": 0.9, "rectangle": 0.9, "aviator": 0.8, "hexagon": 0.7, "round": 0.6,
                "cat-eye": 0.6, "panto": 0.6, "browline": 0.7, "oval": 0.5, "geometric": 0.6},
    "heart":   {"oval": 1.0, "round": 0.9, "aviator": 0.8, "rectangle": 0.6, "browline": 0.5},
    "oblong":  {"square": 1.0, "wayfarer": 0.9, "aviator": 0.8, "round": 0.7, "browline": 0.7},
    "diamond": {"cat-eye": 1.0, "oval": 0.9, "browline": 0.8, "round": 0.6},
}


def score(face: FaceAnalysis, f: FrameSpec) -> tuple[float, dict]:
    fit = fit_report(face, f)
    size = max(0.0, 1.0 - abs(fit["diff_mm"]) / 12.0)
    style = STYLE.get(face.face_shape, {}).get(f.shape, 0.3)
    real = 0.15 if f.source == "photo" else 0.0   # prefer real catalogue frames
    return 0.6 * size + 0.3 * style + real, fit


def recommend(face: FaceAnalysis, catalog: Catalog, n: int = 10, gender: str | None = None) -> list[dict]:
    pool = [f for f in catalog.frames if not gender or f.gender in (gender, "unisex")]
    scored = sorted(((score(face, f), f) for f in pool), key=lambda t: -t[0][0])
    picks: list[dict] = []
    seen_shape: dict[str, int] = {}
    seen_color: dict[str, int] = {}
    for (s, fit), f in scored:
        # Diversity: penalise repeated shape/colour by re-checking against the running picks.
        adj = s - 0.08 * seen_shape.get(f.shape, 0) - 0.05 * seen_color.get(f.color_name, 0)
        if picks and adj < picks[-1]["score"] - 0.25:
            continue
        picks.append({"frame": f, "score": round(adj, 3), "fit": fit,
                      "why": _why(face, f, fit)})
        seen_shape[f.shape] = seen_shape.get(f.shape, 0) + 1
        seen_color[f.color_name] = seen_color.get(f.color_name, 0) + 1
        if len(picks) >= n:
            break
    picks.sort(key=lambda p: -p["score"])
    return picks


def _why(face: FaceAnalysis, f: FrameSpec, fit: dict) -> str:
    parts = []
    if fit["verdict"] == "perfect":
        parts.append(f"{fit['frame_width_mm']:.0f} mm width matches your face")
    elif "slightly" in fit["verdict"]:
        parts.append(f"{fit['verdict']} by {abs(fit['diff_mm']):.0f} mm")
    if STYLE.get(face.face_shape, {}).get(f.shape, 0) >= 0.8:
        parts.append(f"{f.shape} suits a {face.face_shape} face")
    return " · ".join(parts) or f"{f.shape.title()} {f.color_name.lower()}"
