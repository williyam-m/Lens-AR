"""Parametric eyewear model, procedural catalog and real-photo catalog ingestion.

A frame is described by true millimetre measurements (lens width/height, bridge, temple length)
so that the renderer can place it on a face at its real size.  Frames come from two sources:

* ``procedural`` - generated here from shape families (no assets needed, fully 3D-renderable);
* ``photo``      - a Lenskart product photo cut out to RGBA (see ``scripts/ingest_catalog.py``);
  the front face of the frame is warped from the photo, temples are synthesised in 3D.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from app.core.catalog_review import EXCLUDED_PHOTO_IDS
from app.config import CATALOG_DIR

# Frame-width size bands in mm (assumed Lenskart bands; edit here if official limits differ).
SIZE_BANDS = [
    ("Extra Narrow", 0, 126),
    ("Narrow", 126, 131),
    ("Medium", 131, 136),
    ("Wide", 136, 141),
    ("Extra Wide", 141, 999),
]

SHAPES = ["round", "oval", "rectangle", "square", "wayfarer", "aviator", "cat-eye",
          "hexagon", "panto", "browline", "geometric"]


def size_band(width_mm: float) -> str:
    for name, lo, hi in SIZE_BANDS:
        if lo <= width_mm < hi:
            return name
    return SIZE_BANDS[-1][0]


@dataclass
class FrameSpec:
    id: str
    name: str
    brand: str
    shape: str
    rim: str                 # full | half | rimless
    material: str            # acetate | metal | tr90 | titanium
    color_name: str
    color: str               # frame hex colour
    lens_w: float            # mm
    lens_h: float            # mm
    bridge: float            # mm
    temple_len: float        # mm
    price: int               # INR
    lens_tint: tuple = (0.82, 0.90, 0.96)
    lens_alpha: float = 0.10
    accent: str | None = None  # temple / inner colour for two-tone frames
    gender: str = "unisex"
    texture: str | None = None  # path of RGBA front-view cutout for photo frames
    tex_lens_box: list | None = None  # [x0, y0, x1, y1] of the frame front within the texture (px)
    lens_mask: str | None = None  # path of the 8-bit lens-area mask aligned with ``texture``
    thumb: str | None = None      # path of the product thumbnail
    source: str = "procedural"    # procedural | photo
    tags: list = field(default_factory=list)
    kind: str = "eyeglasses"             # eyeglasses | sunglasses
    frame_width_mm: float | None = None  # measured hinge-to-hinge width (photo frames)
    lens_cy: float = 0.5                 # lens-centre height as a fraction of the texture height

    @property
    def rim_w(self) -> float:
        return {"acetate": 4.2, "tr90": 3.4, "metal": 1.5, "titanium": 1.3}[self.material] if self.rim != "rimless" else 0.8

    @property
    def width(self) -> float:
        """Overall front width in mm (hinge to hinge)."""
        if self.frame_width_mm:
            return self.frame_width_mm
        return 2 * self.lens_w + self.bridge + 2 * self.rim_w + 2.0

    @property
    def band(self) -> str:
        return size_band(self.width)

    def public(self) -> dict:
        d = asdict(self)
        d.update(width=round(self.width, 1), band=self.band, rim_w=self.rim_w)
        for k in ("texture", "tex_lens_box", "lens_mask", "thumb"):
            d.pop(k, None)
        d["lens_tint"] = list(self.lens_tint)
        return d


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# (n_x, n_y, taper(top-bottom width ratio change), cat-eye lift, aspect corner tweak)
_SHAPE_PARAMS = {
    "round": dict(n=2.0),
    "oval": dict(n=2.35),
    "rectangle": dict(n=4.6),
    "square": dict(n=4.0),
    "wayfarer": dict(n=3.4, taper=-0.14, top_flat=0.18),
    "aviator": dict(n=2.25, taper=0.24, drop=0.10),
    "cat-eye": dict(n=2.7, taper=0.12, lift=0.30),
    "hexagon": dict(n=0, sides=6),
    "panto": dict(n=2.1, top_flat=0.22),
    "browline": dict(n=3.0, taper=-0.06, top_flat=0.10),
    "geometric": dict(n=0, sides=8),
}


def lens_outline(shape: str, w: float, h: float, n_pts: int = 96) -> np.ndarray:
    """Closed lens outline in mm, centred on the lens, +x towards the temple, +y up."""
    p = _SHAPE_PARAMS.get(shape, _SHAPE_PARAMS["oval"])
    th = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    a, b = w / 2, h / 2
    if p.get("sides"):
        k = p["sides"]
        # Regular polygon with softened corners, stretched to the lens box.
        ang = (np.arange(k) + 0.5) * 2 * np.pi / k if k == 6 else np.arange(k) * 2 * np.pi / k + np.pi / k
        verts = np.c_[np.cos(ang), np.sin(ang)]
        verts = verts / np.abs(verts).max(0)
        pts = []
        for i in range(k):
            for t in np.linspace(0, 1, n_pts // k, endpoint=False):
                pts.append(verts[i] * (1 - t) + verts[(i + 1) % k] * t)
        pts = np.asarray(pts)
        x, y = pts[:, 0], pts[:, 1]
        x = np.convolve(np.r_[x[-4:], x, x[:4]], np.ones(5) / 5, "same")[4:-4]
        y = np.convolve(np.r_[y[-4:], y, y[:4]], np.ones(5) / 5, "same")[4:-4]
    else:
        n = p["n"]
        c, s = np.cos(th), np.sin(th)
        x = np.sign(c) * np.abs(c) ** (2 / n)
        y = np.sign(s) * np.abs(s) ** (2 / n)
    t = (y + 1) / 2  # 0 bottom .. 1 top
    x = x * (1 + p.get("taper", 0) * (t - 0.5) * 2)
    if "top_flat" in p:
        y = np.where(y > 0, y * (1 - p["top_flat"] * np.clip(np.abs(x), 0, 1)), y)
    if "lift" in p:  # cat-eye: raise the outer upper corner
        y = y + p["lift"] * _smoothstep(0.1, 1.0, x) * _smoothstep(-0.4, 0.8, y)
    if "drop" in p:  # aviator: lower inner-bottom corner
        y = y - p["drop"] * _smoothstep(-0.2, -1, x) * _smoothstep(0, -1, y)
    pts = np.c_[x * a, y * b]
    pts[:, 1] -= (pts[:, 1].max() + pts[:, 1].min()) / 2
    return pts


# ---------------------------------------------------------------------------------------------
# Procedural catalog
# ---------------------------------------------------------------------------------------------
_PALETTE = {
    "acetate": [("Gloss Black", "#17171a"), ("Tortoise", "#6b3f1d"), ("Crystal Grey", "#8d939a"),
                ("Havana Brown", "#4a2c17"), ("Wine Red", "#5e1626"), ("Navy Blue", "#16254d"),
                ("Olive Green", "#3d4a2a"), ("Rose Pink", "#c58a8a")],
    "metal": [("Gold", "#c9a14a"), ("Silver", "#b9bdc4"), ("Gunmetal", "#4d5259"),
              ("Rose Gold", "#c88d79"), ("Matte Black", "#202125")],
    "tr90": [("Blue", "#2a56b0"), ("Black", "#1a1a1d"), ("Teal", "#1f7a78"), ("Burgundy", "#6a1f33")],
    "titanium": [("Brushed Silver", "#aeb3ba"), ("Graphite", "#3a3d43"), ("Champagne", "#c8b48a")],
}
_BRANDS = ["Lenskart Air", "John Jacobs", "Vincent Chase", "Hustlr", "Lenskart Studio", "Aqualens"]
_SHAPE_RIM = {
    "round": ["full", "full", "rimless"], "oval": ["full", "half", "rimless"],
    "rectangle": ["full", "half", "rimless"], "square": ["full", "full"],
    "wayfarer": ["full"], "aviator": ["full", "full"], "cat-eye": ["full"],
    "hexagon": ["full", "full"], "panto": ["full"], "browline": ["half"], "geometric": ["full", "rimless"],
}
_SHAPE_MAT = {
    "round": ["metal", "acetate", "titanium"], "oval": ["metal", "tr90", "titanium"],
    "rectangle": ["tr90", "acetate", "titanium"], "square": ["acetate", "tr90"],
    "wayfarer": ["acetate"], "aviator": ["metal", "titanium"], "cat-eye": ["acetate", "metal"],
    "hexagon": ["metal", "acetate"], "panto": ["acetate", "metal"], "browline": ["acetate"],
    "geometric": ["metal", "acetate"],
}
_SHAPE_DIMS = {  # (lens_w, lens_h) mean in mm
    "round": (48, 48), "oval": (51, 40), "rectangle": (54, 36), "square": (52, 44), "wayfarer": (52, 42),
    "aviator": (57, 49), "cat-eye": (53, 42), "hexagon": (50, 44), "panto": (49, 42),
    "browline": (52, 41), "geometric": (51, 44),
}


def build_procedural_catalog(n_per_shape: int = 6, seed: int = 7) -> list[FrameSpec]:
    rng = random.Random(seed)
    out: list[FrameSpec] = []
    for shape in SHAPES:
        for i in range(n_per_shape):
            mat = rng.choice(_SHAPE_MAT[shape])
            rim = rng.choice(_SHAPE_RIM[shape])
            if mat in ("metal", "titanium") and rim == "rimless":
                pass
            cname, chex = rng.choice(_PALETTE[mat])
            lw0, lh0 = _SHAPE_DIMS[shape]
            lw = lw0 + rng.choice([-5, -3, -1, 0, 1, 3, 5])
            lh = max(34, lh0 + rng.choice([-3, -1, 0, 1, 3]))
            bridge = rng.choice([14, 16, 17, 18, 19, 20, 21])
            temple = rng.choice([135, 138, 140, 142, 145])
            brand = rng.choice(_BRANDS)
            price = rng.choice([1000, 1300, 1500, 1800, 2200, 2500, 3200, 4000, 4900, 6500, 8500])
            tint = (0.78, 0.88, 0.94) if rng.random() > 0.2 else (0.70, 0.78, 0.70)
            fid = f"LK{1000 + len(out)}"
            out.append(FrameSpec(
                id=fid, name=f"{brand} {shape.title().replace('-', ' ')} {fid[2:]}", brand=brand, shape=shape,
                rim=rim, material=mat, color_name=cname, color=chex, lens_w=float(lw), lens_h=float(lh),
                bridge=float(bridge), temple_len=float(temple), price=price, lens_tint=tint,
                lens_alpha=0.09 if rim != "rimless" else 0.07,
                accent="#d9d3c4" if (shape == "browline" and mat == "acetate") else None,
                gender=rng.choice(["unisex", "unisex", "men", "women"]), tags=[shape, mat, rim + "-rim"],
            ))
    return out


# ---------------------------------------------------------------------------------------------
# Catalog store
# ---------------------------------------------------------------------------------------------
class Catalog:
    def __init__(self, frames: list[FrameSpec]):
        self.frames = frames
        self.by_id = {f.id: f for f in frames}

    def get(self, fid: str) -> FrameSpec | None:
        return self.by_id.get(fid)


def load_catalog(directory: Path = CATALOG_DIR) -> Catalog:
    """Load ``catalog.json`` (written by the ingest script) merged on top of the procedural set."""
    frames = build_procedural_catalog()
    idx = directory / "catalog.json"
    if idx.exists():
        raw = json.loads(idx.read_text())
        real = []
        for r in raw:
            if r["id"] in EXCLUDED_PHOTO_IDS:
                continue
            if not all(r.get(k) and (directory / r[k]).is_file() for k in ("texture", "lens_mask", "thumb")):
                continue
            r["lens_tint"] = tuple(r.get("lens_tint", (0.82, 0.90, 0.96)))
            for k in ("texture", "lens_mask", "thumb"):
                if r.get(k):
                    r[k] = str(directory / r[k])
            real.append(FrameSpec(**r))
        # Real Lenskart frames first; procedural ones remain available as a fallback/extra.
        frames = real + frames if real else frames
    return Catalog(frames)


def hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)
