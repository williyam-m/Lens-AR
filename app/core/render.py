"""Photo-real eyewear compositing on a single selfie - pure computer vision, CPU only.

Pipeline for one (selfie, frame) pair
------------------------------------
1. **Frame asset** - an RGBA front-view texture plus a lens mask, either cut out of the Lenskart
   product photo (``scripts/ingest_catalog.py``) or rasterised from the parametric frame model.
2. **3D placement** - the front is a curved, pantoscopically tilted surface in the canonical head
   frame, anchored to the subject's own pupils and nose bridge and sized in true millimetres
   (iris-calibrated scale).  It is split into vertical strips; each strip is projected with the
   head pose and warped with a homography, so on a turned head the frame foreshortens and wraps
   instead of behaving like a flat sticker.
3. **Temples** - 3D ribbons from the hinges back to the ears, occluded by the face silhouette on
   the far side and by hair on the near side.
4. **Relighting** - frame colour is matched to the scene light (exposure, colour cast, light
   direction), a soft contact shadow is cast onto the skin, lenses get tint, edge thickness and
   a faint reflection, and the frame layer is degraded to the photo's own sharpness and noise.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from app.core.face import FaceAnalysis
from app.core.frames import FrameSpec, hex_to_rgb, lens_outline

N_STRIPS = 12
WRAP_MM = 7.0          # how far the outer hinge sits behind the bridge plane (face-form wrap)
PANTO_TAN = 0.14       # ~8 degree pantoscopic tilt: the lower rim sits closer to the cheeks
PUPIL_ABOVE_BOX_MM = 2.5  # pupils sit slightly above the lens box centre on a correct fit
PROC_PPM = 7.0         # px per mm for procedurally rasterised frames


@dataclass
class FrameAsset:
    rgba: np.ndarray       # uint8 HxWx4, straight alpha
    lens: np.ndarray       # uint8 HxW, 255 inside lenses
    ppm: float             # texture px per mm
    cy: float              # lens-centre row (px)
    sunglass: bool


_asset_cache: dict[str, FrameAsset] = {}
_asset_lock = threading.Lock()


def _proc_texture(f: FrameSpec) -> FrameAsset:
    """Rasterise a parametric frame into the same texture format as product-photo frames."""
    ppm, ss = PROC_PPM, 16  # cv2 fixed-point shift=4 -> 16x sub-pixel precision
    W = f.width
    r = f.rim_w
    Hmm = f.lens_h + 2 * r + 10
    w_px, h_px = int(round(W * ppm)), int(round(Hmm * ppm))
    cx, cy = w_px / 2, h_px / 2
    alpha = np.zeros((h_px, w_px), np.uint8)
    lens = np.zeros((h_px, w_px), np.uint8)

    def to_px(pts_mm):
        p = np.c_[cx + pts_mm[:, 0] * ppm, cy - pts_mm[:, 1] * ppm]
        return np.round(p * ss).astype(np.int32)

    off = f.bridge / 2 + f.lens_w / 2
    for side in (-1, 1):
        inner = lens_outline(f.shape, f.lens_w, f.lens_h)
        inner[:, 0] *= side
        inner[:, 0] += side * off
        c = inner.mean(0)
        outer = (inner - c) * [(f.lens_w + 2 * r) / f.lens_w, (f.lens_h + 2 * r) / f.lens_h] + c
        ring = np.zeros_like(alpha)
        if f.rim == "rimless":
            cv2.polylines(ring, [to_px(inner)], True, 110, max(1, int(0.9 * ppm)), cv2.LINE_AA, 4)
        else:
            cv2.fillPoly(ring, [to_px(outer)], 255, cv2.LINE_AA, 4)
            cv2.fillPoly(ring, [to_px(inner)], 0, cv2.LINE_AA, 4)
            if f.rim == "half":
                ring[int(cy + 0.05 * f.lens_h * ppm):] = 0
                cv2.polylines(ring, [to_px(inner)], True, 70, 1, cv2.LINE_AA, 4)
        alpha = np.maximum(alpha, ring)
        cv2.fillPoly(lens, [to_px(inner)], 255, cv2.LINE_AA, 4)
        # end piece / hinge block
        x_out = inner[:, 0].max() if side > 0 else inner[:, 0].min()
        top = inner[:, 1].max() * 0.55
        eh = max(2.6, r * 0.9)
        x_end = side * (W / 2)
        blk = np.array([[x_out, top + eh / 2], [x_end, top + eh / 2], [x_end, top - eh / 2], [x_out, top - eh / 2]])
        cv2.fillPoly(alpha, [to_px(blk)], 255, cv2.LINE_AA, 4)
    # bridge
    by = f.lens_h * 0.22
    bt = max(1.6, r * 0.75) * ppm
    p0, p1 = to_px(np.array([[-f.bridge / 2 - 1, by], [f.bridge / 2 + 1, by]]))
    cv2.line(alpha, tuple(p0), tuple(p1), 255, int(bt), cv2.LINE_AA, 4)
    if f.shape == "aviator" or (f.shape == "browline" and f.material != "acetate"):
        p0, p1 = to_px(np.array([[-f.bridge / 2 - 4, f.lens_h * 0.48], [f.bridge / 2 + 4, f.lens_h * 0.48]]))
        cv2.line(alpha, tuple(p0), tuple(p1), 255, max(2, int(1.2 * ppm)), cv2.LINE_AA, 4)
    lens = np.minimum(lens, 255 - alpha)

    # Colour: base + material-dependent highlight along the top of the rim.
    base = hex_to_rgb(f.color)
    yy = np.linspace(1, 0, h_px, dtype=np.float32)[:, None]
    shade = 0.78 + 0.32 * yy ** 1.5
    rgb = base[None, None, :] * shade[..., None]
    if f.material in ("metal", "titanium"):
        stripe = np.exp(-((yy - 0.62) / 0.05) ** 2)
        rgb = rgb + 120 * stripe[..., None]
    else:
        spec = np.exp(-((yy - 0.70) / 0.04) ** 2) * 0.35
        rgb = rgb * (1 - spec[..., None]) + 255 * spec[..., None] * 0.6
    if f.accent:
        acc = hex_to_rgb(f.accent)
        lower = (yy < 0.45).astype(np.float32)[..., None]
        rgb = rgb * (1 - lower) + acc * shade[..., None] * lower
    rgb = np.broadcast_to(rgb, (h_px, w_px, 3))
    rgba = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), alpha])
    return FrameAsset(rgba, lens, ppm, cy, sunglass=False)


def frame_asset(f: FrameSpec) -> FrameAsset:
    with _asset_lock:
        a = _asset_cache.get(f.id)
    if a is not None:
        return a
    if f.texture:
        bgra = cv2.imread(f.texture, cv2.IMREAD_UNCHANGED)
        rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
        lens = cv2.imread(f.lens_mask, cv2.IMREAD_GRAYSCALE) if f.lens_mask else np.zeros(rgba.shape[:2], np.uint8)
        sunglass = f.lens_alpha > 0.3
        if sunglass:
            # Real tinted lenses still let the eyes through a little.
            a = rgba[..., 3].astype(np.float32) * (1 - 0.22 * lens.astype(np.float32) / 255)
            rgba = rgba.copy()
            rgba[..., 3] = a.astype(np.uint8)
        a = FrameAsset(rgba, lens, rgba.shape[1] / f.width, f.lens_cy * rgba.shape[0], sunglass)
    else:
        a = _proc_texture(f)
    with _asset_lock:
        if len(_asset_cache) > 512:
            _asset_cache.clear()
        _asset_cache[f.id] = a
    return a


# ---------------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------------
@dataclass
class Placement:
    origin: np.ndarray   # canonical-space anchor (frame centre on the front surface)
    upm: float           # canonical units per mm


def _placement(face: FaceAnalysis, f: FrameSpec) -> Placement:
    inv = face.sim.inverse
    Q = face.landmarks
    pupils = inv(Q[[468, 473]])
    nasion = inv(Q[[168, 6]]).mean(0)
    brows = inv(Q[[105, 334]])
    upm = 1.0 / face.mm_per_unit
    y = pupils[:, 1].mean() - PUPIL_ABOVE_BOX_MM * upm
    # Front sits on the nose pads, a few mm in front of the nasion and clear of the brow ridge.
    z = max(nasion[2] + 3.0 * upm, brows[:, 2].max() + 2.0 * upm)
    x = pupils[:, 0].mean() * 0.5 + nasion[0] * 0.5
    return Placement(np.array([x, y, z]), upm)


def _front_points(pl: Placement, X_mm: np.ndarray, Y_mm: np.ndarray, half_w: float) -> np.ndarray:
    wrap = WRAP_MM * (X_mm / half_w) ** 2
    Z = -wrap + PANTO_TAN * Y_mm
    return pl.origin + np.stack([X_mm, Y_mm, Z], -1) * pl.upm


def _project(face: FaceAnalysis, P: np.ndarray) -> np.ndarray:
    Q = face.sim.apply(P.reshape(-1, 3))
    return np.c_[Q[:, 0], -Q[:, 1], Q[:, 2]].reshape(P.shape)


def _warp_front(face, asset: FrameAsset, f: FrameSpec, pl: Placement, roi):
    """Render the frame front into ROI-sized premultiplied RGBA and lens-mask layers."""
    x0, y0, rw, rh = roi
    th, tw = asset.rgba.shape[:2]
    half_w = f.width / 2
    us = np.linspace(0, tw, N_STRIPS + 1)
    X = (us - tw / 2) / asset.ppm
    Ytop, Ybot = asset.cy / asset.ppm, (asset.cy - th) / asset.ppm
    top = _project(face, _front_points(pl, X, np.full_like(X, Ytop), half_w))
    bot = _project(face, _front_points(pl, X, np.full_like(X, Ybot), half_w))

    rgba = asset.rgba.astype(np.float32)
    rgba[..., :3] *= rgba[..., 3:] / 255.0           # premultiply
    lens = asset.lens.astype(np.float32)
    acc = np.zeros((rh, rw, 4), np.float32)
    lacc = np.zeros((rh, rw), np.float32)
    for i in range(N_STRIPS):
        d = (np.array([top[i, :2], top[i + 1, :2], bot[i + 1, :2], bot[i, :2]]) - [x0, y0]).astype(np.float32)
        area = 0.5 * ((d[1, 0] - d[0, 0]) * (d[3, 1] - d[0, 1]) - (d[3, 0] - d[0, 0]) * (d[1, 1] - d[0, 1]))
        if area <= 1.0:   # strip turned edge-on / back-facing
            continue
        u0, u1 = int(np.floor(us[i])), int(np.ceil(us[i + 1]))
        u0e, u1e = max(0, u0 - 1), min(tw, u1 + 1)   # 1px overlap hides seams
        s = np.float32([[us[i] - u0e, 0], [us[i + 1] - u0e, 0], [us[i + 1] - u0e, th], [us[i] - u0e, th]])
        H = cv2.getPerspectiveTransform(s, d)
        # Only warp into the strip's own bounding box (much cheaper than the full ROI).
        bx0, by0 = np.floor(d.min(0)).astype(int) - 2
        bx1, by1 = np.ceil(d.max(0)).astype(int) + 2
        bx0, by0 = max(bx0, 0), max(by0, 0)
        bx1, by1 = min(bx1, rw), min(by1, rh)
        if bx1 <= bx0 or by1 <= by0:
            continue
        T = np.array([[1, 0, -bx0], [0, 1, -by0], [0, 0, 1]], np.float64) @ H
        size = (bx1 - bx0, by1 - by0)
        part = cv2.warpPerspective(rgba[:, u0e:u1e], T, size, flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        lp = cv2.warpPerspective(lens[:, u0e:u1e], T, size, flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        sub = acc[by0:by1, bx0:bx1]
        a = part[..., 3:] / 255.0
        sub *= 1 - a
        sub += part
        lacc[by0:by1, bx0:bx1] = np.maximum(lacc[by0:by1, bx0:bx1], lp)
    acc[..., 3] = np.clip(acc[..., 3], 0, 255)
    return acc, np.clip(lacc / 255.0, 0, 1) * (1 - acc[..., 3] / 255.0), (top, bot)


def _temples(face: FaceAnalysis, f: FrameSpec, pl: Placement, asset: FrameAsset, roi, face_hull, hair):
    """Draw both temple arms as shaded 3D ribbons, with silhouette/hair occlusion."""
    x0, y0, rw, rh = roi
    inv = face.sim.inverse
    Q = face.landmarks
    half_w = f.width / 2
    layer = np.zeros((rh, rw, 4), np.float32)
    color = hex_to_rgb(f.color)
    thick = {"acetate": 4.5, "tr90": 3.8, "metal": 1.8, "titanium": 1.6}[f.material]
    hinge_y = min(asset.cy / asset.ppm * 0.55, f.lens_h * 0.32)
    R = face.sim.R
    for side, ear_ids in ((-1, (234, 127)), (1, (454, 356))):
        hinge = _front_points(pl, np.array([side * (half_w - 1.0)]), np.array([hinge_y]), half_w)[0]
        ear = inv(Q[list(ear_ids)]).mean(0)
        # The ear's helix root sits ~10 mm behind the tragion-ish landmarks and at eye height.
        end = np.array([side * max(abs(ear[0]) + 0.3 * pl.upm, abs(hinge[0]) - 4 * pl.upm),
                        hinge[1] - 4 * pl.upm, ear[2] - 12 * pl.upm])
        n = 10
        t = np.linspace(0, 1, n)[:, None]
        path = hinge * (1 - t) + end * t
        path[:, 0] += side * np.sin(np.pi * t[:, 0]) * 2.5 * pl.upm   # slight outward bow over the cheek
        h = (thick * (1 - 0.35 * t[:, 0]))[:, None] * pl.upm
        upper = _project(face, path + np.c_[np.zeros(n), h[:, 0] / 2, np.zeros(n)])[:, :2] - [x0, y0]
        lower = _project(face, path - np.c_[np.zeros(n), h[:, 0] / 2, np.zeros(n)])[:, :2] - [x0, y0]
        poly = np.vstack([upper, lower[::-1]])
        m = np.zeros((rh, rw), np.uint8)
        cv2.fillPoly(m, [np.round(poly * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        mf = m.astype(np.float32) / 255
        # Fade out as it tucks behind the ear.
        ex, ey = lower[-1]
        hx, hy = lower[0]
        yy, xx = np.mgrid[0:rh, 0:rw]
        L = max(np.hypot(ex - hx, ey - hy), 1)
        proj = ((xx - hx) * (ex - hx) + (yy - hy) * (ey - hy)) / L ** 2
        mf *= np.clip((0.97 - proj) / 0.15, 0, 1)
        facing = side * R[2, 0]   # z-component of the head-side normal after rotation
        if facing < 0.10:
            mf *= 1 - face_hull     # far / frontal side: hidden behind the face
        mf *= 1 - 0.9 * hair
        shade = np.clip(1.0 - 0.45 * np.clip(proj, 0, 1), 0.5, 1)[..., None]
        layer[..., :3] += (color * shade * mf[..., None]) * (1 - layer[..., 3:] / 255)
        layer[..., 3] = 255 - (255 - layer[..., 3]) * (1 - mf)
    return layer


# ---------------------------------------------------------------------------------------------
# Compositing
# ---------------------------------------------------------------------------------------------
_FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
              152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


@dataclass
class RenderResult:
    image: np.ndarray
    ms: float
    cpu_s: float
    fit: dict


def fit_report(face: FaceAnalysis, f: FrameSpec) -> dict:
    """Compare the frame's true width to the face's true width (iris-calibrated)."""
    from app.core.frames import size_band
    ideal = face.face_width_mm * FIT_RATIO
    diff = f.width - ideal
    if abs(diff) <= 3.5:
        verdict = "perfect"
    elif diff > 0:
        verdict = "slightly wide" if diff <= 7 else "too wide"
    else:
        verdict = "slightly narrow" if diff >= -7 else "too narrow"
    return {"frame_width_mm": round(f.width, 1), "ideal_width_mm": round(ideal, 1),
            "diff_mm": round(diff, 1), "verdict": verdict, "frame_band": f.band,
            "face_band": size_band(ideal)}


# Frame width (hinge to hinge) that sits flush with the face: the landmark 234-454 span is measured
# at the cheekbones, a little wider than the temples where a frame actually ends.
FIT_RATIO = 0.985


def render(face: FaceAnalysis, f: FrameSpec, max_side: int = 1280) -> RenderResult:
    t0, c0 = time.perf_counter(), time.thread_time()
    img = face.image
    H, W = img.shape[:2]
    asset = frame_asset(f)
    pl = _placement(face, f)

    # ROI around the head so all heavy work is local.
    L = face.px(np.arange(468))
    fx0, fy0 = L.min(0)
    fx1, fy1 = L.max(0)
    fw = fx1 - fx0
    x0, y0 = int(max(0, fx0 - 0.45 * fw)), int(max(0, fy0 - 0.2 * fw))
    x1, y1 = int(min(W, fx1 + 0.45 * fw)), int(min(H, fy1 + 0.1 * fw))
    roi = (x0, y0, x1 - x0, y1 - y0)
    rh, rw = y1 - y0, x1 - x0

    hull = np.zeros((rh, rw), np.uint8)
    cv2.fillPoly(hull, [np.round((L[_FACE_OVAL] - [x0, y0]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    hull_f = cv2.GaussianBlur(hull, (0, 0), max(1.0, fw * 0.004)).astype(np.float32) / 255
    hair = face.hair_mask[y0:y1, x0:x1] if face.hair_mask is not None else np.zeros((rh, rw), np.float32)

    front, lens, _ = _warp_front(face, asset, f, pl, roi)
    temples = _temples(face, f, pl, asset, roi, hull_f, hair)

    # Frame layer = front over temples (premultiplied).
    a_f = front[..., 3:] / 255
    frame = front + temples * (1 - a_f)
    alpha = np.clip(frame[..., 3] / 255, 0, 1)

    # --- relight the frame to the scene ---
    lt = face.light
    expo = float(np.clip(0.62 + 0.62 * lt.brightness, 0.68, 1.12))
    gain = np.array(lt.gain, np.float32)
    xx = (np.arange(rw, dtype=np.float32) - rw / 2) / max(rw / 2, 1)
    yy = (np.arange(rh, dtype=np.float32) - rh / 2) / max(rh / 2, 1)
    directional = 1 + 0.16 * lt.direction[0] * xx[None, :] - 0.10 * lt.direction[1] * yy[:, None]
    frame[..., :3] *= (expo * gain)[None, None, :] * directional[..., None]

    crop = img[y0:y1, x0:x1].astype(np.float32)

    # --- contact shadow on the skin ---
    sig = max(1.5, fw * 0.010)
    off = np.array([-lt.direction[0], 1.0 - 0.5 * max(lt.direction[1], -1)]) * fw * 0.012
    M = np.float32([[1, 0, off[0]], [0, 1, off[1]]])
    sh = cv2.warpAffine(alpha, M, (rw, rh))
    sh = cv2.GaussianBlur(sh, (0, 0), sig)
    strength = 0.30 + 0.25 * lt.contrast
    crop *= (1 - strength * sh * hull_f * (1 - alpha))[..., None]
    # Soft ambient occlusion where the pads touch the nose.
    ao = cv2.GaussianBlur(alpha, (0, 0), sig * 2.5)
    crop *= (1 - 0.10 * ao * hull_f)[..., None]

    # --- lenses: tint, edge thickness, reflection ---
    if lens.any():
        tint = np.array(f.lens_tint, np.float32)
        la = f.lens_alpha if not asset.sunglass else 0.0
        crop = crop * (1 - lens[..., None] * la * (1 - tint))
        edge = np.clip(lens - cv2.erode(lens, np.ones((5, 5), np.uint8), iterations=max(1, int(fw / 220))), 0, 1)
        crop *= (1 - 0.12 * cv2.GaussianBlur(edge, (0, 0), 1.2))[..., None]
        refl = np.clip(0.5 + 0.9 * (-xx[None, :] * 0.6 - yy[:, None]) , 0, 1) ** 3
        refl_a = 0.10 * lens * refl * (0.6 + 0.4 * lt.brightness)
        crop = crop * (1 - refl_a[..., None]) + 255 * refl_a[..., None]

    # --- match photo sharpness ---
    blur = float(np.clip((1 - face.sharpness) * 1.6 * fw / 400, 0, 3.0)) + 0.35
    frame = cv2.GaussianBlur(frame, (0, 0), blur)
    alpha = np.clip(frame[..., 3] / 255, 0, 1)

    out = crop * (1 - alpha[..., None]) + frame[..., :3]
    if face.noise_sigma > 0.6:
        rng = np.random.default_rng(1234)
        n = rng.normal(0, face.noise_sigma * 0.9, (rh, rw, 1)).astype(np.float32)
        out += n * alpha[..., None]
    res = img.copy()
    res[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)

    if max(res.shape[:2]) > max_side:
        s = max_side / max(res.shape[:2])
        res = cv2.resize(res, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return RenderResult(res, (time.perf_counter() - t0) * 1e3, time.thread_time() - c0, fit_report(face, f))
