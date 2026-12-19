"""Turn the raw Lenskart practice-set product photos into a try-on ready frame catalog.

For every PID folder we:

1. pick the best *front view* product photo (white background, wide, left/right symmetric);
2. matte the frame from the white background (soft alpha from colour distance);
3. find each lens opening and clear it, so temples seen *through* the lens in the studio
   photo disappear and the selfie shows through a tinted lens instead;
4. measure the frame in pixels, convert to millimetres with the studio scale and assign a
   Lenskart size band;
5. classify the shape family from the lens outline and write ``catalog.json``.

Pure OpenCV/NumPy - no model or network call. Usage::

    python -m scripts.ingest_catalog [--src data/AI_Tryon_Synthetic_Data/PID] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.catalog_review import EXCLUDED_PHOTO_IDS
from app.config import CATALOG_DIR, DATA_DIR  # noqa: E402
from app.core.frames import size_band  # noqa: E402

SRC = DATA_DIR / "AI_Tryon_Synthetic_Data" / "PID"
TEX_W = 900          # texture width the cutout is normalised to (frame spans the full width)
# Studio product shots use a fixed camera, so frame pixel width tracks real width. The scale is
# calibrated so the median catalogue frame lands at 138 mm (typical adult optical frame).
TARGET_MEDIAN_MM = 138.0
_CANDIDATE = re.compile(r"(__front|__thumb|poc__g|ads_product_src__p|stock_)", re.I)
# Product photos are framed to fill the canvas, so pixel width carries no absolute scale. Lens
# *height* varies far less across optical frames than width does (B-measure ~ 40 +/- 4 mm), so we
# anchor scale on it and let the frame's own proportions determine its width and size band.
LENS_H_PRIOR_MM = 40.0


def _read_rgb(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _matte(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Soft alpha of the non-background pixels and the estimated background colour."""
    h, w = rgb.shape[:2]
    b = max(4, min(h, w) // 40)
    border = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
                             rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)]).astype(np.float32)
    bg = np.median(border, axis=0)
    diff = np.abs(rgb.astype(np.float32) - bg).max(axis=2)
    alpha = np.clip((diff - 10.0) / 28.0, 0, 1)
    return alpha.astype(np.float32), bg


def _score_candidate(rgb: np.ndarray) -> tuple[float, dict]:
    alpha, bg = _matte(rgb)
    if bg.min() < 200:          # not a product shot on white
        return -1.0, {}
    m = (alpha > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return -1.0, {}
    keep = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1]
    big = stats[keep[0], cv2.CC_STAT_AREA]
    mask = np.isin(lab, [k for k in keep if stats[k, cv2.CC_STAT_AREA] > 0.05 * big]).astype(np.uint8)
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    aspect = bw / max(bh, 1)
    crop = mask[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
    sym = 1.0 - np.abs(crop - crop[:, ::-1]).sum() / max(crop.sum() * 2, 1)
    # Two lens openings of similar size = front view.
    holes = _lens_holes(mask[y0:y1 + 1, x0:x1 + 1])
    two = 1.0 if len(holes) == 2 else 0.0
    touches = x0 <= 2 or x1 >= rgb.shape[1] - 3
    score = sym * 2 + two + min(aspect, 3.2) / 3.2 - (1.5 if touches else 0) - (1.0 if aspect < 1.8 else 0)
    return float(score), {"box": (x0, y0, x1, y1), "alpha": alpha, "mask": mask}


def _lens_holes(mask: np.ndarray) -> list[np.ndarray]:
    """Return per-lens filled convex hulls (image coords of the crop), left lens first."""
    h, w = mask.shape
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    inv = (1 - closed).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(inv, 4)
    holes = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if x == 0 or y == 0 or x + cw >= w or y + ch >= h:
            continue  # touches the border -> outside background
        if area < 0.01 * w * h:
            continue
        holes.append((cent[i][0], lab == i))
    if not holes:
        return []
    # Merge fragments (temples crossing a lens split it) into left / right halves.
    out = []
    for side in (0, 1):
        parts = [m for cx, m in holes if (cx < w / 2) == (side == 0)]
        if not parts:
            continue
        pts = np.column_stack(np.nonzero(np.logical_or.reduce(parts)))[:, ::-1].astype(np.int32)
        out.append(cv2.convexHull(pts))
    return out


def _classify_shape(hull: np.ndarray) -> tuple[str, float, float]:
    x, y, w, h = cv2.boundingRect(hull)
    area = cv2.contourArea(hull)
    fill = area / max(w * h, 1)               # 0.785 ellipse .. 1.0 rectangle
    aspect = w / max(h, 1)
    approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
    pts = hull.reshape(-1, 2)
    top_w = np.ptp(pts[pts[:, 1] < y + 0.25 * h][:, 0]) if (pts[:, 1] < y + 0.25 * h).any() else w
    bot_w = np.ptp(pts[pts[:, 1] > y + 0.75 * h][:, 0]) if (pts[:, 1] > y + 0.75 * h).any() else w
    taper = (top_w - bot_w) / max(w, 1)
    if fill < 0.80 and aspect < 1.12:
        shape = "round"
    elif 5 <= len(approx) <= 7 and fill < 0.86:
        shape = "hexagon"
    elif taper > 0.22 and aspect < 1.35:
        shape = "aviator"
    elif taper > 0.18:
        shape = "cat-eye" if aspect > 1.3 else "wayfarer"
    elif fill > 0.88:
        shape = "rectangle" if aspect > 1.3 else "square"
    elif fill < 0.83:
        shape = "oval" if aspect > 1.12 else "round"
    else:
        shape = "rectangle" if aspect > 1.45 else ("panto" if taper < -0.05 else "square")
    return shape, float(aspect), float(fill)


_COLOR_NAMES = [
    ("Black", (25, 25, 28)), ("Gunmetal", (80, 84, 90)), ("Grey", (140, 144, 150)), ("Silver", (190, 192, 196)),
    ("Brown", (90, 55, 30)), ("Tortoise", (110, 70, 35)), ("Gold", (200, 165, 80)), ("Red", (200, 50, 60)),
    ("Pink", (225, 120, 140)), ("Blue", (40, 70, 160)), ("Navy", (25, 35, 75)), ("Green", (50, 100, 60)),
    ("Transparent", (215, 215, 210)), ("Purple", (110, 60, 130)), ("Maroon", (100, 25, 40)),
]


def _name_color(rgb) -> str:
    rgb = np.asarray(rgb, np.float32)
    return min(_COLOR_NAMES, key=lambda c: np.linalg.norm(rgb - np.array(c[1], np.float32)))[0]


_PAL_LAB = cv2.cvtColor(np.array([[c[1] for c in _COLOR_NAMES]], np.uint8), cv2.COLOR_RGB2LAB)[0].astype(np.float32)


def _dominant_color(pixels: np.ndarray) -> tuple[str, np.ndarray]:
    """Vote every opaque frame pixel to its nearest named colour (in Lab) and return the winner.

    Voting is far more robust than a median for two-tone / tortoise frames, and very light,
    low-chroma pixels are what a crystal frame looks like on a white studio background.
    """
    if len(pixels) == 0:
        return "Black", np.array([30, 30, 30])
    px = pixels[:: max(1, len(pixels) // 6000)].astype(np.uint8)
    lab = cv2.cvtColor(px[None], cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    d = ((lab[:, None, :] - _PAL_LAB[None]) ** 2).sum(-1)
    idx = d.argmin(1)
    chroma = np.hypot(lab[:, 1] - 128, lab[:, 2] - 128)
    idx[(lab[:, 0] > 200) & (chroma < 10)] = [n for n, _ in _COLOR_NAMES].index("Transparent")
    votes = np.bincount(idx, minlength=len(_COLOR_NAMES))
    win = int(votes.argmax())
    return _COLOR_NAMES[win][0], np.median(px[idx == win], axis=0)


def _rim_type(alpha: np.ndarray, hulls: list[np.ndarray]) -> str:
    """full / half / rimless from how much frame material surrounds the top vs bottom of each lens."""
    if not hulls:
        return "half"
    tops, bots = [], []
    k = max(3, alpha.shape[1] // 150)
    for hull in hulls:
        m = np.zeros(alpha.shape, np.uint8)
        cv2.fillConvexPoly(m, hull, 1)
        ring = cv2.dilate(m, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) - m
        ys, xs = np.nonzero(ring)
        if len(ys) == 0:
            continue
        cy = (ys.min() + ys.max()) / 2
        a = alpha[ys, xs]
        tops.append(a[ys < cy].mean() if (ys < cy).any() else 0)
        bots.append(a[ys >= cy].mean() if (ys >= cy).any() else 0)
    top, bot = float(np.mean(tops or [1])), float(np.mean(bots or [1]))
    if top < 0.35:
        return "rimless"
    if bot < 0.45 and top > 0.55:
        return "half"
    return "full"


def _open_lens_hulls(alpha: np.ndarray) -> list[np.ndarray]:
    """Lens areas of half-rim / rimless frames, which have no closed hole: per side, the convex hull
    of the frame material (temples and end-pieces trimmed), minus the material itself."""
    h, w = alpha.shape
    op = (alpha > 0.5).astype(np.uint8)
    out = []
    for x0, x1 in ((int(0.07 * w), w // 2 - int(0.04 * w)), (w // 2 + int(0.04 * w), int(0.93 * w))):
        ys, xs = np.nonzero(op[:, x0:x1])
        if len(xs) < 50:
            continue
        pts = np.c_[xs + x0, ys].astype(np.int32)
        out.append(cv2.convexHull(pts))
    return out


def _rim_thickness_px(alpha: np.ndarray) -> float:
    m = (alpha > 0.5).astype(np.uint8)
    if m.sum() < 50:
        return 0.0
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    return float(2 * np.percentile(dt[m > 0], 90))


def clean_lower_edge(tex: np.ndarray, lens: np.ndarray) -> int:
    """Remove studio floor reflections below the rims, returning the crop height."""
    h, w = lens.shape
    alpha = tex[..., 3]
    # A long, sparse tail after BOTH lens openings is a reflection. Find
    # the contact point from the last broad row of the actual bottom rims.
    ys = np.flatnonzero((lens > 128).any(axis=1))
    if ys.size and ys[-1] < h * .88:
        rows = np.count_nonzero(alpha > 64, axis=1)
        broad = np.flatnonzero(rows > w * .14)
        if broad.size and ys[-1] <= broad[-1] < h * .91:
            end = int(broad[-1]) + 2
            if rows[end:].max(initial=0) < w * .1:
                return end

    # Shallow grey contact shadows touch the rim and otherwise survive
    # connected-component cleanup. Protect the opaque and coloured rim.
    edge = tex[-max(3, w // 90):]
    rgb = edge[..., :3]
    grey = (np.ptp(rgb, axis=2) < 10) & (rgb.min(axis=2) > 165)
    edge[grey, 3] = 0
    return h


def process_pid(pid_dir: Path) -> dict | None:
    cands = sorted(p for p in pid_dir.iterdir() if _CANDIDATE.search(p.name) and p.suffix.lower() in
                   (".png", ".jpg", ".jpeg", ".webp"))
    best = None
    for p in cands:
        rgb = _read_rgb(p)
        if rgb is None:
            continue
        if max(rgb.shape[:2]) > 1400:
            s = 1400 / max(rgb.shape[:2])
            rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        score, info = _score_candidate(rgb)
        if score > 1.6 and (best is None or score > best[0]):
            best = (score, p, rgb, info)
    if best is None:
        return None
    score, path, rgb, info = best
    x0, y0, x1, y1 = info["box"]
    pad = 4
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(rgb.shape[1] - 1, x1 + pad), min(rgb.shape[0] - 1, y1 + pad)
    crop = rgb[y0:y1 + 1, x0:x1 + 1]
    alpha = info["alpha"][y0:y1 + 1, x0:x1 + 1] * info["mask"][y0:y1 + 1, x0:x1 + 1].astype(np.float32)
    alpha = np.maximum(alpha, cv2.GaussianBlur(alpha, (3, 3), 0) * 0.6) * (info["alpha"][y0:y1 + 1, x0:x1 + 1] > 0.02)
    src_w_px = crop.shape[1]

    holes = _lens_holes((alpha > 0.5).astype(np.uint8))
    lens = np.zeros(alpha.shape, np.uint8)
    sunglass = len(holes) < 2
    if sunglass:
        # No closed lens openings: either tinted lenses (opaque) or a half-rim/rimless frame (open).
        open_hulls = _open_lens_hulls(alpha)
        inside = np.zeros(alpha.shape, np.uint8)
        for hh in open_hulls:
            cv2.fillConvexPoly(inside, hh, 1)
        if inside.any() and float(alpha[inside > 0].mean()) < 0.45:
            sunglass, holes = False, open_hulls
    if not sunglass:
        for hull in holes:
            cv2.fillConvexPoly(lens, hull, 255)
        lens = cv2.erode(lens, np.ones((3, 3), np.uint8))
        # Remove anything visible through the lens (temples, reflections) - the selfie will show instead.
        alpha = alpha * (1 - lens.astype(np.float32) / 255)
    else:
        # Dark/tinted lenses: lens area = filled frame interior, keep texture but mark as lens.
        filled = (alpha > 0.5).astype(np.uint8)
        cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(lens, cnts, -1, 255, -1)

    # Frame colour = median of strongly opaque pixels; temple colour from the outer ends.
    op = alpha > 0.8
    color = np.median(crop[op], axis=0) if op.any() else np.array([30, 30, 30])
    w = crop.shape[1]
    ends = op.copy()
    ends[:, int(0.08 * w):int(0.92 * w)] = False
    temple = np.median(crop[ends], axis=0) if ends.sum() > 20 else color
    lens_rgb = np.median(crop[lens > 0], axis=0) if (lens > 0).any() else np.array([235, 240, 245])
    color_name, color = _dominant_color(crop[op & (lens == 0)])
    rim = "full" if sunglass else _rim_type(alpha, holes)
    rim_px = _rim_thickness_px(alpha * (lens == 0))

    s = TEX_W / w
    th = max(8, round(crop.shape[0] * s))
    tex = np.dstack([crop, (np.clip(alpha, 0, 1) * 255).astype(np.uint8)])
    tex = cv2.resize(tex, (TEX_W, th), interpolation=cv2.INTER_AREA)
    lens_r = cv2.resize(lens, (TEX_W, th), interpolation=cv2.INTER_AREA)

    # Tinted frames can have a single small opening above the bridge. It is
    # not a lens and must not determine the scale or vertical pupil anchor.
    if len(holes) == 2 and not sunglass:
        hb = [cv2.boundingRect(hh) for hh in holes]
        lens_w_px = float(np.mean([b[2] for b in hb]))
        lens_h_px = float(np.mean([b[3] for b in hb]))
        bridge_px = float(max(0, hb[-1][0] - (hb[0][0] + hb[0][2]))) if len(hb) == 2 else 0.18 * lens_w_px
        lens_cy = float(np.mean([b[1] + b[3] / 2 for b in hb])) / crop.shape[0]
        shape, aspect, fill = _classify_shape(holes[0])
    else:
        lens_w_px, lens_h_px, bridge_px = 0.42 * w, 0.8 * crop.shape[0], 0.12 * w
        lens_cy = 0.5
        shape, aspect, fill = "wayfarer", 1.3, 0.85

    if not sunglass:
        # Keep the same pixel-to-mm scale and pupil row after trimming.
        end = clean_lower_edge(tex, lens_r)
        lens_cy *= th / end
        tex, lens_r = tex[:end], lens_r[:end]

    return {
        "pid": pid_dir.name, "source_image": str(path.relative_to(SRC)), "score": round(score, 3),
        "src_w_px": src_w_px, "src_h_px": crop.shape[0], "lens_w_px": lens_w_px, "lens_h_px": lens_h_px,
        "bridge_px": bridge_px, "lens_cy": lens_cy, "shape": shape, "aspect": aspect, "fill": fill,
        "color": [int(v) for v in color], "temple_color": [int(v) for v in temple],
        "lens_rgb": [int(v) for v in lens_rgb], "sunglass": bool(sunglass),
        "color_name": color_name, "rim": rim, "rim_px": rim_px,
        "tex": tex, "lens": lens_r,
    }


def _thumb(pid_dir: Path) -> Path | None:
    for name in ("ar_studio__thumb.jpg", "ar_studio__three_quarter.png"):
        if (pid_dir / name).exists():
            return pid_dir / name
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=CATALOG_DIR)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pids = sorted(p for p in args.src.iterdir() if p.is_dir())
    if args.limit:
        pids = pids[:args.limit]
    (args.out / "tex").mkdir(parents=True, exist_ok=True)
    (args.out / "thumb").mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor() as ex:
        results = [r for r in ex.map(process_pid, pids, chunksize=4) if r]

    # Width/lens-height ratio -> mm, then re-centre so the catalogue median matches a typical frame.
    ratios = np.array([r["src_w_px"] / max(r["lens_h_px"], 1) for r in results])
    raw_w = ratios * LENS_H_PRIOR_MM
    raw_w *= TARGET_MEDIAN_MM / float(np.median(raw_w))
    # The lens-height prior is itself uncertain, so shrink towards the median (James-Stein style).
    raw_w = TARGET_MEDIAN_MM + 0.55 * (raw_w - TARGET_MEDIAN_MM)

    rng = np.random.default_rng(11)
    catalog = []
    for r, w_est in zip(results, raw_w):
        pid = r["pid"]
        price = int(rng.choice([1000, 1500, 2000, 2500, 3000, 3500, 4500, 5500]))
        if pid in EXCLUDED_PHOTO_IDS:
            continue
        width_mm = float(np.clip(w_est, 118, 152))
        k = width_mm / r["src_w_px"]
        lens_w, lens_h, bridge = r["lens_w_px"] * k, r["lens_h_px"] * k, r["bridge_px"] * k
        is_kid = width_mm < 124
        tex_rel, lens_rel = f"tex/{pid}.png", f"tex/{pid}_lens.png"
        cv2.imwrite(str(args.out / tex_rel), cv2.cvtColor(r["tex"], cv2.COLOR_RGBA2BGRA))
        cv2.imwrite(str(args.out / lens_rel), r["lens"])
        thumb_rel = None
        tp = _thumb(args.src / pid)
        if tp is not None:
            im = cv2.imread(str(tp))
            if im is not None:
                s = 480 / max(im.shape[:2])
                im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
                thumb_rel = f"thumb/{pid}.jpg"
                cv2.imwrite(str(args.out / thumb_rel), im, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if thumb_rel is None:
            # Fall back to the cutout composited on white.
            t = r["tex"].astype(np.float32)
            a = t[..., 3:] / 255
            im = (t[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
            pad = np.full((im.shape[0] + 160, im.shape[1] + 60, 3), 255, np.uint8)
            pad[80:80 + im.shape[0], 30:30 + im.shape[1]] = im
            thumb_rel = f"thumb/{pid}.jpg"
            cv2.imwrite(str(args.out / thumb_rel), cv2.cvtColor(pad, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])

        # Material from rim thickness in mm: metal wire rims are ~1-2 mm, acetate ~3.5-6 mm.
        rim_mm = r["rim_px"] * k
        metallic = r["color_name"] in ("Gold", "Silver", "Gunmetal")
        material = "metal" if rim_mm < 2.2 or (rim_mm < 3.0 and metallic) else ("tr90" if rim_mm < 3.4 else "acetate")
        cname = r["color_name"]
        lens_rgb = np.array(r["lens_rgb"], np.float32) / 255
        tint = tuple(float(v) for v in np.clip(lens_rgb / max(lens_rgb.max(), 1e-3), 0.25, 1.0)) \
            if r["sunglass"] else (0.86, 0.92, 0.97)
        catalog.append({
            "id": pid, "name": f"Lenskart {r['shape'].replace('-', ' ').title()} {cname} {pid}",
            "brand": "John Jacobs" if price >= 4500 else ("Vincent Chase" if price >= 2500 else "Lenskart Air"),
            "shape": r["shape"], "rim": r["rim"], "material": material, "color_name": cname,
            "color": "#%02x%02x%02x" % tuple(r["temple_color"]),
            "lens_w": round(lens_w, 1), "lens_h": round(lens_h, 1), "bridge": round(max(bridge, 12.0), 1),
            "temple_len": 140.0 if not is_kid else 125.0, "price": price,
            "lens_tint": list(tint), "lens_alpha": 0.62 if r["sunglass"] else 0.10,
            "gender": "kids" if is_kid else "unisex",
            "texture": tex_rel, "lens_mask": lens_rel, "thumb": thumb_rel, "source": "photo",
            "tex_lens_box": [0, 0, TEX_W, int(r["tex"].shape[0])],
            "tags": [r["shape"], "sunglasses" if r["sunglass"] else "eyeglasses", size_band(width_mm)],
            "kind": "sunglasses" if r["sunglass"] else "eyeglasses",
            "frame_width_mm": round(width_mm, 1), "lens_cy": round(r["lens_cy"], 3),
        })
    (args.out / "catalog.json").write_text(json.dumps(catalog, indent=1))
    bands = {}
    for c in catalog:
        bands[size_band(c["frame_width_mm"])] = bands.get(size_band(c["frame_width_mm"]), 0) + 1
    print(f"ingested {len(catalog)}/{len(pids)} PIDs -> {args.out / 'catalog.json'}; bands={bands}")


if __name__ == "__main__":
    main()
