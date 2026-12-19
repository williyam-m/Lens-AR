"""Benchmark the scoring bar: time and cost per image over face x frame pairs.

Mirrors the hackathon test: every selfie with 10 recommended frames, each try-on timed end to end
(analysis amortised per selfie + render + JPEG encode). Writes a contact sheet for eyeballing.

    python -m scripts.benchmark [--faces data/pool] [--n 40] [--sheet out/bench.jpg]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.config import DATA_DIR, VCPU_INR_PER_HOUR  # noqa: E402
from app.core.face import FaceNotFound, analyze  # noqa: E402
from app.core.frames import load_catalog  # noqa: E402
from app.core.imageio import decode_image, encode_jpeg  # noqa: E402
from app.core.recommend import recommend  # noqa: E402
from app.core.render import render  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", type=Path, nargs="+", default=[DATA_DIR / "pool", DATA_DIR / "sample_faces"])
    ap.add_argument("--n", type=int, default=40, help="number of face/frame pairs")
    ap.add_argument("--sheet", type=Path, default=Path("out/bench.jpg"))
    args = ap.parse_args()

    cat = load_catalog()
    files = sorted(p for d in args.faces for p in d.glob("*.jp*g"))
    rows, times, costs, fails = [], [], [], 0
    pairs = 0
    for fp in files:
        if pairs >= args.n:
            break
        t0, c0 = time.perf_counter(), time.process_time()
        try:
            fa = analyze(decode_image(fp.read_bytes()))
        except FaceNotFound:
            fails += 1
            print(f"{fp.name}: no face")
            continue
        an_t, an_c = time.perf_counter() - t0, time.process_time() - c0
        picks = recommend(fa, cat, 10)
        thumbs = []
        for p in picks[: max(1, min(10, args.n - pairs))]:
            t1, c1 = time.perf_counter(), time.process_time()
            r = render(fa, p["frame"])
            encode_jpeg(r.image)
            # Per-image cost includes the full analysis (worst case: no amortisation across 10 frames).
            dt = time.perf_counter() - t1 + an_t
            dc = time.process_time() - c1 + an_c
            times.append(dt)
            costs.append(dc * VCPU_INR_PER_HOUR / 3600 * 100)
            pairs += 1
            if len(thumbs) < 5:
                L = fa.px(np.arange(468))
                (x0, y0), (x1, y1) = L.min(0), L.max(0)
                w = x1 - x0
                crop = r.image[int(max(0, y0 - .1 * w)):int(y1), int(max(0, x0 - .3 * w)):int(x1 + .3 * w)]
                thumbs.append(cv2.resize(crop, (240, 240)))
        print(f"{fp.name}: yaw={fa.yaw:+.0f} width={fa.face_width_mm:.0f}mm shape={fa.face_shape} "
              f"light={fa.light.kind} analyse={an_t * 1e3:.0f}ms")
        while len(thumbs) < 5:
            thumbs.append(np.zeros((240, 240, 3), np.uint8))
        rows.append(np.hstack(thumbs))

    t = np.array(times)
    c = np.array(costs)
    print(f"\npairs={len(t)}  no-face={fails}")
    print(f"time/image  p50={np.median(t):.3f}s  p95={np.percentile(t, 95):.3f}s  max={t.max():.3f}s  "
          f"under 15s: {(t < 15).sum()}/{len(t)}")
    print(f"cost/image  mean={c.mean():.4f}p  max={c.max():.4f}p  (ceiling 15p)")
    args.sheet.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.sheet), cv2.cvtColor(np.vstack(rows[:8]), cv2.COLOR_RGB2BGR))
    print(f"contact sheet -> {args.sheet}")


if __name__ == "__main__":
    main()
