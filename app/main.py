"""Lens AI HTTP API (FastAPI) + static web app.

Flow: ``POST /api/session`` (selfie) -> analysis + 10 picks -> ``GET /api/tryon/{sid}/{frame}``
renders one try-on JPEG -> optional extra angles via ``POST /api/session/{sid}/photo``.
Every render reports wall time, CPU-seconds and the derived cost in paise in response headers.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

os.environ.setdefault("GLOG_minloglevel", "2")
import mimetypes  # noqa: E402

# Browsers refuse ES modules / WASM served with a generic type; some platforms lack these mappings.
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/wasm", ".wasm")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from fastapi import FastAPI, File, HTTPException, Query, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from app.config import (MAX_PHOTOS_PER_SESSION, MAX_SESSIONS, MAX_UPLOAD_BYTES, MODELS_DIR,  # noqa: E402
                        RENDER_WORKERS, SAMPLE_FACES_DIR, SESSION_TTL_S, VCPU_INR_PER_HOUR, WEB_DIR)
from app.community import community_router  # noqa: E402
from app.core import bedrock  # noqa: E402
from app.core.face import FaceAnalysis, FaceNotFound, analyze  # noqa: E402
from app.core.frames import SIZE_BANDS, load_catalog  # noqa: E402
from app.core.imageio import ImageDecodeError, decode_image, encode_jpeg  # noqa: E402
from app.core.recommend import recommend  # noqa: E402
from app.core.render import render  # noqa: E402

log = logging.getLogger("lensai")
app = FastAPI(title="Lens AI", version="1.0", description="Eyewear try-on with optional Bedrock portrait editing")
CATALOG = load_catalog()
app.include_router(community_router(CATALOG))
POOL = ThreadPoolExecutor(RENDER_WORKERS)


def paise(cpu_s: float) -> float:
    return cpu_s * VCPU_INR_PER_HOUR / 3600 * 100


@dataclass
class Session:
    photos: list[FaceAnalysis] = field(default_factory=list)
    picks: list[str] = field(default_factory=list)
    created: float = field(default_factory=time.time)
    cache: dict = field(default_factory=dict)   # (photo or studio view, frame) -> (jpeg, meta)
    portraits: dict[str, FaceAnalysis] = field(default_factory=dict)
    generating: bool = False


SESSIONS: "OrderedDict[str, Session]" = OrderedDict()


def _get(sid: str) -> Session:
    s = SESSIONS.get(sid)
    if s is None or time.time() - s.created > SESSION_TTL_S:
        SESSIONS.pop(sid, None)
        raise HTTPException(404, "Session expired - please upload your selfie again.")
    return s


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image too large (max 12 MB).")
    if not data:
        raise HTTPException(400, "Empty upload.")
    return data


async def _analyze_bytes(data: bytes) -> tuple[FaceAnalysis, float]:
    def job():
        c0 = time.thread_time()
        fa = analyze(decode_image(data))
        return fa, time.thread_time() - c0
    try:
        return await asyncio.get_running_loop().run_in_executor(POOL, job)
    except ImageDecodeError as e:
        raise HTTPException(415, str(e)) from e
    except FaceNotFound as e:
        raise HTTPException(422, str(e)) from e


def _photo_json(fa: FaceAnalysis, i: int, cpu_s: float) -> dict:
    yaw = fa.yaw
    angle = "front" if abs(yaw) < 12 else ("three-quarter" if abs(yaw) < 32 else "side")
    return {"index": i, "angle": angle, **fa.summary(), "analysis_ms": fa.timings_ms,
            "analysis_cost_paise": round(paise(cpu_s), 4)}


def _pick_json(p) -> dict:
    f = p["frame"]
    return {**_frame_json(f), "fit": p["fit"], "score": p["score"], "why": p["why"]}


@app.post("/api/session")
async def create_session(file: UploadFile = File(...), gender: str | None = Query(None)):
    fa, cpu = await _analyze_bytes(await _read_upload(file))
    picks = recommend(fa, CATALOG, 10, gender)
    sid = uuid.uuid4().hex
    SESSIONS[sid] = Session(photos=[fa], picks=[p["frame"].id for p in picks])
    while len(SESSIONS) > MAX_SESSIONS:
        SESSIONS.popitem(last=False)
    return {"session": sid, "ai_enabled": AI_ENABLED, "photo": _photo_json(fa, 0, cpu), "picks": [_pick_json(p) for p in picks],
            "size_bands": [{"name": n, "min": lo, "max": hi} for n, lo, hi in SIZE_BANDS]}


@app.post("/api/session/{sid}/photo")
async def add_photo(sid: str, file: UploadFile = File(...)):
    s = _get(sid)
    if len(s.photos) >= MAX_PHOTOS_PER_SESSION:
        raise HTTPException(409, f"At most {MAX_PHOTOS_PER_SESSION} photos per session.")
    fa, cpu = await _analyze_bytes(await _read_upload(file))
    s.photos.append(fa)
    return _photo_json(fa, len(s.photos) - 1, cpu)


AI_ENABLED = os.getenv("LENSAI_BEDROCK") == "1"
AI_LIMIT = int(os.getenv("LENSAI_PORTRAITS_PER_HOUR", "20"))
AI_RUNS: list[float] = []
AI_POOL = ThreadPoolExecutor(2)


@app.post("/api/session/{sid}/portraits")
async def make_portraits(sid: str, guided: bool = False):
    session = _get(sid)
    if not AI_ENABLED:
        raise HTTPException(503, "AWS portraits are not configured on this server.")
    if not session.portraits or (guided and len(session.portraits) == 1):
        if session.generating:
            raise HTTPException(409, "Your studio views are already being prepared.")
        now = time.monotonic()
        AI_RUNS[:] = [t for t in AI_RUNS if t > now - 3600]
        if len(AI_RUNS) >= AI_LIMIT:
            raise HTTPException(429, "Hourly AI portrait limit reached. Use the manual angle option.")
        AI_RUNS.append(now)
        session.generating = True
        try:
            session.portraits = await asyncio.get_running_loop().run_in_executor(
                AI_POOL, bedrock.generate, session.photos[0], guided, session.portraits.get("front"))
        except bedrock.PortraitError as exc:
            raise HTTPException(422, str(exc)) from None
        finally:
            session.generating = False
    return [{"view": view, "angle": f"AI · {view.title()}", "yaw": round(face.yaw, 1),
             "url": f"/api/session/{sid}/portraits/{view}"} for view, face in session.portraits.items()]


@app.get("/api/session/{sid}/portraits/{view}")
def bare_portrait(sid: str, view: str):
    face = _get(sid).portraits.get(view)
    if face is None:
        raise HTTPException(404, "Unknown studio view")
    return Response(encode_jpeg(face.image), media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


@app.get("/api/tryon/{sid}/{frame_id}")
async def tryon(sid: str, frame_id: str, photo: int = 0, view: str | None = None):
    s = _get(sid)
    f = CATALOG.get(frame_id)
    if f is None:
        raise HTTPException(404, "Unknown frame")
    if not 0 <= photo < len(s.photos):
        raise HTTPException(404, "Unknown photo")
    face = s.portraits.get(view) if view is not None else s.photos[photo]
    if face is None:
        raise HTTPException(404, "Generate this studio view first")
    key = (view if view is not None else photo, frame_id)
    if key not in s.cache:
        def job():
            r = render(face, f)
            c0 = time.thread_time()
            jpg = encode_jpeg(r.image)
            return jpg, r, r.cpu_s + time.thread_time() - c0
        jpg, r, cpu = await asyncio.get_running_loop().run_in_executor(POOL, job)
        s.cache[key] = (jpg, {"X-Render-Ms": f"{r.ms:.0f}", "X-Cpu-S": f"{cpu:.3f}",
                              "X-Cost-Paise": f"{paise(cpu):.4f}", "X-Fit": r.fit["verdict"]})
    jpg, hdr = s.cache[key]
    return Response(jpg, media_type="image/jpeg",
                    headers={**hdr, "Cache-Control": "private, max-age=600",
                             "Access-Control-Expose-Headers": "X-Render-Ms, X-Cpu-S, X-Cost-Paise, X-Fit"})


def _frame_json(f) -> dict:
    d = {**f.public(), "thumb_url": f"/api/frames/{f.id}/thumb?v=2", "has_texture": bool(f.texture)}
    if f.texture:
        d["texture_url"] = f"/api/frames/{f.id}/texture?v=2"
        d["lens_url"] = f"/api/frames/{f.id}/lens?v=2"
    return d


_FACETS = ("kind", "shape", "rim", "material", "color_name", "band")


def _matches(f, **filters) -> bool:
    for key, want in filters.items():
        if want and str(getattr(f, key)).lower() != want.lower():
            return False
    return True


# Lens options shared with the live studio (web/js/ar/studio.js LENSES): tint multiplier + opacity.
CUSTOM_LENSES = {
    "clear": ((0.86, 0.92, 0.97), 0.10), "bluecut": ((0.72, 0.84, 1.0), 0.16),
    "grey": ((0.16, 0.17, 0.18), 0.74), "brown": ((0.36, 0.21, 0.10), 0.68),
    "green": ((0.18, 0.27, 0.18), 0.72), "gradient": ((0.22, 0.20, 0.22), 0.70),
    "mirror": ((0.25, 0.50, 1.0), 0.80),
}
_SPECIAL_COLORS = {"tortoise": "#6b3f1d", "clear": "#d6dce2"}


@app.get("/api/custom-tryon/{sid}")
async def tryon_custom(sid: str, shape: str = "wayfarer", rim: str = "full", material: str = "acetate",
                       color: str = "#17171a", lens: str = "clear", lens_w: float = Query(52, ge=38, le=62),
                       photo: int = 0):
    """Photo-real render of a frame designed live in the studio (shape x structure x material x colour)."""
    from app.core.frames import SHAPES, FrameSpec
    from app.core.frames import _SHAPE_DIMS  # mean (lens_w, lens_h) per shape
    if shape not in SHAPES or rim not in ("full", "half", "rimless") or material not in ("acetate", "tr90", "metal", "titanium"):
        raise HTTPException(422, "Unknown design option")
    hexcol = _SPECIAL_COLORS.get(color, color)
    if not (len(hexcol) == 7 and hexcol.startswith("#")):
        raise HTTPException(422, "Colour must be #rrggbb, 'tortoise' or 'clear'")
    tint, alpha = CUSTOM_LENSES.get(lens, CUSTOM_LENSES["clear"])
    w0, h0 = _SHAPE_DIMS[shape]
    fid = f"custom-{shape}-{rim}-{material}-{color.lstrip('#')}-{lens}-{lens_w:.0f}"
    spec = CATALOG.get(fid) or FrameSpec(
        id=fid, name=f"Custom {shape.title()}", brand="Lenskart Studio", shape=shape, rim=rim, material=material,
        color_name=color, color=hexcol, lens_w=float(lens_w), lens_h=round(lens_w * h0 / w0, 1), bridge=18.0,
        temple_len=140.0, price=0, lens_tint=tint, lens_alpha=alpha)
    CATALOG.by_id.setdefault(fid, spec)   # cache the parametric asset across requests
    return await tryon(sid, fid, photo)


@app.get("/api/frames")
def frames(shape: str | None = None, band: str | None = None, rim: str | None = None,
           material: str | None = None, color: str | None = None, kind: str | None = None,
           source: str | None = None, fit_mm: float | None = Query(None, ge=90, le=180),
           limit: int = Query(60, le=600), offset: int = 0):
    """Catalogue browse with structure / shape / material / colour filters (used by the live studio).

    ``fit_mm`` (the shopper's ideal frame width, measured live) orders the results best-fit first.
    """
    items = [f for f in CATALOG.frames
             if _matches(f, shape=shape, band=band, rim=rim, material=material, color_name=color,
                         kind=kind, source=source)]
    if fit_mm:
        items.sort(key=lambda f: abs(f.width - fit_mm))
    return {"total": len(items), "items": [_frame_json(f) for f in items[offset:offset + limit]]}


@app.get("/api/frames/facets")
def facets(source: str | None = "photo"):
    out: dict[str, dict[str, int]] = {k: {} for k in _FACETS}
    for f in CATALOG.frames:
        if source and f.source != source:
            continue
        for k in _FACETS:
            v = str(getattr(f, k))
            out[k][v] = out[k].get(v, 0) + 1
    return {k: sorted(v.items(), key=lambda kv: -kv[1]) for k, v in out.items()}


@app.get("/api/frames/{frame_id}/texture")
def frame_texture(frame_id: str):
    f = CATALOG.get(frame_id)
    if f is None or not f.texture:
        raise HTTPException(404, "No texture for this frame")
    return FileResponse(f.texture, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/frames/{frame_id}/lens")
def frame_lens(frame_id: str):
    f = CATALOG.get(frame_id)
    if f is None or not f.lens_mask:
        raise HTTPException(404, "No lens mask for this frame")
    return FileResponse(f.lens_mask, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/canonical")
def canonical():
    """Canonical face mesh for the browser's pose fit and face occluder (same model the server uses)."""
    from app.core.geometry import RIGID_IDS, canonical_model
    verts, tris = canonical_model()
    return {"vertices": [[round(float(c), 4) for c in v] for v in verts], "triangles": tris.tolist(),
            "rigid": RIGID_IDS.tolist()}


@app.get("/api/session/{sid}/frame/{frame_id}")
def frame_fit(sid: str, frame_id: str):
    from app.core.render import fit_report
    s = _get(sid)
    f = CATALOG.get(frame_id)
    if f is None:
        raise HTTPException(404, "Unknown frame")
    return {**f.public(), "fit": fit_report(s.photos[0], f), "thumb_url": f"/api/frames/{f.id}/thumb?v=2"}


@app.get("/api/frames/{frame_id}/thumb")
def frame_thumb(frame_id: str):
    f = CATALOG.get(frame_id)
    if f is None:
        raise HTTPException(404, "Unknown frame")
    if f.thumb:
        return FileResponse(f.thumb, headers={"Cache-Control": "public, max-age=86400"})
    import cv2
    import numpy as np
    from app.core.render import frame_asset
    a = frame_asset(f).rgba.astype(np.float32)
    al = a[..., 3:] / 255
    im = (a[..., :3] * al + 255 * (1 - al)).astype(np.uint8)
    im = cv2.copyMakeBorder(im, 60, 60, 30, 30, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return Response(encode_jpeg(im, 85), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


# Editorial gallery groups for the bundled model photos only.
SAMPLE_GROUPS = {
    "face_1.jpg": "women", "face_2.jpg": "women", "face_3.jpg": "women",
    "face_4.jpg": "women", "face_5.jpg": "men", "face_6.jpg": "women",
    "face_7.jpg": "women", "face_8.jpg": "kids",
}


@app.get("/api/samples")
def samples():
    files = sorted(p.name for p in SAMPLE_FACES_DIR.glob("*.jpg"))
    return [{"name": n, "url": f"/samples/{n}", "group": SAMPLE_GROUPS.get(n)} for n in files]


@app.get("/api/health")
def health():
    return {"ok": True, "frames": len(CATALOG.frames), "sessions": len(SESSIONS), "workers": RENDER_WORKERS}


@app.exception_handler(Exception)
async def unhandled(_, exc: Exception):
    log.exception("unhandled error", exc_info=exc)
    return JSONResponse({"detail": "Something went wrong while rendering. Please try another photo."}, 500)


app.mount("/models", StaticFiles(directory=MODELS_DIR), name="models")
if SAMPLE_FACES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=SAMPLE_FACES_DIR), name="samples")
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
