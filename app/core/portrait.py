"""Local studio portrait rendering. Coordinates are in camera space."""
from __future__ import annotations

import cv2
import numpy as np

from app.core.face import FaceAnalysis, MODELS
from app.core.geometry import canonical_model


def studio_background(rgb: np.ndarray) -> np.ndarray:
    """Keep the main connected subject and remove wall shadows from model edits."""
    mask = (MODELS.segment(rgb) != 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count > 1:
        mask = (labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.float32)
    else:
        return rgb
    alpha = cv2.GaussianBlur(mask, (0, 0), max(1, rgb.shape[1] / 500))[..., None]
    return np.clip(rgb * alpha + 249 * (1 - alpha), 0, 255).astype(np.uint8)


def studio_crop(face: FaceAnalysis, size: int = 896) -> np.ndarray:
    """Square, softly matted portrait with space for both turns."""
    rgb = face.image
    studio = studio_background(rgb)
    centre = face.px([234, 454]).mean(axis=0)
    width = np.linalg.norm(face.px(454) - face.px(234))
    # Keep the crop within the source when the photograph is already tight.
    scale = max(size * .54 / width, size / min(rgb.shape[:2]))
    mat = np.array([[scale, 0, size / 2 - scale * centre[0]],
                    [0, scale, size * .49 - scale * centre[1]]])
    mat[0, 2] = np.clip(mat[0, 2], size - scale * rgb.shape[1], 0)
    mat[1, 2] = np.clip(mat[1, 2], size - scale * rgb.shape[0], 0)
    return cv2.warpAffine(studio, mat, (size, size), borderValue=(249, 249, 249))


def rotate_face(face: FaceAnalysis, yaw: int) -> np.ndarray:
    """Turn the observed 3D face using only the source texture.

    The transform is a yaw around a vertical axis. Projected y stays constant,
    so only a horizontal inverse texture coordinate is needed per pixel.
    """
    h, w = face.image.shape[:2]
    xyz = face.landmarks[:468].copy()
    pivot = xyz[[234, 454]].mean(axis=0)
    width = np.linalg.norm(xyz[454] - xyz[234])
    pivot[2] -= width * .075
    angle = np.radians(yaw - face.yaw)
    x, _, z = (xyz - pivot).T
    c, s = np.cos(angle), np.sin(angle)
    projected = np.column_stack((pivot[0] + c * x + s * z, -xyz[:, 1]))
    projected[:, 0] -= width * .075 * s
    depth = c * z - s * x
    _, triangles = canonical_model()
    inv = np.zeros((h, w), np.float32)
    coverage = np.zeros((h, w), np.uint8)
    # Draw far triangles first. The nose and near cheek overwrite hidden skin.
    for ids in triangles[np.argsort(depth[triangles].mean(axis=1))]:
        tri = projected[ids].astype(np.float32)
        src = xyz[ids, 0].astype(np.float32)
        x0, y0, tw, th = cv2.boundingRect(tri)
        if x0 < 0 or y0 < 0 or x0 + tw > w or y0 + th > h:
            continue
        local = tri - (x0, y0)
        mat = np.column_stack((local, np.ones(3)))
        if abs(np.linalg.det(mat)) < 1:
            continue
        a, b, k = np.linalg.solve(mat, src)
        yy, xx = np.mgrid[:th, :tw]
        pixels = cv2.fillConvexPoly(np.zeros((th, tw), np.uint8), np.rint(local).astype(np.int32), 1)
        valid = pixels.astype(bool)
        inv[y0:y0+th, x0:x0+tw][valid] = np.clip((a * xx + b * yy + k)[valid], src.min(), src.max())
        coverage[y0:y0+th, x0:x0+tw][valid] = 255

    yy, xx = np.indices((h, w), np.float32)
    # Continue the motion of the brow into the forehead. A hard stop at
    # landmark 10 creates a horizontal step across the hairline.
    distance = cv2.distanceTransform(coverage, cv2.DIST_L2, 3)
    confidence = np.clip(distance / (.12 * width), 0, 1)

    def diffuse(field):
        low = cv2.resize(field, (96, 96), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(low, (0, 0), 7), (w, h), interpolation=cv2.INTER_CUBIC)

    outer = diffuse((inv - xx) * confidence) / (diffuse(confidence) + .035)
    outer *= np.clip((.58 - np.abs(xx - pivot[0]) / width) / .32, 0, 1)
    weight = np.clip(distance / (.11 * width), 0, 1)
    mapping = xx + weight * (inv - xx) + (1 - weight) * outer
    # The near temple is disoccluded. Stretch the strip between the brow
    # and ear smoothly to cover newly visible skin, without repeating the old brow.
    sign = np.sign(yaw)
    near = (pivot[0] - xx) * sign / width
    temple = 70 if yaw > 0 else 300
    edge = (pivot[0] - projected[temple, 0]) * sign / width
    source_edge = (pivot[0] - xyz[temple, 0]) * sign / width
    fraction = np.clip((near - edge) / (.48 - edge), 0, 1)
    # If the selfie already turns away from this side, the strip can be
    # almost entirely background. Sample the visible temple for colour
    # and texture instead. Blend pixels, never opposing coordinates.
    donor = sign
    if source_edge > .39:
        donor = -sign
        other = 300 if yaw > 0 else 70
        source_edge = (pivot[0] - xyz[other, 0]) * donor / width
    seed = pivot[0] - donor * width * (source_edge + fraction * (.48 - source_edge) + np.maximum(near - .48, 0))
    brow = projected[[70, 300], 1].mean()
    blend = np.clip((near - edge) / .09, 0, 1) * np.clip((.86 - near) / .17, 0, 1)
    blend *= np.clip((yy - brow + .53 * width) / (.36 * width), 0, 1)
    blend *= np.clip((projected[152, 1] - yy) / (.38 * width), 0, 1)
    guide = cv2.remap(face.image, mapping.astype(np.float32), yy, cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REPLICATE)

    texture = cv2.remap(face.image, seed.astype(np.float32), yy, cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE)
    guide = np.rint(guide + blend[..., None] * (texture.astype(np.float32) - guide)).astype(np.uint8)
    return guide
