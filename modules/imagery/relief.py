"""Where a building's roof appears in the VWorld orthomosaic, relative to its footprint.

VWorld z19 imagery is an orthomosaic, not a true orthophoto: a point h metres up appears moved
away from its source photo's nadir by roughly k*h. Within one photo the lean direction changes
slowly; it jumps where the mosaic switches photos, so no single shift fixes a whole area.

The building footprints (LT_C_SPBD) are not a clean ground truth either. Some trace the base of
the building, others were traced on the roof of an older photo. What the web needs is therefore
the image shift that brings the roof seen in today's photo onto the footprint the 3D building is
extruded from.

SAM nearly always segments a tall building's whole body (roof plus visible facade). That body is
the footprint swept along the lean: sweep(F, d) = F moved by every fraction of d. Fitting the
sweep to the body gives the lean axis d reliably, but sweep(F, d) = sweep(F + d, -d), so the fit
cannot tell whether the footprint is the base (roof at F + d) or already the roof (roof at F).
Within one photo every building leans away from the photo's nadir, so the leans of nearby
buildings fan out from one point. Fitting that point to the unsigned lean axes decides, for each
building, which end of its body is the roof.
"""
import math

import numpy as np
from shapely.geometry import MultiPolygon, Polygon

K_MAX = 0.6              # tan of the largest off-nadir angle searched (about 31 degrees)
SWEEP_IOU = 0.6          # body fit trusted on its own
WEAK_SWEEP_IOU = 0.45    # weaker fit trusted when it agrees with the fitted nadir
MIN_LEAN_PIXELS = 8      # shorter leans say little about direction
# Largest lean per metre of height measured on tall Bitgaram buildings (95th percentile about
# 0.5; the fit's own bound is K_MAX). Lower buildings cannot lean MIN_LEAN_PIXELS, so their body
# fits only measure tracing noise: they are not measured and do not vote.
K_SEEN = 0.5
VOTE_RADIUS = 200.0      # metres
NEIGHBOR_FALLBACK_HEIGHT = 15.0     # tall base-footprint votes used to infer missed leans
NEIGHBOR_FALLBACK_RADIUS = 300.0    # metres
NEIGHBOR_FALLBACK_SIGMA = 120.0     # distance decay for neighbor consensus
NEIGHBOR_FALLBACK_TOLERANCE = 0.15  # max |lean/h - cluster/h| within one flight strip
NEIGHBOR_FALLBACK_MIN_WEIGHT = 0.6  # minimum consensus share to reject mosaic seamlines
DEFAULT_HEIGHT = 15.0
FLOOR_HEIGHT = 3.3


def building_height(properties):
    """Height in metres and its source, using the same rule as the web service."""
    def positive(value):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) and number > 0 else None
    height = positive(properties.get('heit', properties.get('height')))
    if height:
        return min(1000.0, height), 'record'
    floors = positive(properties.get('gro_flo_co'))
    if floors:
        return min(1000.0, floors * FLOOR_HEIGHT), 'floors'
    height_m = positive(properties.get('heightM'))
    if height_m:
        source = properties.get('heightSource')
        return min(1000.0, height_m), source if source in ('record', 'floors', 'default') else 'record'
    return DEFAULT_HEIGHT, 'default'


def measurable(height, ground_resolution):
    """Whether a building of this height can lean far enough in the photo to be measured."""
    return K_SEEN * height / ground_resolution >= MIN_LEAN_PIXELS


def max_shift_pixels(height, ground_resolution):
    return int(math.ceil(K_MAX * height / ground_resolution)) + 2


def polygons_of(geometry):
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)
    return []


def shift_array(mask, dx, dy):
    """Move a boolean array by integer pixels, filling with False."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    if abs(dx) >= w or abs(dy) >= h:
        return out
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    out[yd, xd] = mask[ys, xs]
    return out


def body_candidates(footprint, segments):
    """SAM segments that could be the building's whole body: at least the footprint's size,
    covering much of it, and not a whole block."""
    area = int(footprint.sum())
    return [s for s in segments if area <= s.sum() <= 8 * area and (s & footprint).sum() >= 0.4 * area]


def fit_sweep(footprint, bodies, radius, step=2, angles=96):
    """Lean (dx, dy) in pixels whose sweep of the footprint best matches a body segment.

    Searched on a polar grid at `step`-times reduced resolution. Returns (iou, dx, dy, index of
    the body) or None.
    """
    if not bodies or not footprint.any():
        return None
    f = footprint[::step, ::step]
    reduced = [b[::step, ::step] for b in bodies]
    sizes = [int(b.sum()) for b in reduced]
    best = None
    for a in range(angles):
        theta = 2 * math.pi * a / angles
        ux, uy = math.cos(theta), math.sin(theta)
        swept = f.copy()
        for m in range(1, radius // step + 1):
            swept |= shift_array(f, int(round(ux * m)), int(round(uy * m)))
            if m % 2:
                continue
            total = int(swept.sum())
            for index, (body, size) in enumerate(zip(reduced, sizes)):
                inter = int((swept & body).sum())
                iou = inter / (total + size - inter)
                if best is None or iou > best[0]:
                    best = (iou, ux * m * step, uy * m * step, index)
    if best is None:
        return None
    iou, dx, dy, index = best
    return float(iou), int(round(dx)), int(round(dy)), index


def fit_nadir(votes, centre, span=2500.0, step=50.0):
    """Photo nadir that best explains nearby lean axes, or None.

    `votes` holds (position, axis, iou, height) with position and axis in ground metres (east,
    north); an axis is a lean whose sign is unknown. A photo leans every point away from its
    nadir n in proportion to height: lean = c * height * (p - n). Each candidate n picks the sign
    of every axis that agrees with it and the best scale c; the n with the smallest weighted
    residual wins. The fan of directions across buildings fixes on which side n lies, which a
    single building's lean cannot. Returns (n, c, relative residual).
    """
    near = [v for v in votes if math.dist(v[0], centre) <= 2 * VOTE_RADIUS]
    if len(near) < 4:
        return None
    p = np.array([v[0] for v in near], float)
    a = np.array([v[1] for v in near], float)
    w = np.array([v[2] for v in near], float) * np.exp(-(np.hypot(*(p - centre).T) / VOTE_RADIUS) ** 2)
    h = np.array([v[3] for v in near], float)
    offsets = np.arange(-span, span + step, step)
    gx, gy = np.meshgrid(centre[0] + offsets, centre[1] + offsets)
    n = np.stack([gx.ravel(), gy.ravel()], axis=1)                       # (G, 2)
    v = h[None, :, None] * (p[None, :, :] - n[:, None, :])               # (G, N, 2)
    dots = (a[None] * v).sum(axis=2)                                     # (G, N)
    norms = (v ** 2).sum(axis=2)
    c = (w * np.abs(dots)).sum(axis=1) / np.maximum((w * norms).sum(axis=1), 1e-9)
    signs = np.where(dots >= 0, 1.0, -1.0)
    residual = (w[None] * ((signs[..., None] * a[None] - c[:, None, None] * v) ** 2).sum(axis=2)).sum(axis=1)
    residual /= max(float((w * (a ** 2).sum(axis=1)).sum()), 1e-9)
    # A real photo cannot lean more than K_MAX at the buildings considered.
    lean = c[:, None] * np.hypot(*(p[None] - n[:, None]).transpose(2, 0, 1))
    residual[(lean > K_MAX).any(axis=1)] = np.inf
    best = int(np.argmin(residual))
    if not np.isfinite(residual[best]):
        return None
    return (float(n[best, 0]), float(n[best, 1])), float(c[best]), float(residual[best])


def agrees(axis, position, height, nadir, angle=25.0):
    """Whether an axis (either sign) matches the lean the nadir fit predicts for this building."""
    (nx, ny), c, _ = nadir
    px, py = c * height * (position[0] - nx), c * height * (position[1] - ny)
    predicted, length = math.hypot(px, py), math.hypot(*axis)
    if predicted <= 0 or length <= 0:
        return False
    cosine = abs(axis[0] * px + axis[1] * py) / (predicted * length)
    return cosine >= math.cos(math.radians(angle)) and 0.6 <= length / predicted <= 1.6


def lean_sign(axis, position, height, nadir):
    """+1 when the axis points away from the nadir (footprint is the base), else -1."""
    (nx, ny), _, _ = nadir
    return 1 if axis[0] * (position[0] - nx) + axis[1] * (position[1] - ny) >= 0 else -1


def predict_base_lean(votes, centre, height):
    """Estimate (east, north) lean in metres for an unmeasured base-footprint building.

    `votes` holds signed (position, axis, iou, vote_height) measurements from nearby
    guaranteed ground-base footprints (e.g. NGII). Using the dominant distance-weighted cluster
    in normalized lean/height space handles mosaic seamlines without flipping signs. Returns
    None when nearby buildings disagree or are too few.
    """
    near = []
    for position, axis, iou, vote_height in votes:
        if vote_height <= 0:
            continue
        dist = math.dist(position, centre)
        if 1e-6 < dist <= NEIGHBOR_FALLBACK_RADIUS:
            near.append((dist, axis[0] / vote_height, axis[1] / vote_height, iou))
    near.sort()
    near = near[:8]
    if len(near) < 3:
        return None
    items = [(kx, ky, iou * math.exp(-(dist / NEIGHBOR_FALLBACK_SIGMA) ** 2)) for dist, kx, ky, iou in near]
    total_w = sum(w for _, _, w in items)
    if total_w <= 0:
        return None
    best_inliers, best_w = None, 0.0
    for cx, cy, _ in items:
        inliers = [item for item in items if math.hypot(item[0] - cx, item[1] - cy) <= NEIGHBOR_FALLBACK_TOLERANCE]
        wsum = sum(item[2] for item in inliers)
        if wsum > best_w:
            best_w = wsum
            best_inliers = inliers
    if not best_inliers or len(best_inliers) < 3 or best_w / total_w < NEIGHBOR_FALLBACK_MIN_WEIGHT:
        return None
    kx = sum(w * x for x, _, w in best_inliers) / best_w
    ky = sum(w * y for _, y, w in best_inliers) / best_w
    if math.hypot(kx, ky) > K_MAX:
        return None
    return (kx * height, ky * height)
