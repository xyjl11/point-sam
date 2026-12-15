"""Wall-mounted equipment candidates in a locally fitted circular tunnel.

Use the projected geometry on both sides of the bore, not scanner-specific
point numbers or intensities. Numpy masks retain the input row order. No
points are added at occlusions or imputed from other tunnel segments.
"""
from __future__ import annotations

import numpy as np


_CELL = .020                 # units in a normalized five-unit wide tunnel
_MIN_H, _MAX_H = -1.85, 1.94
_HEIGHT = int(np.ceil((_MAX_H - _MIN_H) / _CELL))


def _check(cancelled):
    if cancelled and cancelled():
        raise InterruptedError("已取消壁面设施分析。")


def _regions(grid, ndi):
    labs, _ = ndi.label(grid, structure=np.ones((3, 3), bool))
    return ndi.find_objects(labs)


def _boxes(occ, row, col, s, h, depth, ndi):
    """Compact filled rectangular projection, a front face and a return face.

    A large flat separator wall, a group of longitudinal pipes or a single
    rectangular sign do not establish the depth of a cabinet by themselves.
    """
    mask = np.zeros(len(s), bool)
    boxes = 0
    close = ndi.binary_closing(occ, structure=np.ones((2, 2), bool))
    faces = ndi.binary_opening(close, structure=np.ones((6, 5), bool))
    for yr, xr in _regions(faces, ndi):
        nr, nc = yr.stop - yr.start, xr.stop - xr.start
        if not (9 <= nr <= 95 and 7 <= nc <= 65 and .32 <= nc / nr <= 3.2):
            continue
        if (xr.start < 2 or xr.stop > occ.shape[1] - 2 or yr.start < 2
                or yr.stop > occ.shape[0] - 2 or occ[yr, xr].mean() < .58):
            continue
        # Both edges must actually end in this neighborhood.
        strip = occ[yr]
        if (strip[:, max(0, xr.start-5):xr.start-1].mean() > .39
                or strip[:, xr.stop+1:xr.stop+5].mean() > .39):
            continue
        local = ((col >= xr.start-1) & (col <= xr.stop) &
                 (row >= yr.start-1) & (row <= yr.stop))
        xx, yy, dd = s[local], h[local], depth[local]
        if len(xx) < 55:
            continue
        left, right = np.quantile(xx, [.01, .99])
        low, high = np.quantile(yy, [.01, .99])
        width, height = right-left, high-low
        if not (.138 < width < 1.31 and .168 < height < 1.90):
            continue
        x = (xx-left) / width
        y = (yy-low) / height
        middle = (x > .19) & (x < .81) & (y > .12) & (y < .88)
        if middle.sum() < 18 or np.ptp(y[middle]) < .40:
            continue
        front = float(np.median(dd[middle]))
        if not (.09 < front < .80):
            continue
        # Approximate the planar front in radial coordinates with a gentle
        # height trend. Require cells in several columns, not just a thin rim.
        slope, intercept = np.polyfit(y[middle], dd[middle], 1)
        err = dd - (intercept + slope * y)
        if (abs(slope) > .31 or np.quantile(abs(err[middle]), .78) > .034
                or len(np.unique(np.floor(x[middle]*10))) < 5):
            continue
        # Side evidence at three separate heights rules out posters on the
        # lining. Ignore single isolated returns set back behind the front.
        inset = (err < -.042) & (err > -.51)
        side = ((x <= .18) | (x >= .82)) & (y >= 0) & (y <= 1) & inset
        if side.sum() < 10 or len(np.unique(np.floor(y[side]*6))) < 3:
            continue
        use = (err < .038) & (err > -.52) & ((abs(err) < .040) |
              (x <= .19) | (x >= .81) | (y <= .17) | (y >= .83))
        mask[local] |= use
        boxes += 1
    return mask, boxes


def _count_bits(a):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(a)
    raw = np.ascontiguousarray(a).view(np.uint8)
    return np.unpackbits(raw, axis=1).reshape(*a.shape, 64).sum(axis=2)


def _transverse_runs(shape, row, col, depth):
    # A 64-bit word stores the occupied stand-off distances in each cell.
    # Unlike a point count, this is insensitive to repeated laser passes.
    hits = np.zeros(shape, np.uint64)
    distance = np.floor(depth / _CELL).astype(np.uint64)
    np.bitwise_or.at(hits, (row, col), np.left_shift(np.uint64(1), distance))
    wide = hits.copy()
    wide[:, :-1] |= hits[:, 1:]
    wide[:, 1:] |= hits[:, :-1]
    near = wide.copy()
    near[:-1] |= wide[1:]
    near[1:] |= wide[:-1]
    # Require both lateral extent and continuous support. Two parallel
    # cables separated by free space cannot count as one transverse arm.
    filled = near | ((near << 1) & (near >> 1))
    chain = filled & (filled >> 1)
    chain &= chain >> 2
    chain &= chain >> 2
    return np.where(chain != 0, _count_bits(near), 0)


def _arms(shape, row, col, s, depth, cabinet, ndi):
    valid = ~cabinet
    score = _transverse_runs(shape, row[valid], col[valid], depth[valid])
    # A narrow peak must exceed the count sustained at the same height
    # in adjacent stations. Otherwise repeated tray slats look like arms.
    background = ndi.median_filter(score.astype(np.uint8), size=(1, 15), mode="constant")
    source = (score >= 9) & (score >= background+3)
    # Eliminate transverse shapes continuing over a long stretch (cable
    # trays), vertical cabinet edges and panel walls.
    seed = np.zeros(shape, bool)
    for yr, xr in _regions(source, ndi):
        width = xr.stop - xr.start
        height = yr.stop - yr.start
        if width > 8 or height > 15 or width < 2:
            continue
        strip = score[yr, xr]
        if np.count_nonzero(strip >= 9) < 3:
            continue
        seed[yr, xr] |= source[yr, xr]
    # Ignore a solitary shallow depth fluctuation unless another arm of
    # the rack or a more extended lateral span supports it.
    weight = ndi.maximum_filter(score, size=(3, 3))
    stacked = ndi.uniform_filter1d(seed.astype(float), size=43, axis=0, mode="constant") * 43
    stacked = ndi.maximum_filter1d(stacked, size=5, axis=1)
    keep = seed & ((weight >= 11) | (stacked >= 6))
    eligible = ndi.maximum_filter(keep, size=(3, 1))
    # Projection above used a small neighborhood to tolerate missing
    # returns. Trim it back to the observed station of each arm so nearby
    # longitudinal runs do not inherit the class just by crossing its box.
    labels, n = ndi.label(eligible)
    inside = labels[row, col]
    ids = np.flatnonzero((inside > 0) & valid)
    ids = ids[np.argsort(inside[ids], kind="stable")]
    ends = np.searchsorted(inside[ids], np.arange(1, n+2))
    mask = np.zeros_like(cabinet)
    arms = 0
    for start, stop in zip(ends, ends[1:]):
        idx = ids[start:stop]
        if len(idx) < 14:
            continue
        x = s[idx]
        station = float(np.median(x))
        take = idx[abs(x - station) <= .027]
        if len(take) < max(12, len(idx)*.54):
            continue
        if np.ptp(depth[take]) < .133:
            continue
        mask[take] = True
        arms += 1
    return mask, arms


def _side(s, h, depth, length, ndi):
    shape = (_HEIGHT, int(np.ceil(length / _CELL)) + 1)
    row = np.floor((h - _MIN_H) / _CELL).astype(np.int32)
    col = np.floor(s / _CELL).astype(np.int32)
    occ = np.zeros(shape, bool)
    occ[row, col] = True
    # A continuous separator can have regular holes, recessed panels and
    # return edges. Require local wall clearance before forming a proposal.
    if occ.mean() > .30 and (occ.mean(axis=1) > .21).sum() > 110:
        return np.zeros_like(s, bool), np.zeros_like(s, bool), 0, 0
    cabinet, boxes = _boxes(occ, row, col, s, h, depth, ndi)
    bracket, arms = _arms(shape, row, col, s, depth, cabinet, ndi)
    return bracket, cabinet, arms, boxes


def detect_wall(part, width, profile, pipe_mask, lining_mask, cancelled=None):
    """Use a full-width, roughly 1.8-unit context and return two Boolean masks.

    The caller owns the station interval and clips the context afterwards.
    A missing bore fit or a partial profile is not evidence of an object.
    """
    _check(cancelled)
    s, u, h = (np.asarray(part[k]) for k in ("s", "u", "h"))
    if (s.ndim != 1 or u.shape != s.shape or h.shape != s.shape
            or any(np.shape(m) != s.shape or np.asarray(m).dtype != np.bool_
                   for m in (pipe_mask, lining_mask))):
        raise ValueError("壁面设施分析需要点序一致的坐标和布尔掩码。")
    if not all(np.isfinite(v).all() for v in (s, u, h)):
        raise ValueError("壁面设施坐标含无效值。")
    bracket = np.zeros(len(s), bool)
    cabinet = np.zeros_like(bracket)
    stats = dict(bracket_note="断面或沿程支撑不足，未预选支架。",
                 cabinet_note="断面或沿程支撑不足，未预选箱柜。",
                 bracket_arms=0, cabinet_groups=0)
    if (len(s) < 48 or not profile or "center_uh" not in profile or "radius" not in profile):
        return bracket, cabinet, stats
    cx, cy = profile["center_uh"]
    radius = profile["radius"]
    if width is None:
        width = radius * 1.8
    if not np.isfinite([cx, cy, radius, width]).all() or min(radius, width) <= 0:
        return bracket, cabinet, stats
    scale = 5. / width
    a = float(s.min())
    length = (float(s.max()) - a) * scale
    if length < .20 or length > 12. or not 2.0 < radius * scale < 3.5:
        return bracket, cabinet, stats
    try:
        from scipy import ndimage as ndi
    except ImportError as exc:
        raise ValueError("自动预标支架和箱柜需要 SciPy。请在 codex 环境安装 scipy。") from exc
    arms = boxes = 0
    for sign in (1, -1):
        _check(cancelled)
        rows = np.flatnonzero(((u-cx)*sign > 1.40/scale) & (h > cy+_MIN_H/scale)
                              & (h < cy+_MAX_H/scale) & ~pipe_mask & ~lining_mask)
        if len(rows) < 20:
            continue
        y = (h[rows] - cy) * scale
        d = radius * scale - np.hypot((u[rows]-cx)*scale, y)
        near = (d > .038) & (d < .88)
        if near.sum() < 20:
            continue
        rows = rows[near]
        arm, box, na, nb = _side((s[rows]-a)*scale, y[near], d[near], length, ndi)
        bracket[rows] = arm
        cabinet[rows] = box
        arms += na
        boxes += nb
    _check(cancelled)
    target = part.get("_target", part.get("_core", True))
    n_arm = int(np.count_nonzero(bracket & target))
    n_box = int(np.count_nonzero(cabinet & target))
    stats.update(bracket_arms=arms, cabinet_groups=boxes, wall_model="wall-depth-v1",
                 bracket_note=("检测到横向托臂，复核管线、抱箍和固定端。" if n_arm
                               else "缺少连续的横向托臂，未预选支架。"),
                 cabinet_note=("检测到带侧面的矩形凸出物，请核实实物和边缘。" if n_box
                               else "未确认独立的带侧面箱体，薄板和遮挡处请手工复核。"))
    return bracket, cabinet, stats
