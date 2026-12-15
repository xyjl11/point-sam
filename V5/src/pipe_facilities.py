"""Seed-free longitudinal pipe proposals in the fitted tunnel frame.

Only s, u and h enter the detector. All output positions refer to the input
rows. A persistent transverse component proposes an arc, then a local
detrended cross-section and station support test reject walls and brackets.
"""
from __future__ import annotations

import math
import numpy as np

# Width-normalized reference frame. A 5-unit bore has a 0.004-unit raster.
_CELL = .004
_U0, _U1, _H = 1.22, 2.76, 2.04
_STRIDE = int((_U1 - _U0) / _CELL) + 16
_SIZE = _STRIDE * (int(2 * _H / _CELL) + 16)
_BITS = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)
_NEAR = tuple(dy * _STRIDE + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1))


def _check(cancelled):
    if cancelled and cancelled():
        raise InterruptedError("已取消管线预标。")


def _raster(u, h, bands):
    # One bit per longitudinal band. The small transverse support allows
    # sparse scans, minor slope and measurement scatter. Padding guards rows.
    keys = ((np.floor((h + _H) / _CELL).astype(np.int32) + 6) * _STRIDE
            + np.floor((u - _U0) / _CELL).astype(np.int32) + 6)
    flags = np.zeros(_SIZE, np.uint8)
    np.bitwise_or.at(flags, keys, np.left_shift(np.uint8(1), bands))
    active = np.flatnonzero(flags)
    around = flags[active]
    for step in _NEAR:
        around |= flags[active + step]
    # Ignore surfaces seen only at a bracket, seam, or one end of a block.
    stable = active[(_BITS[around] >= 4) & ((around & 7) != 0) & ((around & 224) != 0)]
    return keys, stable


def _components(stable, cancelled):
    """Small connected islands of persistent cells, allowing one-pixel gaps."""
    grown = np.zeros(_SIZE, bool)
    for step in _NEAR:
        grown[stable + step] = True
    active = set(np.flatnonzero(grown).tolist())
    seeds = set(stable.tolist())
    while active:
        _check(cancelled)
        stack = [active.pop()]
        pixels = []
        while stack:
            key = stack.pop()
            if key in seeds:
                pixels.append(key)
            for step in _NEAR:
                other = key + step
                if other in active:
                    active.remove(other)
                    stack.append(other)
        if 4 <= len(pixels) <= 1500:
            cells = np.asarray(pixels)
            x, y = cells % _STRIDE, cells // _STRIDE
            if max(np.ptp(x), np.ptp(y)) * _CELL < .23:
                yield cells


def _fit(u, h, s, bands, extent, backed):
    # Point density within a single scan line does not establish continuity.
    count = np.bincount(bands, minlength=8)
    if (len(s) < 24 or np.ptp(s) < .72 * extent
            or np.count_nonzero(count >= max(2, .12 * count.max())) < 6):
        return None
    # Remove small tilt, using medians near opposite ends for robustness.
    low, high = bands <= 2, bands >= 5
    if min(low.sum(), high.sum()) < 3:
        return None
    x = np.column_stack((u, h))
    dt = np.median(s[high]) - np.median(s[low])
    tilt = (np.median(x[high], axis=0) - np.median(x[low], axis=0)) / dt
    if np.linalg.norm(tilt) > .19:
        return None
    origin = np.median(s)
    x -= (s - origin)[:, None] * tilt
    delta = np.linalg.norm(x - np.median(x, axis=0), axis=1)
    core = x[delta <= np.quantile(delta, .95) + .001]
    center = core.mean(axis=0)
    q = core - center
    a, b = np.sqrt(np.maximum(np.linalg.eigvalsh(q.T @ q / len(q)), 0.))
    # Reject flat surfaces, thin seams and large or diffuse equipment.
    if not .0032 <= b <= .076 or a < max(.00135, .18 * b):
        return None
    matrix = np.column_stack((2 * q, np.ones(len(q))))
    dx, dy, r2 = np.linalg.lstsq(matrix, np.sum(q*q, axis=1), rcond=None)[0]
    radius = math.sqrt(max(0., r2 + dx*dx + dy*dy))
    if not .005 <= radius <= .108 or radius > 3.3*b:
        return None
    center += [dx, dy]
    err = np.abs(np.linalg.norm(x - center, axis=1) - radius)
    loss = np.median(err) / radius
    if loss > .43 or (radius > .045 and loss > .12):
        return None
    # A broad horizontal shelf may persist across stations but does not
    # bend around its section like a round cable or conduit.
    if b > .015 and loss > .16 and q[:, 0].std() > 1.8*q[:, 1].std():
        return None
    # Wall fragments generally have no surface behind them at the same
    # height. With limited background evidence require a distinct round arc.
    if not backed and (loss > .14 or a < .26*b):
        return None
    tolerance = max(.006, min(.95*radius, 3.*np.quantile(err, .72)))
    shell = err <= tolerance
    if shell.sum() < 20 or np.unique(bands[shell]).size < 6:
        return None
    return center, origin, tilt, radius, tolerance


def _shell(u, h, s, bands, model):
    """Keep a tube surface seen at several stations, not a local clip or flange."""
    center, origin, tilt, radius, tolerance = model
    x = u - center[0] - (s-origin)*tilt[0]
    y = h - center[1] - (s-origin)*tilt[1]
    err = np.abs(np.hypot(x, y) - radius)
    within = err <= tolerance
    # Adjacent angular bins are pooled to handle partial, noisy returns.
    # Do not accept points solely because their distance to the axis matches.
    angle = np.floor(np.arctan2(y, x)*(12/np.pi)).astype(np.intp) % 24
    bits = np.zeros(24,np.uint8)
    np.bitwise_or.at(bits, angle[within], np.left_shift(np.uint8(1),bands[within]))
    support = _BITS[bits | np.roll(bits,1) | np.roll(bits,-1)][angle]
    extra = min(.003, .16*radius)
    keep = (within & (support >= 2)) | ((err <= tolerance+extra) & (support >= 5))
    # A cable tray or a support shelf can trace two disjoint pieces of a
    # circle. Verify horizontal spread again on the final, full-density rows.
    if keep.any() and x[keep].std() > 1.85*y[keep].std():
        if np.quantile(err[keep],.8) > .18*radius:
            keep[:] = False
    return keep


def _side(u, h, s, lo, length, cancelled, *, balanced=False):
    bands = np.clip(np.floor((s-lo) * 8 / length), 0, 7).astype(np.uint8)
    keys, stable = _raster(u, h, bands)
    if not len(stable):
        return []
    # A thin wall may be shadowed in some stations. Require repeated
    # returns behind a component, without requiring the wall to form an arc.
    rear = np.zeros(_SIZE // _STRIDE, np.int32)
    occupied = np.flatnonzero(np.bincount(keys, minlength=_SIZE) >= 3)
    np.maximum.at(rear, occupied // _STRIDE, occupied % _STRIDE)
    wall_resolved = np.count_nonzero(rear) * _CELL > .8
    proposals = []
    group = np.zeros(_SIZE, np.int32)
    for cells in _components(stable, cancelled):
        x, y = cells % _STRIDE, cells // _STRIDE
        if y.min() < 10 or y.max() > int(2 * _H/_CELL)+2 or x.min() < 10:
            continue  # Do not fit arcs cut off at the search-box boundary.
        local = rear[max(0, y.min()-10):y.max()+11]
        backed = np.count_nonzero(local > x.max()+8) >= max(3, .22*len(local))
        # A broken lining surface can mimic one arc near a shadow. If the
        # side is well observed, insist that the object stands off it.
        if wall_resolved and not backed:
            continue
        proposals.append(backed)
        for step in _NEAR:
            group[cells + step] = len(proposals)
    ids = group[keys]
    # Account for slope at the ends of the section. A second, bounded pass
    # can recover rows missed by the occupancy test, but those rows must
    # match the fitted shell and cannot influence its geometry.
    expanded = group.copy()
    for _ in range(2):
        frontier = np.flatnonzero(expanded)
        for step in _NEAR:
            gap = frontier[expanded[frontier + step] == 0]
            expanded[gap + step] = expanded[gap]
    owners = expanded[keys]
    rows = np.flatnonzero(owners)
    rows = rows[np.argsort(owners[rows], kind="stable")]
    edges = np.searchsorted(owners[rows], np.arange(1, len(proposals)+2))
    out = []
    for flag, start, end in zip(proposals, edges, edges[1:]):
        _check(cancelled)
        take = rows[start:end]
        fit = take[ids[take] > 0]
        if balanced and len(fit):
            # Sparse neighbouring tiles must still get a vote next to a very
            # dense central scan. Cap the per-station sample in model fitting.
            counts = np.bincount(bands[fit],minlength=8)
            cap = max(8,int(2*np.median(counts)))
            if counts.max() > cap:
                rng = np.random.default_rng(723)
                fit = np.concatenate([rng.choice(fit[bands[fit]==j], min(int(n),cap), replace=False)
                                      for j,n in enumerate(counts) if n])
        model = _fit(u[fit], h[fit], s[fit], bands[fit], length, flag)
        if model is not None:
            keep = _shell(u[take],h[take],s[take],bands[take],model)
            if keep.sum()>=12:
                out.append(take[keep])
    return out


def detect_pipes(part, width=None, cancelled=None):
    """Return a Boolean candidate on original rows and JSON-compatible diagnostics."""
    _check(cancelled)
    s, u, h = (np.asarray(part[k], dtype=float) for k in ("s", "u", "h"))
    if (s.ndim != 1 or u.shape != s.shape or h.shape != s.shape
            or ("id" in part and np.shape(part["id"]) != s.shape)):
        raise ValueError("管线预标需要等长的沿程、横距与断面高。")
    if any(not np.isfinite(x).all() for x in (u, h, s)):
        raise ValueError("管线预标坐标含无效值。")
    if width is None:
        width = 2 * float(np.quantile(np.abs(u), .99)) if len(u) else 0.
    mask = np.zeros(s.size, bool)
    if not math.isfinite(width) or width <= 0 or len(s) < 24:
        return mask, {"pipe_note": "断面宽度或管线点数不足。", "pipe_groups": 0}
    scale = 5. / width
    core = part.get("_core")
    middle = s if core is None else s[core]
    if not len(middle):
        return mask, {"pipe_note":"当前区段没有点。", "pipe_groups":0}
    first, span = float(middle.min()), float(np.ptp(middle)) * scale
    if span < .035:
        return mask, {"pipe_note": "沿程太短，建议适当增大区段宽度。", "pipe_groups": 0}
    # Keep curvature and cross-slope drift bounded on larger sections.
    windows = max(1, math.ceil(span / .46))
    length = span / windows
    groups = 0
    recovered = 0
    counts = {}
    for sign, name in ((-1, "right"), (1, "left")):
        _check(cancelled)
        side = np.flatnonzero((sign*u > _U0/scale) & (sign*u < _U1/scale) & (np.abs(h) < _H/scale))
        extent = side
        if core is not None:
            side = side[core[side]]
        offsets = (s[side] - first) * scale
        block = np.clip(np.floor(offsets / length), 0, windows-1).astype(np.int64)
        count = 0
        for i in np.unique(block):
            _check(cancelled)
            ix = np.flatnonzero(block == i)
            if len(ix) < 24:
                continue
            take = side[ix]
            runs = _side(sign*u[take]*scale, h[take]*scale, offsets[ix], i*length, length, cancelled)
            for rows in runs:
                mask[take[rows]] = True
                count += len(rows)
            groups += len(runs)
        # Independent longer window: validate the same cross-section on both
        # sides of a bracket or local scan gap. Never extrapolate a missing row.
        if core is not None and len(extent)>len(side) and len(side):
            coords = (s[extent]-first)*scale
            length_all = float(np.ptp(coords))
            if length_all >= max(.55,span+.12):
                runs = _side(sign*u[extent]*scale,h[extent]*scale,coords,
                             float(coords.min()),length_all,cancelled,balanced=True)
                for rows in runs:
                    ids = extent[rows]
                    central = ids[core[ids]]
                    if not len(central):
                        continue
                    groups += int(not mask[central].any())
                    added = int((~mask[central]).sum())
                    count += added
                    recovered += added
                    mask[ids]=True
        counts[name] = count
    _check(cancelled)
    note = (f"左壁 {counts['left']:,} 点，右壁 {counts['right']:,} 点。请检查接头、近邻与遮挡。"
            if groups else "未找到沿程连续的侧壁管线，请扩大区段或手工圈选。")
    return mask, {"pipe_note": note, "pipe_groups": groups, "pipe_windows": windows,
                  "pipe_points_by_side": counts, "pipe_method": "station-arc-v2",
                  "pipe_context_recovered":recovered}
