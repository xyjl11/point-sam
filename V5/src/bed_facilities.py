"""Visible rail seats, sleepers and slab surfaces in a single-track bore.

All distances below are dimensionless track coordinates. The measured pair of
head centres supplies the physical scale, offset and cant. Cells get one vote
even when the central tile is much denser than its two context strips.
"""
from __future__ import annotations

import numpy as np


_DS = .020
_DX = .040
_DZ = .004
_LEFT = 1.20
_MIN_DEPTH = .192
_NX = 60
_NZ = 76
_X = (np.arange(_NX) + .5) * _DX - _LEFT


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("已取消轨枕与道床分析。")


def _cell_depths(ij, depth, n_s):
    """Deeper median in each occupied plan cell. Ignore dense fastener tops."""
    z = np.minimum(_NZ-1, ((depth - _MIN_DEPTH) / _DZ + 1.e-8).astype(np.int32))
    hist = np.bincount(ij * _NZ + z, minlength=n_s * _NX * _NZ)
    hist = hist.reshape(n_s, _NX, _NZ)
    n = hist.sum(axis=2)
    center = (hist.cumsum(axis=2) > (n // 2)[..., None]).argmax(axis=2)
    return np.where(n > 0, _MIN_DEPTH + _DZ * (center + .5), np.nan)


def _slab(depth):
    """Find the widespread lower surface, then fit residual grade and crossfall."""
    i, j = np.where((depth > .224) & (depth < .458))
    n = len(depth)
    if len(i) < max(56, n*2):
        return None
    z = depth[i, j]
    # Count cells, not raw returns. A sleeper table should not displace a
    # longer floor surface just because the scanner saw its edges up close.
    hist = np.bincount(np.rint(z/_DZ).astype(int), minlength=128)
    peak = np.convolve(hist, np.ones(7), mode="same")
    supported = np.flatnonzero(peak > .60 * peak.max())
    guess = supported[-1] * _DZ
    x = _X[j]
    s = (i - n*.5) * _DS
    basis = np.column_stack((np.ones(len(i)), s, x))
    coeff = np.array([guess, 0., 0.])
    for span in (.032, .021, .016):
        error = z - basis @ coeff
        chosen = np.abs(error) < span
        if chosen.sum() < max(45, n*1.5):
            return None
        coeff = np.linalg.lstsq(basis[chosen], z[chosen], rcond=None)[0]
        coeff[1:] = np.clip(coeff[1:], -.045, .045)
        coeff[0] += np.quantile((z - basis @ coeff)[chosen], .65)
    good = np.abs(z - basis @ coeff) <= .015
    if (np.unique(i[good]).size < max(4, n*.30) or
            np.unique(j[good & (x < -.14)]).size < 3 or
            np.unique(j[good & (x > .14)]).size < 3 or
            np.unique(j[good & (abs(x) < .84)]).size < 5):
        return None
    return coeff


def _runs(present):
    edges = np.diff(np.r_[False, present, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _strips(depth, plane):
    """Require transverse evidence on both sides, then test the centre separately."""
    n = len(depth)
    lift = plane - depth
    x = np.abs(_X)
    shoulder = (x >= .425) & (x <= 1.03) & (abs(x-.75) > .065)
    # Keep a top surface rather than the heads of bolts.
    raised = (lift > .014) & (lift < .148) & (depth >= .207) & shoulder
    # The inner fasteners can hide the top of a seat. They may contribute
    # votes only if adjacent exposed concrete is present on that side.
    near = (lift > .028) & (lift < .14) & (x > .535) & (x < .69)
    signal = []
    for side in (_X < 0, _X > 0):
        shoulder_hits = raised[:, side].sum(axis=1)
        signal.append(shoulder_hits + np.minimum(1, near[:, side].sum(axis=1)))
    left, right = signal
    peaks = ((left+right >= 3) & (left > 0) & (right > 0)) | (left+right >= 5)
    present = peaks.copy()
    present[1:-1] |= peaks[:-2] & peaks[2:]
    present[1:-2] |= peaks[:-3] & peaks[3:]
    present[2:-1] |= peaks[:-3] & peaks[3:]
    pads = np.zeros(n, bool)
    across = np.zeros(n, bool)
    runs = []
    for a,b in _runs(present):
        if not 4 <= b-a <= 20:
            continue
        # A box near one rail is not enough. Require raised shoulders on
        # both rails, including multiple distinct lateral support cells.
        if min(np.count_nonzero(side[a:b]) for side in signal) < max(3, (b-a)*.38):
            continue
        if min(raised[a:b, side].any(axis=0).sum() for side in (_X<0, _X>0)) < 2:
            continue
        if np.count_nonzero(raised[a:b]) < max(8, (b-a)*1.4):
            continue
        runs.append((a,b))
    accepted = []
    for a,b in runs:
        repeated = any(.425 < abs(c+d-a-b)*.5*_DS < .93 for c,d in runs)
        if not repeated and (b-a < 6 or raised[a:b].any(axis=0).sum() < 7):
            continue
        pads[a:b] = True
        middle = x < .40
        core = lift[a:b, middle]
        edges = np.concatenate((lift[max(0,a-8):a, middle], lift[b:b+8, middle]))
        # A continuous raised transverse strip gets a centre only when the
        # centre itself is higher than the adjacent floor and is observed.
        if (np.isfinite(core).sum() >= 9 and np.isfinite(edges).sum() >= 6 and
                np.isfinite(core).any(axis=0).sum() >= 4 and
                np.nanmedian(core) >= .005 and np.nanmedian(core)-np.nanmedian(edges) >= .004):
            across[a:b] = True
        accepted.append((a,b))
    return pads, across, accepted


def detect_bed(part, width, profile, rail_mask, lining_mask, cancelled=None):
    """Return original-row masks (sleepers, track bed) and JSON diagnostics.

    Use a full-width core plus context on both sides. The caller clips all
    results to the core. No template is filled into an occluded region.
    """
    _check(cancelled)
    s, u, h = (np.asarray(part[k]) for k in ("s", "u", "h"))
    rail_mask, lining_mask = np.asarray(rail_mask), np.asarray(lining_mask)
    if (s.ndim != 1 or not all(v.shape == s.shape for v in (u,h,rail_mask,lining_mask))
            or rail_mask.dtype != bool or lining_mask.dtype != bool):
        raise ValueError("轨枕与道床需要同一批原点和等长的钢轨、衬砌掩码。")
    sleeper = np.zeros(len(s), bool)
    bed = np.zeros_like(sleeper)
    stats = dict(sleeper_note="缺少可靠双轨参照，未预选轨枕。",
                 bed_note="缺少可靠双轨参照，未预选道床。")
    pair = profile.get("rail_heads_uh")
    if pair is None or len(s) < 100:
        return sleeper, bed, stats
    pair = np.asarray(pair, dtype=float)
    if pair.shape != (2,2) or not np.isfinite(pair).all():
        raise ValueError("轨头坐标无效。")
    if not all(np.isfinite(v).all() for v in (s,u,h)):
        raise ValueError("轨枕与道床分析发现非有限坐标。")
    (u1,h1), (u2,h2) = pair
    scale = float(u2-u1) / 1.5
    if (scale <= 0 or abs(h2-h1) > .18*scale or
            (width is not None and width > 0 and not .23 < (u2-u1)/width < .37)):
        return sleeper, bed, stats
    stats.update(sleeper_note="轨下没有可靠的道床基面，未预选轨枕。",
                 bed_note="双轨下方连续基面支撑不足，未预选道床。")
    low = float(s.min())
    span = (float(s.max()) - low) / scale
    if not .12 <= span <= 12:
        return sleeper, bed, stats
    ns = int(np.ceil(span/_DS - 1.e-8))
    axis = .5*(u1+u2)
    center = .5*(h1+h2)
    slope = (h2-h1)/(u2-u1)
    # Restrict costly arithmetic to the lower, central strip. Keep all point
    # IDs for final decisions, even for heavily oversampled scan positions.
    chosen = np.flatnonzero((u > axis-_LEFT*scale) & (u < axis+_LEFT*scale) &
                            (h > center-.62*scale) & (h < center-.11*scale) &
                            ~rail_mask & ~lining_mask)
    if len(chosen)<80:
        return sleeper, bed, stats
    x = (u[chosen].astype(float)-axis)/scale
    depth = (center-h[chosen])/scale + slope*x
    valid = (depth>=_MIN_DEPTH) & (depth<_MIN_DEPTH+_NZ*_DZ) & (abs(x)<_LEFT)
    chosen, x, depth = chosen[valid], x[valid], depth[valid]
    if len(chosen)<80:
        return sleeper, bed, stats
    i = np.minimum(ns-1, ((s[chosen]-low)/(scale*_DS) + 1.e-8).astype(np.int32))
    j = np.minimum(_NX-1, ((x+_LEFT)/_DX + 1.e-8).astype(np.int32))
    _check(cancelled)
    cells = _cell_depths(i*_NX+j, depth, ns)
    fit = _slab(cells)
    if fit is None:
        return sleeper, bed, stats
    plane = (fit[0] + fit[1]*(np.arange(ns)[:,None]-.5*ns)*_DS + fit[2]*_X)
    pads, across, runs = _strips(cells, plane)
    _check(cancelled)
    lift = plane[i,j] - depth
    offset = abs(x)
    raised = (pads[i] & (offset <= 1.045) & (depth >= .207) & (lift < .15) &
              (((offset>=.395) & (lift>.010)) | (across[i] & (offset<.45) & (lift>.0025))))
    # A transverse boundary can bisect a cell. Recover only points with a
    # substantial measured step in the adjacent cell, never the flat floor.
    def expand(bands):
        return bands | np.r_[False, bands[:-1]] | np.r_[bands[1:], False]

    raised |= (expand(pads)[i] & (offset<=1.045) & (depth>=.207) &
               (lift>.017) & (lift<.15) & ((offset>=.395) | expand(across)[i]))
    sleeper[chosen[raised]] = True
    # Restrict bed to cells supported by the horizontal slab, leaving out
    # lateral drains and walkways. Never double-assign a sleeper or rail.
    support = abs(plane-cells) < .017
    adjacent = np.pad(support, ((1,1),(1,1)))
    support = sum(adjacent[a:a+ns,b:b+_NX].astype(np.int8) for a in range(3) for b in range(3))
    floor = ((offset < 1.17) & (abs(lift)<.015) & (support[i,j] >= 2) & ~raised)
    bed[chosen[floor]] = True
    stats.update(
        bed_depth=round(float(fit[0]*scale), 6),
        sleeper_bands=len(runs),
        sleeper_cross_bands=len(_runs(across)),
        sleeper_note=(f"轨下邻域检出 {len(runs)} 组凸台，复核枕面、承轨台及扣件边缘。"
                      if sleeper.any() else "未检测到成对凸台，平整或被遮挡的枕面需手工检查。"),
        bed_note=(f"轨顶下方约 {fit[0]*scale:.3f} 的中央道床，复核槽边和枕间。"
                  if bed.any() else "轨下可见道床不足，需手工检查。"))
    return sleeper, bed, stats
