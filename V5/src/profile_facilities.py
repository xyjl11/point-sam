"""Unseeded, geometry-only proposals for circular tunnel segments and paired steel rails.

The reduced 2D distributions estimate the profile. Decisions are evaluated on
the original ordered rows. Distances use a local unit of one fifth of the
estimated bore width. The geometry targets single-track tunnel sections.
"""
from __future__ import annotations

import numpy as np


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("已取消断面分析。")


def _fit_ring(u, h):
    """RANSAC on angle-balanced sector means followed by a robust circle fit."""
    r2 = u*u + h*h
    keep = (h > -1.95) & (r2 > 2.02**2) & (r2 < 3.45**2)
    if keep.sum() < 180:
        return None
    x, y = u[keep], h[keep]
    # One vote per sector avoids fitting a pipe, scanner or a dense flat panel.
    j = np.floor(np.degrees(np.arctan2(x, y))+180).astype(np.int32)
    n = np.bincount(j)
    valid = n >= 2
    if valid.sum() < 90:
        return None
    x = np.bincount(j, x)[valid] / n[valid]
    y = np.bincount(j, y)[valid] / n[valid]
    A = np.column_stack((x, y, np.ones_like(x)))
    target = x*x + y*y
    # Fixed sampling seed gives repeatable fits across edits.
    triples = np.random.default_rng(36).integers(len(x), size=(960,3))
    triples = triples[np.abs(np.linalg.det(A[triples])) > 1.]
    if not len(triples):
        return None
    coef = np.linalg.solve(A[triples], target[triples][...,None])[...,0]
    cx, cy = coef[:,0]/2, coef[:,1]/2
    r2 = coef[:,2]+cx*cx+cy*cy
    good = (abs(cx)<.80) & (abs(cy)<.80) & (r2>2.14**2) & (r2<3.28**2)
    if not good.any():
        return None
    residuals = np.hypot(x-cx[good,None], y-cy[good,None]) - np.sqrt(r2[good,None])
    best = np.argmax(np.maximum(0, 1-(residuals/.045)**2).sum(axis=1))
    w = 1/np.hypot(1, residuals[best]/.025)
    for _ in range(5):
        a, b, c = np.linalg.lstsq(w[:,None]*A, w*target, rcond=None)[0]
        x0, y0 = a/2, b/2
        radius = np.sqrt(max(0., c+x0*x0+y0*y0))
        err = np.hypot(x-x0, y-y0)-radius
        w = 1/np.hypot(1, err/.018)
    inliers = abs(err) < .029
    # Need broad support of both the vault and a side including the crown.
    if not (2.14 < radius < 3.28 and max(abs(x0), abs(y0)) < .8 and
            inliers.sum() >= max(80, .36*len(x)) and
            (inliers & (y-y0 > .75*radius)).sum() >= 20 and
            (inliers & (abs(x-x0) > .86*radius)).sum() >= 12):
        return None
    return float(x0), float(y0), float(radius), int(inliers.sum())


def _radial_rows(u, h, fit):
    """Use the circle as a coarse reference only, leaving room for joint offsets."""
    x, y, radius, _ = fit
    du, dh = u-x, h-y
    d2 = du*du + dh*dh
    # Only extend below the old -.695 cutoff if the local wall model supports it.
    keep = (dh > -.78*radius) & (d2 < (radius+.048)**2) & (d2 > (radius-.048)**2)
    bins = np.floor(np.degrees(np.arctan2(du[keep], dh[keep]))+180).astype(np.int32)
    return keep, bins, np.sqrt(d2[keep])-radius


def _arc_support(u, h, positions, fit, n_s):
    """Recover a coherent wall radius by angle, downweighting clustered returns.

    The innermost layer may be a pipe or wall bracket. Use the strongest smooth
    sheet near the fitted bore with support from both adjacent angles and
    separate chainages. Each station has capped influence on the radial mode.
    """
    keep, bins, residual = _radial_rows(u, h, fit)
    r = np.clip(np.rint(residual/.002).astype(np.int32)+24, 0, 48)
    hist = np.bincount((bins*49+r)*n_s+positions[keep],
                       minlength=361*49*n_s).reshape(361,49,n_s)
    votes = np.sqrt(np.minimum(hist, 16)).sum(axis=2)
    votes /= np.maximum(1., votes.sum(axis=1, keepdims=True))

    def smooth(arr, axis, kernel):
        half = len(kernel)//2
        # The padded tail is outside the invert or outside the coarse search.
        t = np.swapaxes(arr, axis, 0)
        stretched = np.pad(t, ((half,half),(0,0)))
        out = sum(w*stretched[i:i+len(t)] for i,w in enumerate(kernel))
        return np.swapaxes(out, axis, 0)

    score = smooth(smooth(votes, 1, (1,2,3,2,1)), 0, (1,2,3,4,4,4,3,2,1))
    # Prefer a coherent nearby wall over an isolated second surface.
    centers = (np.arange(49)-24)*.002
    score *= 1/(1+(centers/.030)**2)
    peak = centers[score.argmax(axis=1)]
    close = abs(residual-peak[bins]) < .0075
    occ = np.bincount(bins[close]*n_s+positions[keep][close],
                      minlength=361*n_s).reshape(361,n_s)>0
    occupied = np.convolve(occ.any(axis=1),np.ones(7),mode="same")
    coverage = np.convolve(occ.sum(axis=1),np.ones(7),mode="same")
    # At an oval vault the outer sheet can sit further away than the global
    # tolerance. Require a wider coherent arc before following it outwards.
    nearby = np.lib.stride_tricks.sliding_window_view(np.pad(peak, 5), 11)
    sustained = ((abs(nearby-peak[:,None]) < .007).sum(axis=1) >= 9)
    in_band = (abs(peak)<=.034) | ((peak>.034)&(peak<=.044)&sustained&(occupied==7))
    valid = (occupied>=4) & (coverage>=min(7,n_s)) & in_band
    # Require a nearby measured wall in the lower corners. A raised slab
    # crossing the extrapolated circle on a single ray is not wall support.
    low = np.abs(np.arange(361)+.5-180)>133
    valid &= ~low | occ.any(axis=1)
    return valid, peak, np.where(coverage<18, .017, .011)


def _lining(u, h, fit, support):
    keep, bins, residual = _radial_rows(u, h, fit)
    valid, peak, tolerance = support
    offset = residual-peak[bins]
    # Be more conservative facing inwards where clips and cables sit.
    keep[keep] = valid[bins] & (offset > -tolerance[bins]) & (offset < tolerance[bins]+.005)
    return keep


def _rail_peaks(x, h, slices, n_s, sign):
    """Score the head, recessed web and free space using longitudinal occupancy."""
    # Equal votes per occupied surface cell, regardless of return density.
    cell = .008
    n_u, n_h = 196, 161
    ix = np.floor(x*sign/cell).astype(np.int32)
    iy = np.floor((h+2.88)/cell).astype(np.int32)
    grid = np.bincount((ix*n_h+iy)*n_s+slices,minlength=n_u*n_h*n_s)
    grid = (grid.reshape(n_u,n_h,n_s)>0).sum(axis=2)/n_s
    integral = np.pad(grid.cumsum(axis=0).cumsum(axis=1), ((1,0),(1,0)))
    i = np.arange(23,167)[:,None]
    j = np.arange(34,143)[None,:]

    def rect(x1,x2,y1,y2):
        return (integral[i+x2+1,j+y2+1] - integral[i+x1,j+y2+1]
                - integral[i+x2+1,j+y1] + integral[i+x1,j+y1])

    head = rect(-4,4,-1,1)
    web = rect(-2,2,-15,-8)
    above = rect(-5,5,3,9)
    side = rect(-10,-6,-4,1)+rect(6,10,-4,1)
    clutter = rect(-8,-4,-14,-8)+rect(4,8,-14,-8)
    # A broad, continuous floor or ledge has no independent rail web.
    score = (np.minimum(head,12) + .58*np.minimum(web,12)
             - 1.1*above - .72*side - .55*clutter)
    score[(head<1.45)|(above>head*.43)|(side>head*.85)] = -1
    peaks = []
    for _ in range(8):
        row,col = np.unravel_index(np.argmax(score),score.shape)
        if score[row,col] < 1.6:
            break
        center = (i[row,0]+.5)*cell*sign
        top = (j[0,col]+.5)*cell-2.88
        vote = score[row,col]
        score[max(0,row-8):row+9,max(0,col-8):col+9] = -1
        hit = (abs(x-center)<.047)&(abs(h-top)<.017)
        seen = np.bincount(slices[hit], minlength=n_s)>0
        # Missing returns under the scanner can leave a gap between good ends.
        ends = seen[:n_s//3].any() and seen[-(n_s//3):].any()
        if hit.sum() < 12 or seen.sum() < max(3,n_s*(.48 if ends else .625)):
            continue
        xx,yy = x[hit],h[hit]
        lo,hi = np.quantile(xx,[.018,.982])
        if not .020 <= hi-lo < .093:
            continue
        # The visible web may be only one side of the rail, unlike the head.
        center = (lo+hi)/2
        top = np.quantile(yy,.82)
        stem = (abs(x-center)<.027)&(h<top-.061)&(h>top-.124)
        solid = (web[row,col]>=.7 and stem.sum()>=5 and
                 np.count_nonzero(np.bincount(slices[stem]))>=n_s*.375 and
                 np.ptp(h[stem])>=.018)
        if not solid:
            # A rail with an occluded web still needs a continuous head flank.
            # A second fully-observed profile is mandatory in _rail_pair.
            flank = ((abs(x-center)>.022)&(abs(x-center)<.042)&
                     (h<top-.015)&(h>top-.041))
            if not (.045 < hi-lo < .082 and ends and flank.sum()>=8
                    and np.ptp(h[flank])>.011
                    and np.count_nonzero(np.bincount(slices[flank])) >= .50*n_s):
                continue
            vote *= .62
        peaks.append((float(center),float(top),float(vote),bool(solid)))
    return peaks


def _rail_pair(u, h, slices, n_s):
    search = (abs(u) < 1.5) & (abs(u) > .06) & (h>-2.87) & (h<-1.62)
    if search.sum()<50:
        return None
    x,y,t = u[search], h[search], slices[search]
    sides = []
    for sign in (-1,1):
        k = x*sign>0
        peaks = _rail_peaks(x[k],y[k],t[k],n_s,sign)
        if not peaks:
            return None
        sides.append(peaks)
    pairs = []
    for left in sides[0]:
        for right in sides[1]:
            span = right[0]-left[0]
            rise = abs(left[1]-right[1])
            if not (left[3] or right[3]):
                continue
            if not (left[3] and right[3]) and (abs(span-1.5)>.069 or rise>.048):
                continue
            if 1.24 < span < 1.78 and rise < .125:
                score = (left[2]+right[2]+min(left[2],right[2])
                         -abs(span-1.50)*24 -rise*35)
                pairs.append((score,left,right))
    if not pairs:
        return None
    pairs.sort(reverse=True)
    if pairs[0][0]<5 or (len(pairs)>1 and pairs[1][0]>.94*pairs[0][0]):
        return None
    return pairs[0][1:]


def _foot_support(u, h, slices, n_s, pair):
    """Filter isolated fasteners using longitudinal evidence in the rail frame."""
    support = []
    for center, top, *_ in pair:
        k = (abs(u-center)<.082) & (h >= top-.180) & (h < top-.130)
        ix = np.floor((u[k]-center+.092)/.004).astype(np.int32)
        iy = np.floor((top-h[k]-.120)/.004).astype(np.int32)
        grid = np.bincount((ix*18+iy)*n_s+slices[k],minlength=46*18*n_s)
        grid = grid.reshape(46,18,n_s)>0
        # One vote per station, regardless of how densely a clip was observed.
        seen = grid | np.roll(grid, 1, axis=0) | np.roll(grid, -1, axis=0)
        seen = seen | np.roll(seen, 1, axis=1) | np.roll(seen, -1, axis=1)
        support.append(seen.sum(axis=2)>=max(2,.25*n_s))
    return support


def _rail_surface(u, h, pair, support):
    mask = np.zeros(len(u), bool)
    for (center, top, *_), stable in zip(pair, support):
        q = (abs(u-center)<.080) & (h >= top-.176) & (h < top+.010)
        depth = top-h[q]
        dx = u[q]-center
        width = np.interp(depth,[.039,.050,.065,.080,.132,.146,.153,.160,.166,.176],
                          [.042,.036,.024,.017,.017,.024,.038,.063,.076,.076])
        keep = abs(dx)<width
        foot = (depth>.140) & (abs(dx)>.017)
        ix = np.floor((dx[foot]+.092)/.004).astype(np.int32)
        iy = np.floor((depth[foot]-.120)/.004).astype(np.int32)
        keep[foot] &= stable[ix,iy]
        mask[q] = keep
    return mask


def _sample(size,limit):
    """Jittered systematic sample avoids aliasing organised point scans."""
    if size<=limit:
        return slice(None)
    return ((np.arange(limit)+np.random.default_rng(23).random(limit))*(size/limit)).astype(np.intp)


def detect_profile(part, width=None, cancelled=None):
    """Return two original-order boolean masks, plus JSON diagnostics in source units.

    Supply one full-width s interval with optional neighboring context. Narrow
    wall crops must be applied to the output rather than used for fitting.
    Neither method fills the gaps behind obstructions.
    """
    _check(cancelled)
    u,h,s = (np.asarray(part[k]) for k in ("u","h","s"))
    if u.ndim!=1 or u.shape!=h.shape or u.shape!=s.shape:
        raise ValueError("断面分析需要同一批沿程、横距及高度。")
    note = dict(lining_note="圆弧支撑不足，未预选衬砌。", rail_note="缺少连续的成对轨头与轨腰，未预选轨道。")
    lining = np.zeros(len(u),bool)
    rails = np.zeros_like(lining)
    if len(s)<80:
        return lining, rails, note
    if not all(np.isfinite(v).all() for v in (u,h,s)):
        raise ValueError("断面含非有限坐标。")
    if width is None or not np.isfinite(width) or width<=0:
        width = np.ptp(np.quantile(u[::max(1,len(u)//100000)], [.005,.995]))
        if width<=0:
            return lining,rails,note
    scale = float(width)/5.
    lo,hi = float(s.min()),float(s.max())
    if hi-lo < scale*.015:
        return lining,rails,note
    n_s = int(np.clip(np.ceil((hi-lo)/scale/.05),4,10))
    # Estimate shape using a bounded sample, classify using every original row.
    sample = _sample(len(u),170000)
    x,y = u[sample]/scale,h[sample]/scale
    ring = _fit_ring(x,y)
    def positions(ss):
        return np.minimum(n_s-1,((ss-lo)*(n_s/(hi-lo))).astype(np.int32))

    _check(cancelled)
    if ring is not None:
        support = _arc_support(x,y,positions(s[sample]),ring,n_s)
        note.update(center_uh=[round(v*scale,6) for v in ring[:2]],
                    radius=round(ring[2]*scale,6), supported_sectors=ring[3],
                    lining_model="angular-mode-v2", local_sectors=int(support[0].sum()),
                    lining_note=f"衬砌半径约 {ring[2]*scale:.3f}，局部校正 {support[0].sum()} 个角区。")
    # Keep memory bounded even when a long segment contains millions of returns.
    chunk = 400000
    sample = _sample(len(u),850000)
    x,y,t = u[sample]/scale,h[sample]/scale,positions(s[sample])
    pair = _rail_pair(x,y,t,n_s)
    _check(cancelled)
    if pair is not None:
        span = (pair[1][0]-pair[0][0])*scale
        feet = _foot_support(x,y,t,n_s,pair)
        stems = sum(p[3] for p in pair)
        reason = "请复核轨底及扣件交界。" if stems==2 else "一侧轨腰不清，请核对轨头和遮挡处。"
        note.update(rail_heads_uh=[[round(v*scale,6) for v in p[:2]] for p in pair],
                    rail_head_spacing=round(span,6),
                    rail_model="paired-head-foot-v2", rail_visible_webs=stems,
                    rail_note=f"双轨轨头中心距约 {span:.3f}，{reason}")
    for k in range(0,len(s),chunk):
        _check(cancelled)
        rows = slice(k,k+chunk)
        x,y = u[rows]/scale,h[rows]/scale
        if ring is not None:
            lining[rows] = _lining(x,y,ring,support)
        if pair is not None:
            rails[rows] = _rail_surface(x,y,pair,feet)
    lining &= ~rails
    return lining, rails, note
