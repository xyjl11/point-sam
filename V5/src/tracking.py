"""Conservative forward-only pipe proposals in the aligned tunnel frame.

Only the local search and fitting steps are allowed to subsample. The final shell
test runs on every input point in that slice. No label store is used here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class StopTracking(ValueError):
    """Insufficient evidence to propagate the current seed across a slice."""


@dataclass(frozen=True)
class Circle:
    center: np.ndarray       # u,h
    radius: float
    tolerance: float
    station: float


@dataclass
class Segment:
    interval: tuple[float, float]
    part: dict               # local context, with full-density original point IDs
    initial: np.ndarray      # proposed selection, aligned with part
    radius: float
    reason: str = ""         # a nonempty reason means stop here, even on a partial segment


def _distance(xy, center):
    return np.hypot(xy[:, 0] - center[0], xy[:, 1] - center[1])


def _core(stations, start, end, last):
    """Unique owner of a boundary point. Include the very last PTS station."""
    return (stations >= start) & ((stations <= end) if end >= last else (stations < end))


def _take(part, mask):
    return {name: part[name][mask] for name in ("id", "s", "u", "h")}


def _fit(xy):
    """Centered circle fit, rejecting nearly straight edges and short arcs."""
    if len(xy) < 10:
        raise StopTracking("可辨认的圆弧点不足")
    origin = xy.mean(0)
    q = xy - origin
    eigen = np.linalg.eigvalsh(q.T @ q)
    if eigen[0] <= .018 * eigen[1]:
        raise StopTracking("截面过平或近似直线")
    design = np.column_stack((2 * q, np.ones(len(q))))
    x, y, k = np.linalg.lstsq(design, np.sum(q*q, axis=1), rcond=None)[0]
    c = origin + [x, y]
    r = math.sqrt(max(0., k + x*x + y*y))
    if not np.isfinite(r) or r < 1e-8:
        raise StopTracking("无法确定管径")
    angle = np.arctan2(xy[:, 1]-c[1], xy[:, 0]-c[0])
    bins = np.histogram(angle, np.linspace(-np.pi, np.pi, 17))[0]
    if np.count_nonzero(bins >= max(1, len(xy)*.018)) < 4:
        raise StopTracking("圆弧方向不充分，可能包含多个目标")
    return c, r


def _two_circles(xy, radius):
    """Reject a seed spanning two well-resolved adjacent arcs."""
    if len(xy) < 24:
        return False
    centered = xy-xy.mean(0)
    axis = np.linalg.eigh(centered.T @ centered)[1][:, -1]
    projection = centered @ axis
    split = projection < np.median(projection)
    fits = []
    for points in (xy[split], xy[~split]):
        try:
            c, r = _fit(points)
        except StopTracking:
            return False
        if r > .85*radius or np.median(np.abs(_distance(points, c)-r)) > .2*r:
            return False
        fits.append((c, r))
    (c, r), (d, t) = fits
    return .5 < r/t < 2 and np.linalg.norm(c-d) > 1.7*max(r, t)


def _seed_at(part, start, end):
    s = part["s"]
    rows = (s >= start) & (s <= end)
    if rows.sum() < 12:
        raise StopTracking("种子末端过稀，请重新圈选一根完整管线")
    xy = np.column_stack((part["u"][rows], part["h"][rows]))
    # Reject isolated returns before estimating position and scatter.
    dist = _distance(xy, np.median(xy, 0))
    sample = xy[dist <= np.quantile(dist, .93) + 1e-10]
    c, r = _fit(sample)
    if _two_circles(sample, r):
        raise StopTracking("种子可能跨两根管线，请只圈一根")
    err = np.abs(_distance(sample, c)-r)
    if np.median(err) > .46*r or np.quantile(err, .8) > .76*r:
        raise StopTracking("种子截面残差较大，请缩窄选区")
    # Approximate inter-point spacing on the visible half-cylinder.
    pitch = math.sqrt(math.pi*r*(end-start)/len(sample))
    tol = min(.78*r, max(.08*r, .3*pitch, 1.15*np.quantile(err, .88)))
    return Circle(c, r, tol, float(np.mean(s[rows])))


def _seed(part, interval):
    a, b = interval
    if not a < b or len(part["id"]) < 20:
        raise StopTracking("至少需要 20 个管线种子点")
    if not (np.all(part["u"] > 0) or np.all(part["u"] < 0)):
        raise StopTracking("种子跨越隧道中心，请只选单侧的一根管线")
    width = min(.10, (b-a)/2)
    if part["s"].max() < b-width*.30:
        raise StopTracking("种子未延伸至本段末端，不能跳过缺口")
    while np.count_nonzero(part["s"] >= b-width) < 20 and width < b-a:
        width = min(width * 1.6, b-a)
    last = _seed_at(part, b-width, b)
    if abs(last.center[0]) <= 1.8*last.radius:
        raise StopTracking("种子靠近隧道中心，不能确定同侧壁")
    if np.quantile(_distance(np.c_[part["u"], part["h"]], last.center), .90) > 6*last.radius:
        raise StopTracking("种子过宽或包含多根管线，请缩短区段并重选")
    previous = None
    if b-2*width >= a-1e-9:
        try:
            p = _seed_at(part, b-2*width, b-width)
            if np.linalg.norm(last.center-p.center) < last.radius:
                previous = p
        except StopTracking:
            pass  # The terminal seed slice is still valid for a zero-slope prediction.
    return previous, last


def _hypotheses(xy, predicted, radius, tolerance):
    """Fit alternatives from deterministic three-point hypotheses, in radius units."""
    if len(xy) < 10:
        raise StopTracking("点数不足或遮挡中断")
    rng = np.random.default_rng(109)
    q = (xy - predicted) / radius
    if len(q) > 512:
        q = q[rng.choice(len(q), 512, replace=False)]
    a, b, c = q[rng.integers(len(q), size=(3, 256))]
    x, y = b-a, c-a
    det = 2*(x[:, 0]*y[:, 1] - x[:, 1]*y[:, 0])
    good = np.abs(det) > .1
    x, y, a, det = x[good], y[good], a[good], det[good]
    sqx, sqy = (x*x).sum(1), (y*y).sum(1)
    dc = np.column_stack((sqx*y[:, 1]-sqy*x[:, 1], sqy*x[:, 0]-sqx*y[:, 0])) / det[:, None]
    centers = dc+a
    radii = np.linalg.norm(dc, axis=1)
    use = (np.linalg.norm(centers, axis=1) < 1.45) & (radii > .65) & (radii < 1.40)
    centers = np.vstack(([0., 0.], centers[use]))
    radii = np.r_[1., radii[use]]
    d = np.hypot(centers[:, 0, None]-q[:, 0], centers[:, 1, None]-q[:, 1])
    hits = np.abs(d - radii[:, None]) < min(.36, max(.12, tolerance/radius))
    score = hits.sum(1) / (1 + .35*np.linalg.norm(centers, axis=1) + np.abs(radii-1))
    best = score.argmax()
    rivals = (np.linalg.norm(centers-centers[best], axis=1) > 1.5) & (score > .72*score[best])
    for rival in np.flatnonzero(rivals):
        # Two noisy fits to different sides of *one* arc are not two pipes.
        # A competing center must also have an independently supported arc.
        other = q[hits[rival] & ~hits[best]]
        if len(other) < max(12, .55*hits[best].sum()):
            continue
        try:
            alt, alt_radius = _fit(other)
        except StopTracking:
            continue
        if .60 < alt_radius < 1.45 and np.linalg.norm(alt - centers[rival]) < .38:
            raise StopTracking("出现相近的双解，可能串到邻管")
    return predicted + centers[best]*radius, radii[best]*radius


def _advance(piece, prior, last, seed, start, end):
    mid = (start+end)/2
    predicted = last.center
    if prior is not None:
        delta = (last.center - prior.center) * ((mid-last.station)/max(1e-8, last.station-prior.station))
        predicted = predicted + delta*min(1., .5*seed.radius/max(1e-12, np.linalg.norm(delta)))
    xy = np.column_stack((piece["u"], piece["h"]))
    r = .5*(seed.radius + last.radius)
    local = xy[_distance(xy, predicted) <= 3*r]
    center, radius = _hypotheses(local, predicted, r, seed.tolerance)
    near = np.abs(_distance(local, center)-radius) <= max(.31*r, seed.tolerance)
    fit, fit_radius = _fit(local[near])
    if not (.62*seed.radius <= fit_radius <= 1.5*seed.radius and .60*last.radius <= fit_radius <= 1.55*last.radius):
        raise StopTracking("管径突变")
    if (np.linalg.norm(fit-predicted) > .88*r or np.linalg.norm(fit-last.center) > 1.05*r
            or fit[0]*seed.center[0] <= 0):
        raise StopTracking("管心偏移过大")
    # Keep the seed scale as a prior in sparse or partially observed sections.
    radius = .72*fit_radius+.28*r
    candidate = np.abs(_distance(xy, fit)-radius) <= seed.tolerance
    stations = piece["s"][candidate]
    if len(stations) < 10:
        raise StopTracking("有效管壁点不足")
    quarters = np.histogram(stations, bins=np.linspace(start, end, 5))[0]
    if not np.all(quarters):
        raise StopTracking("沿程有缺口或遮挡")
    return Circle(fit, radius, seed.tolerance, mid), candidate


def _nearby(part, start, end, last, center, extent, wall):
    keep = _core(part["s"], start, end, last)
    keep &= (part["u"]*center[0] > 0)
    keep &= np.abs(part["u"]-center[0]) <= extent
    keep &= np.abs(part["h"]-center[1]) <= extent
    if wall is not None:
        keep &= wall
    return keep


def track(cloud, section, selection, interval, *, steps=5, width=.4, wall_filter=None, cancelled=None):
    """Yield the manually chosen seed, then up to five forward segments.

    Each item is detached from the large source section. Bounds never slide
    backwards at the end. A stopped segment only owns its reliable prefix.
    """
    if not 1 <= steps <= 5 or not .04 <= width <= .8:
        raise ValueError("追踪段数须为 1 到 5，段宽须在 0.04 至 0.8 之间")
    if getattr(cloud, "is_preview", True) or cloud.alignment.get("status") != "fitted":
        raise StopTracking("请等待完整点云和可靠断面拟合，参考轴模式不提供追踪")
    a, b = map(float, interval)
    if not np.isfinite([a, b]).all() or a >= b:
        raise ValueError("起始区段无效")
    if selection.dtype != np.bool_ or selection.shape != section["id"].shape:
        raise ValueError("种子掩码与区段不匹配")
    end = float(cloud.s_range[1])
    support = cloud.alignment.get("quality", {}).get("support_s", [])
    if len(support) == 2:
        if a < support[0] or b >= support[1]:
            raise StopTracking("种子位于断面拟合边界或外推段")
        limit = min(end, support[1])
    else:
        limit = end
    if cancelled and cancelled():
        return
    wall = wall_filter(section) if wall_filter else None
    owned = selection & _core(section["s"], a, b, end)
    if wall is not None and np.any(owned & ~wall):
        raise StopTracking("当前种子超出壁带范围")
    if owned.sum() > 500_000:
        raise StopTracking("种子点数过多，请缩短区段或收紧壁带")
    points = _take(section, owned)
    prior, seed = _seed(points, (a, b))
    last = seed
    extent = max(4.5*seed.radius, np.max(_distance(np.c_[points["u"], points["h"]], seed.center))*1.1)
    keep = _nearby(section, a, b, end, seed.center, extent, wall)
    if keep.sum() > 500_000:
        raise StopTracking("种子邻域过大，请缩短区段或收紧壁带")
    yield Segment((a, b), _take(section, keep), owned[keep], seed.radius)

    for j in range(steps):
        if cancelled and cancelled():
            return
        left, right = b+j*width, min(b+(j+1)*width, limit)
        if limit-right < 1e-10:
            right = limit
        if left >= right-1e-10:
            return
        full = cloud.section(left, right)
        if cancelled and cancelled():
            return
        wall = wall_filter(full) if wall_filter else None
        # One narrow local context per segment. Read and release one full
        # section at a time, never keep the complete five-segment cloud.
        slices = max(1, math.ceil((right-left)/.10 - 1e-8))
        nearby = _nearby(full, left, right, end, last.center, (4.5+slices)*seed.radius, wall)
        if nearby.sum() > 500_000:
            raise StopTracking("建议邻域过大，请减小段宽或收紧壁带")
        local = _take(full, nearby)
        del full, wall, nearby
        proposed = np.zeros(len(local["s"]), dtype=bool)
        edges = np.linspace(left, right, slices+1)
        reason = ""
        for lo, hi in zip(edges[:-1], edges[1:]):
            if cancelled and cancelled():
                return
            rows = _core(local["s"], lo, hi, end)
            try:
                circle, mask = _advance(_take(local, rows), prior, last, seed, lo, hi)
            except StopTracking as exc:
                reason = f"s {lo:.4f} 处停追 · {exc}"
                right = float(lo)
                break
            proposed[rows] = mask
            prior, last = last, circle
        if not proposed.any():
            raise StopTracking(reason)
        if not reason and right >= limit:
            reason = "已到达数据末端" if limit == end else "已到达断面可靠拟合范围末端"
        take = _core(local["s"], left, right, end)
        yield Segment((left, right), _take(local, take), proposed[take], last.radius, reason)
        if reason:
            return
