"""Side projection and editable wall bands in the aligned tunnel frame (s,u,h).

Facing increasing s, positive u points left. Bounds tuples refer to world
coordinates, never to the screen pixels of either canvas.
"""
import math
import operator

import numpy as np

from .projection import raster_ppm


_EMPTY = (math.inf, -math.inf, math.inf, -math.inf)
_BLOCK = 262_144


def _pixel_spans(w, h):
    # The points at the two bounds map to the centres of the end pixels.
    nx, ny = operator.index(w) - 1, operator.index(h) - 1
    if nx < 1 or ny < 1:
        raise ValueError("等比视图每个方向至少需要两个像素")
    return nx, ny


def view_scale(bounds, w, h):
    """Source units per pixel, using the limiting axis for an unfitted box."""
    nx, ny = _pixel_spans(w, h)
    x0, x1, y0, y1 = map(float, bounds)
    if not all(map(math.isfinite, (x0, x1, y0, y1))) or x1 <= x0 or y1 <= y0:
        raise ValueError("视图坐标范围无效")
    return max((x1 - x0) / nx, (y1 - y0) / ny)


def metric_bounds(cx, cy, units_per_pixel, w, h):
    """Frame a centre at one fixed source-unit scale along both pixel axes."""
    nx, ny = _pixel_spans(w, h)
    cx, cy, scale = map(float, (cx, cy, units_per_pixel))
    if not all(map(math.isfinite, (cx, cy, scale))) or scale <= 0:
        raise ValueError("视图中心必须有限，比例必须为正数")
    hx, hy = scale * nx / 2, scale * ny / 2
    return cx - hx, cx + hx, cy - hy, cy + hy


def equal_fit(bounds, w, h):
    """Pad symmetrically to fit all of a source box at a common axis scale."""
    x0, x1, y0, y1 = map(float, bounds)
    scale = view_scale((x0, x1, y0, y1), w, h)
    fit = metric_bounds(x0 + (x1 - x0) / 2, y0 + (y1 - y0) / 2, scale, w, h)
    # Do not lose a point exactly on a data boundary to one rounding ulp.
    return min(x0, fit[0]), max(x1, fit[1]), min(y0, fit[2]), max(y1, fit[3])


def wall_bounds(mode, custom_bounds=None, section_width=None):
    """Return (u_min,u_max,h_min,h_max), or None if no lateral filter applies.

    Left/right presets show the outer half of the corresponding semispan. They
    use the surface fit's observed width, so panning/zooming do not change the
    physical region. Without a width, each preset uses its signed half-space.
    'example' has its own legacy mask in the viewer and must be handled there.
    """
    if mode in ("overview", "section"):
        return None
    if mode == "custom":
        if custom_bounds is None:
            return _EMPTY
        u0,u1,h0,h1=map(float,custom_bounds)
        if not all(map(math.isfinite,(u0,u1,h0,h1))):
            raise ValueError("壁带框坐标必须有限")
        return min(u0,u1),max(u0,u1),min(h0,h1),max(h0,h1)
    if mode not in ("left","right"):
        raise ValueError(f"未定义侧壁模式 {mode!r}")
    width=float(section_width) if section_width is not None else 0.
    lower=width*.25 if math.isfinite(width) and width>0 else np.nextafter(0.,1.)
    if mode=="left":
        return lower, math.inf,-math.inf,math.inf
    return -math.inf,-lower,-math.inf,math.inf


def wall_mask(part, mode, custom_bounds=None, section_width=None):
    """Return a full-row mask in this part's point order. Never changes IDs."""
    box=wall_bounds(mode,custom_bounds,section_width)
    if box is None:
        return None
    u,h=np.asarray(part["u"]),np.asarray(part["h"])
    if u.ndim!=1 or h.shape!=u.shape:
        raise ValueError("横向偏距和断面高度必须对应同一批点")
    u0,u1,h0,h1=box
    if box==_EMPTY:
        return np.zeros(u.shape,bool)
    # All imported point records are finite. Keep this helper well-defined for
    # standalone arrays and preview datasets as well.
    eligible=np.empty(u.shape,bool)
    for i in range(0,len(u),_BLOCK):
        a,b=u[i:i+_BLOCK],h[i:i+_BLOCK]
        eligible[i:i+_BLOCK]=((a>=u0)&(a<=u1)&(b>=h0)&(b<=h1)
            &np.isfinite(a)&np.isfinite(b))
    return eligible


def side_fit_bounds(part,interval,mask=None,wall=None):
    """Fit (s_min,s_max,h_min,h_max). The current interval pins horizontal extent.

    For a user-defined cross-section box, show its entire height even if there
    are no returns there. A left/right preset fits just the eligible points.
    Empty bands fall back to the whole finite slice height; the UI can display
    an empty-state hint without inventing points.
    """
    a,b=map(float,interval)
    if a>b or not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("区段沿程范围无效")
    if a==b:
        a-=.5
        b+=.5
    if wall is not None and math.isfinite(wall[2]) and math.isfinite(wall[3]):
        lo,hi=wall[2:4]
    else:
        h=np.asarray(part["h"])
        if h.ndim!=1:
            raise ValueError("断面高度应为一维数据")
        eligible=None if mask is None else np.asarray(mask)
        if eligible is not None and (eligible.shape!=h.shape or eligible.dtype!=np.bool_):
            raise ValueError("拟合范围与壁带原点序不符")
        def extrema(mask):
            lo,hi=math.inf,-math.inf
            for i in range(0,len(h),_BLOCK):
                v=h[i:i+_BLOCK]
                ok=np.isfinite(v)
                if mask is not None:
                    ok &= mask[i:i+_BLOCK]
                if ok.any():
                    values=v if ok.all() else v[ok]
                    lo,hi=min(lo,float(values.min())),max(hi,float(values.max()))
            return lo,hi
        lo,hi=extrema(eligible)
        if hi<lo and eligible is not None:
            lo,hi=extrema(None)
        if hi<lo:
            lo,hi=-.5,.5
    if hi==lo:
        hi+=.5
        lo-=.5
    px=max((b-a)*.03,1.e-7)
    py=max((hi-lo)*.03,1.e-7)
    return a-px,b+px,lo-py,hi+py


def render_detail_ppm(part, width, height, bounds, mask=None):
    """Count every eligible point inside the viewport, including isolated details.

    Pixel counts replace global stride decimation. Cost scales with the number
    of points in the current section; only one chunk plus the raster is needed.
    """
    return raster_ppm(part["s"],part["h"],width,height,bounds,eligible=mask)
