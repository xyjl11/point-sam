"""NumPy density projection for the tunnel browser's two Tk views."""

import operator

import numpy as np


BACKGROUND = (12, 22, 31)
_BLOCK = 1_000_000


def _geometry(x, y, width, height):
    width, height = operator.index(width), operator.index(height)
    if width < 1 or height < 1:
        raise ValueError("视图的宽度和高度必须为正数")
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError("投影需要长度相同的一维坐标")
    return x, y, width, height


def fit_bounds(x, y, width, height, equal=False):
    """Fit all finite coordinate pairs with 3% margins, optionally at 1:1 scale."""
    x, y, width, height = _geometry(x, y, width, height)
    xmin = ymin = np.inf
    xmax = ymax = -np.inf
    for i in range(0, x.size, _BLOCK):
        a, b = x[i:i + _BLOCK], y[i:i + _BLOCK]
        valid = np.isfinite(a) & np.isfinite(b)
        if np.any(valid):
            if not np.all(valid):
                a, b = a[valid], b[valid]
            xmin, xmax = min(xmin, float(a.min())), max(xmax, float(a.max()))
            ymin, ymax = min(ymin, float(b.min())), max(ymax, float(b.max()))
    if not np.isfinite(xmin):
        xmin, xmax, ymin, ymax = -0.5, 0.5, -0.5, 0.5
    dx, dy = xmax - xmin, ymax - ymin
    cx, cy = xmin + dx * 0.5, ymin + dy * 0.5
    if dx == 0.0:
        dx = 1.0
    if dy == 0.0:
        dy = 1.0
    dx, dy = dx * 1.06, dy * 1.06
    if equal:
        ratio = max(1, width - 1) / max(1, height - 1)
        dx, dy = max(dx, dy * ratio), max(dy, dx / ratio)
    return cx - dx / 2, cx + dx / 2, cy - dy / 2, cy + dy / 2


def raster_ppm(x, y, width, height, bounds, *, eligible=None):
    """Rasterize exact in-view points into binary P6 for Tk PhotoImage.

    Bounds are (xmin, xmax, ymin, ymax), inclusive. The four extrema map to
    pixel centers 0 or width-1 / height-1, with positive Y pointing up.
    Optional eligible is a boolean mask in source row order. Applying it in
    blocks avoids copying entire wall bands when zoomed to a small area.
    No picking semantics depend on this display raster.
    """
    x, y, width, height = _geometry(x, y, width, height)
    if eligible is not None:
        eligible = np.asarray(eligible)
        if eligible.dtype != np.bool_ or eligible.shape != x.shape:
            raise ValueError("投影筛选须与原始区段点序一致")
    xmin, xmax, ymin, ymax = (float(v) for v in bounds)
    if not np.isfinite((xmin, xmax, ymin, ymax)).all() or not (xmax > xmin and ymax > ymin):
        raise ValueError("视图坐标范围无效")
    n_pixels = width * height
    counts = np.zeros(n_pixels, dtype=np.intp)
    sx = (width - 1) / (xmax - xmin)
    sy = (height - 1) / (ymax - ymin)
    for i in range(0, x.size, _BLOCK):
        a, b = x[i:i + _BLOCK], y[i:i + _BLOCK]
        keep = (a >= xmin) & (a <= xmax) & (b >= ymin) & (b <= ymax)
        if eligible is not None:
            keep &= eligible[i:i + _BLOCK]
        if not np.any(keep):
            continue
        if not np.all(keep):
            a, b = a[keep], b[keep]
        # Compute in double precision even for signed/unsigned integer input.
        ix = np.rint((a.astype(np.float64, copy=False) - xmin) * sx).astype(np.intp)
        iy = np.rint((ymax - b.astype(np.float64, copy=False)) * sy).astype(np.intp)
        counts += np.bincount(iy * width + ix, minlength=n_pixels)

    return density_image(counts,width,height)


def density_image(counts,width,height):
    n_pixels=width*height
    # Adapt to occupied pixels only. A single hot pixel does not wash out
    # thin, sparsely sampled structures. Empty pixels keep a distinct colour.
    active = counts != 0
    rgb = np.empty((n_pixels, 3), dtype=np.uint8)
    rgb[:] = BACKGROUND
    if active.any():
        occupied = counts[active]
        p90 = np.percentile(occupied, 90)
        knee = max(1.2, np.log1p(p90) * 0.62)
        top = min(int(occupied.max()), 65535)
        t = -np.expm1(-np.log1p(np.arange(top + 1, dtype=np.float64)) / knee)
        low = np.array([71, 134, 155])
        high = np.array([240, 250, 243])
        lut = np.rint(low + t[:, None] * (high - low)).astype(np.uint8)
        rgb[active] = lut[np.minimum(occupied, top)]
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    return header + rgb.tobytes()
