"""Pick full-resolution points in the tunnel frame and draw per-point overlays.

Masks index the particular full-resolution section on which they were made.
The caller discards them when changing source or section. Project persistence
uses positive, one-based PTS point IDs; screen pixels are never used as IDs.
"""
from __future__ import annotations

import operator

import numpy as np

from .annotations import FACILITY_IDS, LABEL_NAMES

CLASS_COLORS = {1: "#31b5fe", 2: "#ff9163", 3: "#bd8dff", 4: "#42b99b", 5: "#ffc1e7",
                6: "#d1ef83", 7: "#869fc5"}
SELECTION_COLOR = "#f8e54f"
CONFLICT_COLOR = "#ff637c"
SELECTION_CODE = len(LABEL_NAMES)
CONFLICT_CODE = SELECTION_CODE + 1
# A large lining surface may project onto a smaller facility. Rank by display
# priority only, keeping codes 4 and 5 reserved for actual lining and rails.
_DISPLAY_ORDER = (0, 7, 4, 6, 5, 1, 2, 3, SELECTION_CODE, CONFLICT_CODE)
DISPLAY_RANK = np.argsort(_DISPLAY_ORDER).astype(np.uint8)
_RGB_BY_CODE = np.array([(0, 0, 0), *(tuple(bytes.fromhex(c[1:])) for c in
               (*(CLASS_COLORS[i] for i in FACILITY_IDS), SELECTION_COLOR, CONFLICT_COLOR))], dtype=np.uint8)
_LUT = _RGB_BY_CODE[list(_DISPLAY_ORDER)]
_CHUNK = 262144


def _pair(values, name):
    try:
        a, b = values
        a, b = float(a), float(b)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} 需要两个数值") from exc
    if not np.isfinite((a, b)).all():
        raise ValueError(f"{name} 必须为有限数")
    return a, b


def _bounds(values, name):
    a, b = _pair(values, name)
    return min(a, b), max(a, b)


def _rect(values):
    if values is None:
        return None
    a = np.asarray(values, dtype=np.float64)
    if a.shape != (4,):
        raise ValueError("选框范围应为横坐标两端和高度两端")
    return (*_bounds(a[:2], "水平边界"), *_bounds(a[2:], "高度边界"))


def _ids(section):
    ids = np.asarray(section["id"])
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or (ids.size and ids.min() < 1):
        raise ValueError("本操作需要一维的有效原始点号；抽样预览不能标注")
    return ids


def _coords(section):
    ids = _ids(section)
    coords = tuple(np.asarray(section[k]) for k in ("s", "u", "h"))
    if any(v.shape != ids.shape or v.dtype.kind not in "fiu" for v in coords):
        raise ValueError("区段坐标与原始点号不一致")
    return coords


def _bools(mask, n=None):
    a = np.asarray(mask)
    if a.ndim != 1 or a.dtype != np.bool_ or (n is not None and len(a) != n):
        raise ValueError("选区掩膜必须与区段点序一一对应")
    return a


def circle_mask(section, center, radius, s_range=None):
    """Select a circular tube in (u,h) over a closed range of aligned s.

    This is a short, user-guided tube in *tunnel* coordinates. It does not
    infer a facility's boundary or continue across occlusions. The preview
    can be refined before assigning any label.
    """
    cu, ch = _pair(center, "圆心")
    radius = float(radius)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("半径必须大于零且为有限数")
    s, u, h = _coords(section)
    limits = None if s_range is None else _bounds(s_range, "沿程范围")
    out = np.empty(len(s), dtype=bool)
    for i in range(0, len(s), _CHUNK):
        k = slice(i, i + _CHUNK)
        hit = np.hypot(u[k].astype(np.float64, copy=False) - cu,
                       h[k].astype(np.float64, copy=False) - ch) <= radius
        hit &= np.isfinite(s[k]) if limits is None else (s[k] >= limits[0]) & (s[k] <= limits[1])
        out[k] = hit
    return out


def rectangle_mask(section, side_rect=None, cross_rect=None, s_range=None):
    """Intersect a side (s0,s1,h0,h1) box and cross (u0,u1,h0,h1) box.

    A caller can supply one box for a follow-up add/subtract. For an initial
    manual selection the UI collects both boxes before calling this function.
    Extrema are inclusive and either drag direction is accepted.
    """
    side, cross = _rect(side_rect), _rect(cross_rect)
    if side is None and cross is None:
        raise ValueError("至少需要一个选框")
    s, u, h = _coords(section)
    sl, sr = (-np.inf, np.inf) if s_range is None else _bounds(s_range, "沿程范围")
    ul, ur, hl, hr = -np.inf, np.inf, -np.inf, np.inf
    if side is not None:
        sl, sr = max(sl, side[0]), min(sr, side[1])
        hl, hr = side[2:]
    if cross is not None:
        ul, ur = cross[:2]
        hl, hr = max(hl, cross[2]), min(hr, cross[3])
    out = np.empty(len(s), dtype=bool)
    for i in range(0, len(s), _CHUNK):
        k = slice(i, i + _CHUNK)
        out[k] = ((s[k] >= sl) & (s[k] <= sr) & (u[k] >= ul) & (u[k] <= ur) &
                  (h[k] >= hl) & (h[k] <= hr) & np.isfinite(s[k]) &
                  np.isfinite(u[k]) & np.isfinite(h[k]))
    return out


def combine_masks(base, incoming, operation="replace"):
    """Return a new mask. Never modify a mask being used by a render job."""
    incoming = _bools(incoming)
    if base is not None:
        base = _bools(base, len(incoming))
    if operation == "replace":
        return incoming.copy()
    if operation == "add":
        return incoming.copy() if base is None else base | incoming
    if operation == "subtract":
        return np.zeros_like(incoming) if base is None else base & ~incoming
    raise ValueError("选区操作应为 replace、add 或 subtract")


def selected_ids(section, mask):
    """Unique source row IDs, ascending. Equal XYZ does not merge distinct IDs."""
    ids = _ids(section)
    return np.unique(ids[_bools(mask, len(ids))])


def overlay_ppm(ppm, x, y, width, height, bounds, labels=None, selected=None, *, target_label=None):
    """Composite full-resolution class and pending-selection pixels onto a P6.

    x/y, labels and selected must refer to the *same* section rows, even if
    the background density plot uses a decimated overview. Draw labelled
    points only, without colouring unobserved neighbours. At coincident
    projection pixels conflicts win, then candidates, facilities, and finally lining.
    Main editor views pass a target_label to flag existing classes that differ.
    This priority applies only to drawing; point classes are unaffected.
    """
    w, h = operator.index(width), operator.index(height)
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    if w <= 0 or h <= 0 or not isinstance(ppm, bytes) or not ppm.startswith(header) or len(ppm) != len(header) + 3*w*h:
        raise ValueError("底图尺寸或格式不一致")
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 1 or y.shape != x.shape or any(a.dtype.kind not in "fiu" for a in (x,y)):
        raise ValueError("颜色覆盖需要相同点序的两列坐标")
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != x.shape or labels.dtype.kind not in "ui" or (labels.size and
                 (labels.max() >= len(LABEL_NAMES) or labels.min() < 0)):
            raise ValueError(f"类别数组应与当前区段等长，值为 0 到 {len(LABEL_NAMES)-1}")
    if selected is not None:
        selected = _bools(selected, len(x))
    xmin,xmax,ymin,ymax = map(float, bounds)
    if not np.isfinite((xmin,xmax,ymin,ymax)).all() or not (xmax>xmin and ymax>ymin):
        raise ValueError("视图坐标范围无效")
    if labels is None and selected is None:
        return ppm
    sx,sy = (w-1)/(xmax-xmin),(h-1)/(ymax-ymin)
    layer = None
    for i in range(0,len(x),_CHUNK):
        k = slice(i,i+_CHUNK)
        if labels is None:
            coloured = selected[k].copy()
        else:
            coloured = labels[k] != 0
            if selected is not None:
                coloured |= selected[k]
        if not coloured.any():
            continue
        xx, yy = x[k], y[k]
        coloured &= (xx>=xmin)&(xx<=xmax)&(yy>=ymin)&(yy<=ymax)
        if not coloured.any():
            continue
        ix = np.rint((xx[coloured].astype(np.float64,copy=False)-xmin)*sx).astype(np.intp)
        iy = np.rint((ymax-yy[coloured].astype(np.float64,copy=False))*sy).astype(np.intp)
        if layer is None:
            layer = np.zeros(w*h,np.uint8)
        if labels is None:
            layer[iy*w+ix] = SELECTION_CODE
        else:
            codes = DISPLAY_RANK[labels[k][coloured].astype(np.uint8, copy=False)]
            if selected is not None:
                pending = selected[k][coloured]
                if target_label is not None:
                    conflict = pending & (codes != 0) & (codes != DISPLAY_RANK[target_label])
                    codes[pending] = SELECTION_CODE
                    codes[conflict] = CONFLICT_CODE
                else:
                    codes[pending] = SELECTION_CODE
            np.maximum.at(layer, iy*w+ix, codes)
    if layer is None:
        return ppm
    rgb = np.frombuffer(ppm, dtype=np.uint8, offset=len(header)).reshape(-1,3).copy()
    touched = layer != 0
    rgb[touched] = _LUT[layer[touched]]
    return header + rgb.tobytes()
