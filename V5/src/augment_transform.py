"""Reproducible tunnel geometry and point-wise augmentation of training blocks."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from numbers import Integral, Real
from statistics import NormalDist
import struct

import numpy as np


_UINT32_MAX = (1 << 32) - 1
_INV53 = 2.0 ** -53
_BINS = 1 << 16


def _number(value, name, lo, hi):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not lo <= value <= hi):
        raise ValueError(f"{name}须为 {lo} 到 {hi} 之间的有限数。")
    return float(value)


def _integer(value, name, lo, hi=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name}须为整数。")
    value = int(value)
    if value < lo or (hi is not None and value > hi):
        raise ValueError(f"{name}超出允许范围。")
    return value


def _mirror(value):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("左右镜像开关须为布尔值。")
    return bool(value)


@dataclass(frozen=True)
class Settings:
    """Limits for one family of copies. All distances use source units."""
    yaw: float = 5.
    scale: float = .02
    shift: float = .02
    jitter: float = .003
    dropout: float = .08
    mirror: bool = False
    seed: int = 42

    def __post_init__(self):
        for key, label, upper in (("yaw", "旋转角度", 180), ("scale", "缩放偏差", .3),
                                  ("shift", "平移上限", 10), ("jitter", "抖动标准差", 1),
                                  ("dropout", "随机删点率", .9)):
            object.__setattr__(self, key, _number(getattr(self, key), label, 0, upper))
        object.__setattr__(self, "mirror", _mirror(self.mirror))
        object.__setattr__(self, "seed", _integer(self.seed, "随机种子", 0, _UINT32_MAX))


def _array(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "fiu":
        raise ValueError(f"{name}坐标或维度无效。")
    with np.errstate(over="ignore"):
        a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"{name}坐标须为有效的双精度数。")
    return a


def _frame(center, axes):
    center = _array(center, (3,), "增强中心")
    axes = _array(axes, (3, 3), "隧道坐标轴")
    if (np.any(np.abs(axes) > 1.0000001)
            or not np.allclose(axes[2], (0., 0., 1.), rtol=0, atol=1e-7)
            or not np.allclose(axes @ axes.T, np.eye(3), rtol=0, atol=1e-7)):
        raise ValueError("隧道坐标轴须依次为水平沿程、水平横向和世界 Z 轴的正交单位向量。")
    return center, axes


def plan(settings: Settings, group: str, index: int, center, axes) -> dict:
    """Freeze one JSON-safe copy. Axis vectors are rows in world coordinates.

    A positive yaw turns world +X towards +Y. Scale is the actual multiplier,
    shift is a world XYZ vector and point_seed keys the per-row random streams.
    """
    if not isinstance(settings, Settings):
        raise ValueError("请提供有效的增强参数。")
    if not isinstance(group, str) or not group.strip():
        raise ValueError("增强分组标识不能为空。")
    index = _integer(index, "副本序号", 1)
    center, axes = _frame(center, axes)
    # Canonical encoding separates groups and copy numbers unambiguously.
    identity = json.dumps(["tunnel-augment-v1", settings.seed, group, index],
                          separators=(",", ":")).encode("ascii")
    point_seed, *draws = struct.unpack_from("<6Q", hashlib.sha512(identity).digest())
    yaw, scale, *shift = (2. * ((word >> 11) * _INV53) - 1. for word in draws)
    return dict(schema=1, group=group, index=index, seed=settings.seed, point_seed=point_seed,
                center=center.tolist(), axes=axes.tolist(), yaw_deg=yaw * settings.yaw,
                scale=1. + scale * settings.scale, shift=[v * settings.shift for v in shift],
                mirror=settings.mirror, jitter=settings.jitter, dropout=settings.dropout)


def _uniform(ids, seed, stream):
    """SplitMix64 finalizer on (stream, original point ID), modulo 2**64."""
    word = ids.astype(np.uint64)
    word ^= np.uint64((stream << 32) ^ seed)
    word += np.uint64(0x9E3779B97F4A7C15)
    word ^= word >> 30
    word *= np.uint64(0xBF58476D1CE4E5B9)
    word ^= word >> 27
    word *= np.uint64(0x94D049BB133111EB)
    word ^= word >> 31
    return (word >> 11).astype(np.float64) * _INV53


@lru_cache(maxsize=1)
def _quantiles():
    # A shared 512 KiB inverse CDF table avoids per-row rejection and prevents
    # differing vectorized transcendental paths at the ends of preview blocks.
    normal = NormalDist()
    lo = normal.cdf(-3.)
    step = (1. - 2. * lo) / _BINS
    table = np.fromiter((normal.inv_cdf(lo + i*step) for i in range(_BINS + 1)),
                        dtype=np.float64, count=_BINS + 1)
    table[0], table[-1] = -3., 3.
    table.flags.writeable = False
    return table


def _normal(ids, seed, stream):
    """Independent standard normal truncated to [-3,3], with linear interpolation."""
    position = _uniform(ids, seed, stream) * _BINS
    left = position.astype(np.uint32)
    table = _quantiles()
    a = table[left]
    return a + (position - left) * (table[left + 1] - a)


def _columns(block):
    try:
        xyz, labels, ids, source = (np.asarray(block[key]) for key in
                                    ("xyz", "class_id", "point_id", "intensity"))
    except (KeyError, TypeError) as exc:
        raise ValueError("增强数据缺少点坐标、类别、原点号或源值。") from exc
    n = ids.size
    if (xyz.shape != (n, 3) or xyz.dtype != np.float64 or ids.shape != (n,) or ids.dtype != np.uint32
            or labels.shape != (n,) or labels.dtype != np.uint8 or source.shape != (n,)
            or source.dtype != np.int32):
        raise ValueError("增强数据各列的长度、形状或类型不匹配。")
    if not np.isfinite(xyz).all() or np.any(ids == 0) or np.any(labels > 7):
        raise ValueError("增强数据含无效坐标、原点号或类别。")
    return xyz, labels, ids, source


def _geometry(xyz, ids, center, axes, yaw, scale, shift, mirror, jitter, seed):
    # Use separate per-coordinate operations, avoiding BLAS accumulation order
    # changes between a single preview row and a large export block.
    horizontal = mirror or yaw != 0. or scale != 1.
    if horizontal:
        x = xyz[:, 0] - center[0]
        y = xyz[:, 1] - center[1]
        if mirror:
            u, v = axes[1, :2]
            twice = 2. * (x*u + y*v) / (u*u + v*v)
            x -= twice * u
            y -= twice * v
        angle = math.radians(yaw)
        c, s = math.cos(angle) * scale, math.sin(angle) * scale
        xyz[:, 0] = x*c - y*s
        xyz[:, 1] = x*s + y*c
    if scale != 1.:
        xyz[:, 2] = (xyz[:, 2] - center[2]) * scale
    for axis in range(3):
        if jitter:
            xyz[:, axis] += shift[axis] + jitter * _normal(ids, seed, axis+1)
        elif shift[axis]:
            xyz[:, axis] += shift[axis]
        if (axis < 2 and horizontal) or (axis == 2 and scale != 1.):
            xyz[:, axis] += center[axis]


def transform(block, params, keep_ids=()) -> dict:
    """Return detached columns in retained input order. No cross-block state.

    keep_ids protects rows from dropout only. Those points receive the same
    geometry and independent noise they would receive in any other block.
    """
    xyz, labels, ids, source = _columns(block)
    try:
        if params["schema"] != 1:
            raise ValueError("不支持此增强方案版本。")
        center, axes = _frame(params["center"], params["axes"])
        yaw = _number(params["yaw_deg"], "旋转角度", -180, 180)
        scale = _number(params["scale"], "缩放倍数", .7, 1.3)
        shift = _array(params["shift"], (3,), "平移向量")
        if np.any(np.abs(shift) > 10):
            raise ValueError("各轴平移量须在 ±10 以内。")
        mirror = _mirror(params["mirror"])
        jitter = _number(params["jitter"], "抖动标准差", 0, 1)
        dropout = _number(params["dropout"], "随机删点率", 0, .9)
        seed = _integer(params["point_seed"], "副本种子", 0, (1 << 64)-1)
    except (KeyError, TypeError) as exc:
        raise ValueError("增强方案参数不完整。") from exc

    keep = _uniform(ids, seed, 0) >= dropout if dropout else np.ones(ids.size, bool)
    for point_id in keep_ids:
        keep |= ids == _integer(point_id, "保留点号", 1, _UINT32_MAX)
    xyz, ids = xyz[keep], ids[keep]
    if ids.size:
        try:
            with np.errstate(over="raise", invalid="raise"):
                _geometry(xyz, ids, center, axes, yaw, scale, shift, mirror, jitter, seed)
        except FloatingPointError as exc:
            raise ValueError("增强后坐标溢出，请检查坐标范围与增强参数。") from exc
    return dict(xyz=xyz, point_id=ids, class_id=labels[keep], intensity=source[keep])
