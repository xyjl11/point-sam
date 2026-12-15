"""Non-destructive PCL-style distance and count outlier tests, in original XYZ."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math

import numpy as np


def check_stop(cancelled):
    if cancelled and cancelled():
        raise InterruptedError("操作已取消，原始点云和标签未改变。")


@dataclass(frozen=True)
class Filter:
    method: str = "statistical"
    k: int = 12
    sigma: float = 2.5
    radius: float = .03
    minimum: int = 3

    def __post_init__(self):
        if self.method not in ("statistical","radius"):
            raise ValueError("未知去噪算法。")
        for x in (self.k,self.minimum):
            if type(x) is not int or not 1 <= x <= 128:
                raise ValueError("近邻数须为 1 到 128 的整数。")
        if not (0 < self.sigma <= 20 and math.isfinite(self.radius) and 0 < self.radius <= 1.e6):
            raise ValueError("标准差倍数须大于 0 且不超过 20，搜索半径须为有效正数。")

    def options(self):
        return asdict(self)


def detect_noise(part, config, target=None, cancelled=None):
    """Exclude the query point itself, retaining independent duplicate returns.

    All rows, including neighboring context, are candidates for neighbor searches.
    Statistics are computed over the target only. One tree per tile, bounded KNN
    scratch space and cancellation between queries.
    """
    check_stop(cancelled)
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise ValueError("去噪需要 SciPy。请用 codex Python 安装 scipy，仍可手工标注。") from exc
    xyz = np.column_stack([part[k] for k in ("x","y","z")]).astype(np.float64,copy=False)
    n = len(xyz)
    if target is None:
        target = np.ones(n, bool)
    if target.dtype != np.bool_ or target.shape != (n,) or not np.isfinite(xyz).all():
        raise ValueError("去噪选区和原始坐标不匹配。")
    ids = np.flatnonzero(target)
    noise = np.zeros(n,bool)
    statistical = config.method == "statistical"
    neighbors = config.k if statistical else config.minimum
    if n <= neighbors or not len(ids) or (statistical and len(ids)<2):
        return noise, dict(noise_note="邻域点数不足，已保留原点。")
    tree = cKDTree(xyz,leafsize=24,balanced_tree=False)
    check_stop(cancelled)
    mean_dist = np.empty(len(ids)) if statistical else None
    block = min(65536,1_000_000//(neighbors+1))
    for start in range(0,len(ids),block):
        check_stop(cancelled)
        rows=ids[start:start+block]
        # Rank one is the zero distance to self (ties with duplicates harmless).
        if statistical:
            dist,_=tree.query(xyz[rows],k=neighbors+1,workers=4)
            mean_dist[start:start+len(rows)]=dist[:,1:].mean(axis=1)
        else:
            dist,_=tree.query(xyz[rows],k=[neighbors+1],workers=4)
            noise[rows]=dist[:,0] > config.radius
    check_stop(cancelled)
    info=dict(samples=len(ids),context=n-len(ids))
    if statistical:
        mu=float(mean_dist.mean())
        sd=float(mean_dist.std(ddof=1))
        limit=mu+config.sigma*sd
        noise[ids]=mean_dist>limit
        info.update(mean=mu,std=sd,threshold=limit,
                    noise_note=f"统计去噪 · {config.k} 近邻的平均距离阈值 {limit:.5g}")
    else:
        info.update(noise_note=f"半径去噪 · 半径 {config.radius:g} 内其他点少于 {config.minimum} 个")
    return noise,info


def without_ids(part, excluded):
    if excluded is None or not len(excluded):
        return part
    take=~subset(excluded,part["id"])
    return part if take.all() else {k:v[take] for k,v in part.items()}


def subset(ordered, ids):
    """Membership in a sorted immutable original-ID array, with bounded storage."""
    if ordered is None or not len(ordered):
        return np.zeros(np.shape(ids),bool)
    at=np.searchsorted(ordered,ids)
    return ordered[np.minimum(at,len(ordered)-1)]==ids
