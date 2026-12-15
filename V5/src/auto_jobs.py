"""Disk-backed proposal batches. No writes to the point cloud or labels."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import time
import uuid

import numpy as np

from .denoise import check_stop, detect_noise, without_ids
from .review import core_mask, make_scope, now
from .annotations import LABEL_NAMES

PRIMARY = (1, 4, 5)
FACILITIES = (*PRIMARY, 2, 3, 6, 7)
NAMES = {0:"疑似噪点", **{k:LABEL_NAMES[k] for k in FACILITIES}}
NOTES = {0:"noise_note", 1:"pipe_note", 2:"bracket_note", 3:"cabinet_note",
         4:"lining_note", 5:"rail_note", 6:"sleeper_note", 7:"bed_note"}
RANGES = ("本段全宽","当前壁带","连续五段","整份点云")


def plan(cloud, interval, area):
    """Explicit atomic scopes, never moving the tail backwards to fill a tile."""
    lo,hi=map(float,cloud.s_range)
    a,b=map(float,interval)
    if area not in RANGES or not lo<=a<b<=hi:
        raise ValueError("请先定位到有原始点的有效区段。")
    if area=="整份点云":
        a,b=lo,hi
    elif area=="连续五段":
        b=min(hi,a+5*min(.4,b-a))
    if area=="连续五段":
        step=min(.4,interval[1]-interval[0])
    else:
        step=.4
    count=max(1,math.ceil((b-a)/step-1e-9))
    if count>30000:
        raise ValueError("跨度过长，请按较短范围分批处理。")
    if area in RANGES[:2] and b-a<=.8+1.e-9:
        count=1
    if area in RANGES[:2] and count>1:
        step=(b-a)/count
    edges=[a+i*step for i in range(count)]+[b]
    return list(zip(edges,edges[1:]))


def detect(part, categories, width, cancelled=None):
    """One result per original point. Withhold ambiguous intersections for review."""
    result={}
    details={}
    wall = 2 in categories or 3 in categories
    floor = 6 in categories or 7 in categories
    if 1 in categories or wall:
        from .pipe_facilities import detect_pipes
        pipes,stats=detect_pipes(part,width,cancelled)
        details.update(stats)
        if 1 in categories:
            result[1]=pipes
    if 4 in categories or 5 in categories or wall or floor:
        from .profile_facilities import detect_profile
        lining,rails,stats=detect_profile(part,width,cancelled)
        if 4 in categories:
            result[4]=lining
        if 5 in categories:
            result[5]=rails
        details.update(stats)
    if wall:
        from .wall_facilities import detect_wall
        brackets,cabinets,info=detect_wall(part,width,stats,pipes,lining,cancelled)
        details.update(info)
        if 2 in categories:
            result[2]=brackets
        if 3 in categories:
            result[3]=cabinets
    if floor:
        from .bed_facilities import detect_bed
        sleepers,bed,info=detect_bed(part,width,stats,rails,lining,cancelled)
        details.update(info)
        if 6 in categories:
            result[6]=sleepers
        if 7 in categories:
            result[7]=bed
    hits=np.zeros(len(part["id"]),np.uint8)
    for mask in result.values():
        if mask.dtype!=np.bool_ or mask.shape!=hits.shape:
            raise ValueError("自动预标输出点序不匹配。")
        hits+=mask
    multi=hits>1
    details["ambiguous"]=int((multi & part.get("_target",True)).sum())
    if multi.any():
        for k in result:
            result[k]=result[k]&~multi
    check_stop(cancelled)
    return {k:result[k] for k in categories},details


class _Neighbourhood:
    """Share closed reads across consecutive tiles, assigning each boundary once.

    Every central row is retained. A small reproducible sample on either side
    provides longitudinal support even when reviewing a single narrow wall crop.
    """
    def __init__(self,cloud,spans,excluded,cancelled,*,historic_wall=False):
        self.cloud,self.spans,self.excluded,self.cancelled=cloud,spans,excluded,cancelled
        self.cache={}
        self.historic_wall=historic_wall
        self.width=cloud.alignment.get("quality",{}).get("median_section_width") or 5.

    def _section(self,a,b):
        # Identical interval and exclusion identity are mandatory. This path
        # supplies the same half-open, full-resolution rows as _read().
        bank=getattr(self.cloud,"_viewer_sections",None)
        p=bank.lookup(a,b,self.excluded) if bank is not None else None
        cached=p is not None
        if not cached:
            p=self.cloud.section(a,b)
        # Keep the aligned rows only. Copy the strided point IDs so that cached
        # neighbour tiles do not retain the full raw XYZ/intensity record block.
        if not self.historic_wall:
            p=dict(s=p["s"],u=p["u"],h=p["h"],id=np.ascontiguousarray(p["id"]))
        return p if cached else without_ids(p,self.excluded)

    def _read(self,j):
        check_stop(self.cancelled)
        if j not in self.cache:
            a,b=self.spans[j]
            p=self._section(a,b)
            if b<self.cloud.s_range[1] and np.any(p["s"]==b):
                take=p["s"]<b
                p={k:v[take] for k,v in p.items()}
            self.cache[j]=p
        return self.cache[j]

    def _side(self,index,direction):
        lo,hi=self.cloud.s_range
        edge=self.spans[index][int(direction>0)]
        limit=np.clip(edge+direction*.14*self.width,lo,hi)
        pieces=[]
        j=index+direction
        while direction*(limit-edge)>0:
            if 0<=j<len(self.spans):
                p=self._read(j)
                end=self.spans[j][int(direction>0)]
            else:
                check_stop(self.cancelled)
                end=limit
                p=self._section(min(edge,end),max(edge,end))
            s=p["s"]
            keep=((s>=edge)&((s<=limit) if limit==hi else (s<limit))
                  if direction>0 else (s>=limit)&(s<edge))
            if keep.any():
                pieces.append((p,np.flatnonzero(keep)))
            edge=end
            j+=direction
        if not pieces:
            return []
        # Use a permutation of the 32-bit source ID. Sampling by read position
        # changes when the identical interval is run alone vs. inside a batch.
        # Retain the lowest keys and present them in a canonical order.
        keys=np.concatenate([p["id"][idx] for p,idx in pieces]).astype(np.uint32,copy=False)
        keys ^= keys >> 16
        keys *= np.uint32(0x7feb352d)
        keys ^= keys >> 15
        keys *= np.uint32(0x846ca68b)
        keys ^= keys >> 16
        if len(keys)>40000:
            cutoff=np.partition(keys,39999)[39999]
            offsets=np.cumsum([0]+[len(ids) for _,ids in pieces])
            pieces=[(p,ids[keys[start:end]<=cutoff])
                    for (p,ids),start,end in zip(pieces,offsets,offsets[1:])]
        fields={k:np.concatenate([p[k][ids] for p,ids in pieces]) for k in pieces[0][0]}
        return [(fields,np.argsort(fields["id"]))]

    def read(self,index):
        a,b=self.spans[index]
        for j in list(self.cache):
            if self.spans[j][1]<=a-.14*self.width:
                del self.cache[j]
        center=self._read(index)
        n=len(center["id"])
        if n<2:
            return dict(center,_core=np.ones(n,dtype=bool))
        pieces=self._side(index,-1)+self._side(index,1)
        part={k:np.concatenate([v]+[p[k][ids] for p,ids in pieces])
              for k,v in center.items()} if pieces else dict(center)
        part["_core"]=np.arange(len(part["id"]))<n
        return part


def _tile(cloud, scope, categories, config, excluded, cancelled, context=None, index=0):
    a,b=scope["interval"]
    width=cloud.alignment.get("quality",{}).get("median_section_width")
    # Wall crops must still use the full profile for fitting and the complete
    # neighborhood for outlier tests. Only target rows may leave this function.
    pad=0.
    if config:
        pad=(.08*(width or 5.)/5. if config.method=="statistical" else config.radius*1.1)
        if pad>max(.5,(width or 5.)*.12):
            raise ValueError("搜索半径相对于隧道过大，请缩小半径。")
    if context is not None and not config:
        part=context.read(index)
    else:
        part=cloud.section(max(a-pad,cloud.s_range[0]),min(b+pad,cloud.s_range[1]))
        part=without_ids(part,excluded)
    check_stop(cancelled)
    allowed=core_mask(scope,part,cloud)
    if config:
        noise,details=detect_noise(part,config,allowed,cancelled)
        result={0:noise}
    else:
        part["_target"]=allowed
        result,details=detect(part,categories,width,cancelled)
        details["context_points"]=int(len(allowed)-part.get("_core",allowed).sum())
        for k in categories:
            if not (result[k]&allowed).any() and result[k].any():
                details[NOTES[k]]=f"仅在邻域检出{NAMES[k]}，当前范围无候选。请抽查遮挡和区段边缘。"
        if 1 in categories:
            selected=result[1]&allowed
            left=int((selected&(part["u"]>=0)).sum())
            right=int(selected.sum())-left
            details["pipe_points_by_side"]=dict(left=left,right=right)
            details["pipe_note"]=(f"左壁 {left:,} 点，右壁 {right:,} 点。复核接头和支架交界。"
                                  if left+right else "当前范围内未确认连续管体，建议检查遮挡或手工圈选。")
    details["target_points"]=int(allowed.sum())
    return {k:np.sort(part["id"][result[k]&allowed].astype("<u4",copy=False))
            for k in categories},details


def _encode(data):
    return json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True,
                      default=lambda x:x.item()).encode("utf-8")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def run_batch(cloud, project, interval, area, categories, *, config=None, mode="section",
              region=None, excluded=None, progress=None, cancelled=None):
    """Commit one complete batch with verified per-row attachments, all or nothing."""
    if cloud.is_preview:
        raise ValueError("请等待完整点云。")
    categories=tuple(categories)
    if config is not None:
        if categories!=(0,):
            raise ValueError("去噪与设施预标请分开运行。")
    elif not categories or len(set(categories))!=len(categories) or any(type(c) is not int or c not in FACILITIES for c in categories):
        raise ValueError("请选择有效的自动标注类别。")
    elif cloud.alignment.get("status")!="fitted":
        raise ValueError("当前文件的隧道方向拟合依据不足，请使用手动标注。")
    if area!="当前壁带":
        mode,region="section",None
    if excluded is not None:
        excluded=np.asarray(excluded)
        if excluded.ndim!=1 or (len(excluded) and (excluded.dtype.kind not in "iu" or
                excluded[0]<1 or excluded[-1]>cloud.count or np.any(excluded[1:]<=excluded[:-1]))):
            raise ValueError("去噪记录需要已排序且唯一的原点号。")
        excluded=np.ascontiguousarray(excluded,dtype="<u4")
    spans=plan(cloud,interval,area)
    parent=Path(project)/"proposals"/cloud.fingerprint
    parent.mkdir(parents=True,exist_ok=True)
    token=uuid.uuid4().hex
    data=dict(version=1,method="V3.2",id=token,source=cloud.fingerprint,count=cloud.count,alignment=cloud.alignment_hash,
              started=now(),categories=categories,area=area,mode=mode,
              filter=config.options() if config else None,rows=[],
              hidden_sha256=_sha(excluded) if excluded is not None and len(excluded) else "")
    start=time.monotonic()
    with tempfile.TemporaryDirectory(dir=parent,prefix=".stage-") as tmp:
        folder=Path(tmp)/token
        folder.mkdir()
        context=None if config else _Neighbourhood(cloud,spans,excluded,cancelled,historic_wall=mode=="example")
        for j,bounds in enumerate(spans):
            check_stop(cancelled)
            if progress:
                progress(j/len(spans),f"处理第 {j+1}/{len(spans)} 段 · s {bounds[0]:.3f} – {bounds[1]:.3f}")
            scope=make_scope(cloud,bounds,mode,region)
            output,stats=_tile(cloud,scope,categories,config,excluded,cancelled,context,j)
            for kind,ids in output.items():
                check_stop(cancelled)
                i=len(data["rows"])
                if len(ids) and (ids[0]<1 or ids[-1]>cloud.count or np.any(ids[1:]<=ids[:-1])):
                    raise ValueError("分段原点号无效。")
                if len(ids):
                    ids.tofile(folder/f"{i}.ids")
                data["rows"].append(dict(index=i,category=kind,scope=scope,details=stats,
                                         count=len(ids),sha256=_sha(ids)))
        data.update(finished=now(),seconds=round(time.monotonic()-start,3))
        raw=_encode(data)
        (folder/"batch.json").write_bytes(raw)
        (folder/"batch.sha256").write_text(_sha(raw),encoding="ascii")
        check_stop(cancelled)
        folder.rename(parent/token)
    return parent/token


def batches(project,cloud):
    root=Path(project)/"proposals"/cloud.fingerprint
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir() if re.fullmatch("[0-9a-f]{32}",p.name)
                   and (p/"batch.json").is_file()),key=lambda p:p.stat().st_mtime_ns,reverse=True)


def read_batch(folder,cloud):
    raw=(folder/"batch.json").read_bytes()
    if _sha(raw)!=(folder/"batch.sha256").read_text(encoding="ascii"):
        raise ValueError("预标清单校验失败，请重新计算。")
    data=json.loads(raw)
    if (data["version"]!=1 or data["id"]!=folder.name or data["source"]!=cloud.fingerprint
            or data["count"]!=cloud.count or data["alignment"]!=cloud.alignment_hash):
        raise ValueError("预标来源或断面模型发生变化，请重新计算。")
    for i,row in enumerate(data["rows"]):
        if (row["index"]!=i or row["category"] not in NAMES or row["scope"]["alignment"]!=cloud.alignment_hash
                or not 0<=row["count"]<=cloud.count):
            raise ValueError("预标记录异常。")
    return data


def read_ids(folder,row,count):
    raw=(folder/f"{row['index']}.ids").read_bytes() if row["count"] else b""
    if len(raw)!=4*row["count"] or _sha(raw)!=row["sha256"]:
        raise ValueError("预标点号附件不完整，请重新生成。")
    ids=np.frombuffer(raw,"<u4")
    if ids.size and (ids[0]<1 or ids[-1]>count or np.any(ids[1:]<=ids[:-1])):
        raise ValueError("预标点号越界或重复。")
    return ids
