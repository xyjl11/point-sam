"""Build training samples from signed cloud sections, independent of the editor.

A reviewed task approves specific original point IDs. Other points may remain
as unlabelled context but never inherit labels from pixels or nearby points.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import tempfile
import uuid

import numpy as np

from .alignment import frame_at
from .annotations import LABEL_NAMES, SaveConflict
from .auto_jobs import plan as tile_plan
from .augment_transform import Settings, plan, transform
from .augment_writer import write_sample
from .denoise import subset
from .point_cache import _signature
from .review import ReviewStore

CURRENT, APPROVED, NEXT_FIVE, WHOLE = RANGES = ("当前区段", "全部已审区段", "连续五段", "整份点云")
REVIEWED, SAVED, GEOMETRY = POLICIES = ("仅已通过", "全部已保存", "纯点云（无标签）")
BLOCK = 131072
PREVIEW = 60000
SKIP = 255
MANIFEST = "样本清单.json"


@dataclass(frozen=True)
class Source:
    cloud: object
    path: Path
    project: Path
    interval: tuple[float, float]
    generation: str | None


@dataclass(frozen=True)
class Options:
    settings: Settings = Settings()
    scope: str = CURRENT
    policy: str = REVIEWED
    context: bool = True
    copies: int = 2
    original: bool = True
    pts: bool = False

    def __post_init__(self):
        if self.scope not in RANGES or self.policy not in POLICIES:
            raise ValueError("请选择有效的范围及标签来源。")
        if type(self.copies) is not int or not 1 <= self.copies <= 20:
            raise ValueError("每段的增强份数应为 1 到 20 的整数。")
        if any(type(x) is not bool for x in (self.context,self.original,self.pts)):
            raise ValueError("请检查导出选项。")
        if self.policy==GEOMETRY and not self.context:
            raise ValueError("纯点云模式需保留无标签点。")
        s=self.settings
        if not any((s.yaw,s.scale,s.shift,s.jitter,s.dropout)):
            if not s.mirror:
                raise ValueError("请至少启用一项增强，或选择预设。")
            if self.copies>1:
                raise ValueError("仅镜像会生成相同副本，请设为 1 份或增加随机变换。")

    @property
    def selection(self):
        return self.scope,self.policy,self.context


def _check(cancelled):
    if cancelled and cancelled():
        raise InterruptedError("已取消数据增强。")


def _spans(source, store, scope):
    cloud=source.cloud
    if scope!=APPROVED:
        return tile_plan(cloud,source.interval,"本段全宽" if scope==CURRENT else scope)
    # Shared tasks (e.g. pipe and rail in one section) must not duplicate rows.
    ranges=sorted(set(tuple(t["scope"]["interval"]) for t in store.tasks
                      if t["status"]=="通过" and t["points"]["count"]))
    if not ranges:
        raise ValueError("尚无已通过且含标注点的任务。请选择当前区段或其他范围。")
    out=[]
    for a,b in ranges:
        if not cloud.s_range[0]<=a<b<=cloud.s_range[1]:
            raise ValueError("审核范围已超出点云，请先核对坐标。")
        if out:
            a=max(a,out[-1][1])
        if b>a:
            out.extend(tile_plan(cloud,(a,b),"本段全宽"))
    return out


def _verify_cloud(source):
    cloud=source.cloud
    if cloud.is_preview or _signature(Path(source.path).resolve())!=cloud._raw.signature:
        raise ValueError("点云未就绪或源文件已更改，请重新打开原始 PTS。")


class _Reader:
    """Worker-owned saved ledger. Never bind it to the live editor's cloud."""
    def __init__(self,source,options,cancelled):
        _check(cancelled)
        _verify_cloud(source)
        self.source,self.options,self.cancelled=source,options,cancelled
        c=source.cloud
        s=self.store=ReviewStore(source.project,c.fingerprint,c.count)
        _check(cancelled)
        if s.generation!=source.generation:
            raise SaveConflict("工程已另行保存，请重新打开数据增强。")
        if s.book.get("alignment") not in (None,c.alignment_hash) or any(
                t["scope"]["alignment"]!=c.alignment_hash for t in s.tasks if t["status"]=="通过"):
            raise ValueError("已保存的审核坐标与当前点云不一致，请先核对任务并保存。")
        self.spans=_spans(source,s,options.scope)
        self.reviewed=[t["scope"]["interval"] for t in s.tasks if t["status"]=="通过" and t["points"]["count"]]
        if options.policy==REVIEWED and not self.reviewed:
            raise _empty(REVIEWED)
        if options.policy==SAVED and not s.generation:
            raise _empty(SAVED)
        ref=s.book.get("noise")
        self.noise=s.ids(ref) if ref else None
        if self.noise is not None and s.get(self.noise).any():
            raise ValueError("隐藏点与正式标签有冲突，请先还原去噪检查。")
        self.doubts=None
        if options.policy!=GEOMETRY:
            refs=[s.ids(t["doubt"]) for t in s.tasks if t.get("doubt")]
            if refs:
                self.doubts=np.unique(np.concatenate(refs))

    def verify(self):
        _check(self.cancelled)
        _verify_cloud(self.source)
        self.store.assert_current_generation()

    def read(self,span):
        """One verified section, with one byte of inclusion/class state per row."""
        self.verify()
        cloud=self.source.cloud
        a,b=span
        if self.options.policy==REVIEWED and not any(lo<b and hi>a for lo,hi in self.reviewed):
            return None
        part=cloud.section(a,b,cancelled=self.cancelled)
        n=len(part["id"])
        labels=np.empty(n,np.uint8)
        counts=np.zeros(8,np.int64)
        anchors={}
        for st in range(0,n,BLOCK):
            _check(self.cancelled)
            sl=slice(st,st+BLOCK)
            ids=part["id"][sl]
            if self.options.policy==GEOMETRY:
                y=np.zeros(len(ids),np.uint8)
            else:
                y=self.store.get(ids)
                if self.options.policy==REVIEWED:
                    y[~self.store.locked(ids)]=0
                if self.doubts is not None:
                    y[subset(self.doubts,ids)]=0
            if not self.options.context:
                y[y==0]=SKIP
            if b<cloud.s_range[1]:
                y[part["s"][sl]>=b]=SKIP
            if self.noise is not None:
                y[subset(self.noise,ids)]=SKIP
            labels[sl]=y
            local=np.bincount(y,minlength=8)[:8]
            counts+=local
            for label in np.flatnonzero(local):
                if label not in anchors:
                    anchors[int(label)]=st+int(np.argmax(y==label))
        if not counts.sum() or (self.options.policy!=GEOMETRY and not counts[1:].any()):
            return None
        center,t,left,_=frame_at(cloud.alignment,(a+b)/2)
        along=np.array([t[0],t[1],0.])
        axes=np.array([along/np.linalg.norm(along),left,[0.,0.,1.]])
        key=f"{cloud.fingerprint}/{cloud.alignment_hash}/{float(a).hex()}/{float(b).hex()}"
        group=hashlib.sha256(key.encode("ascii")).hexdigest()
        # One point of every present class survives even very aggressive dropout.
        protect=tuple(int(part["id"][i]) for k,i in anchors.items() if k or not counts[1:].any())
        info=Region(group,tuple(map(float,span)),center,axes,counts.tolist(),protect)
        return _Rows(info,part,labels,tuple(anchors.values()))


@dataclass(frozen=True)
class Region:
    group: str
    interval: tuple
    center: np.ndarray
    axes: np.ndarray
    counts: list
    keep: tuple

    def parameters(self,options,index):
        return plan(options.settings,self.group,index,self.center,self.axes)


@dataclass
class _Rows:
    info: Region
    part: dict
    labels: np.ndarray
    anchors: tuple

    def take(self,idx):
        xyz=np.column_stack([self.part[k][idx] for k in ("x","y","z")])
        return dict(xyz=xyz,point_id=self.part["id"][idx],intensity=self.part["intensity"][idx],
                    class_id=self.labels[idx])

    def sample(self):
        step=max(1,math.ceil(sum(self.info.counts)/(PREVIEW-len(self.anchors))))
        idx=[np.asarray(self.anchors,dtype=np.intp)]
        offset=0
        for st in range(0,len(self.labels),BLOCK):
            keep=np.flatnonzero(self.labels[st:st+BLOCK]!=SKIP)
            idx.append(st+keep[(-offset)%step::step])
            offset+=len(keep)
        return self.take(np.unique(np.concatenate(idx)))

    def blocks(self,params,cancelled,notify):
        n=len(self.labels)
        for st in range(0,n,BLOCK):
            _check(cancelled)
            y=self.labels[st:st+BLOCK]
            idx=st+np.flatnonzero(y!=SKIP)
            if len(idx):
                block=self.take(idx)
                yield block if params is None else transform(block,params,self.info.keep)
            notify(min(1.,(st+BLOCK)/n))


@dataclass
class Preview:
    info: Region
    selection: tuple
    before: dict
    span_count: int
    position: int

    def view(self,options,index=1):
        if options.selection!=self.selection or not 1<=index<=options.copies:
            raise ValueError("范围或副本已变化，请更新预览。")
        params=self.info.parameters(options,index)
        return transform(self.before,params,self.info.keep),params


def _empty(policy):
    if policy==GEOMETRY:
        return ValueError("范围内没有可用点，请更换区段。")
    return ValueError("范围内没有符合条件的标签。可切换到全部已审区段、全部已保存或纯点云。")


def preview(source, options, *, cancelled=None, progress=None):
    reader=_Reader(source,options,cancelled)
    for pos,span in enumerate(reader.spans,1):
        if progress:
            progress((pos-1)/len(reader.spans),f"检查预览区段  {pos} / {len(reader.spans)}")
        rows=reader.read(span)
        if rows is not None:
            sample=rows.sample()
            reader.verify()
            return Preview(rows.info,options.selection,sample,len(reader.spans),pos)
    raise _empty(options.policy)


def export_dataset(source, options, destination, *, cancelled=None, progress=None):
    """Publish only complete samples. A cancelled or failed batch never becomes visible."""
    reader=_Reader(source,options,cancelled)
    cloud,store=source.cloud,reader.store
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    now=datetime.now().astimezone()
    name=f"{Path(source.path).stem[:30]}_{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
    out=destination/name
    samples,skipped=[],[]
    total=len(reader.spans)
    indices=range(0 if options.original else 1,options.copies+1)
    report=dict(schema=1,software="V5.0",created=now.isoformat(timespec="seconds"),
                purpose="train",split_group=cloud.fingerprint,source_sha256=cloud.fingerprint,
                source_file=Path(source.path).name,source_count=int(cloud.count),
                alignment_sha256=cloud.alignment_hash,generation=store.generation,
                labels_sha256=(store._loaded_meta or {}).get("payload_sha256"),
                review_sha256=(store._loaded_meta or {}).get("review_sha256"),
                excluded=store.book.get("noise"),classes=dict(enumerate(LABEL_NAMES)),
                ignore_class=0,options=asdict(options),samples=samples,skipped=skipped,
                coordinates="原始 XYZ 坐标系，单位与源文件一致。镜像和缩放围绕区段中点处的隧道中心。",
                split_note="仅用于训练。先按源扫描或物理区段隔离训练集和验证集，同一来源的所有副本必须同组。")
    with tempfile.TemporaryDirectory(dir=destination,prefix=".augment-") as tmp:
        stage=Path(tmp)/"samples"
        stage.mkdir()
        for j,span in enumerate(reader.spans):
            if progress:
                progress(j/total,f"核验区段  {j+1} / {total}")
            rows=reader.read(span)
            if rows is None:
                skipped.append(dict(interval=span,reason="没有符合范围和标签来源的点"))
                continue
            info=rows.info
            for pos,index in enumerate(indices):
                _check(cancelled)
                def notify(f):
                    if progress:
                        desc=f"增强 {index} / {options.copies}" if index else "原样本"
                        progress((j+(pos+.85*f)/len(indices))/total,
                                 f"区段 {j+1} / {total}   ·   {desc}   ·   {f:.0%}")
                notify(0)
                params=info.parameters(options,index) if index else None
                path=stage/f"s{j+1:05}_{index:02}.npz"
                result=write_sample(path,rows.blocks(params,cancelled,notify),pts=options.pts,cancelled=cancelled)
                samples.append(dict(name=path.name,index=index,group=info.group,interval=info.interval,
                                    center=info.center.tolist(),axes=info.axes.tolist(),params=params,
                                    retained_ids=info.keep,source_counts=info.counts,**result))
            del rows
        if not samples:
            raise _empty(options.policy)
        report["sample_count"]=len(samples)
        report["point_count"]=sum(x["count"] for x in samples)
        (stage/MANIFEST).write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),"utf8")
        reader.verify()
        if store.generation:
            store.check_current()
        _check(cancelled)
        stage.rename(out)
    return out
