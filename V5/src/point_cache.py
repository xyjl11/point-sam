"""Read the PTS once and address full-resolution points by local longitudinal section."""

from __future__ import annotations

import hashlib
import ctypes
import functools
import io
import json
import math
import os
import re
import shutil
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np
from .alignment import fit_alignment, frame_at, project, s_bounds_for_bbox
from .section_native import section_kernel


_VERSION = 3
_BUCKET = 1.0  # native coordinate units
_CHUNK = 4 << 20
_SAMPLE = 64 << 10
_OVERVIEW_LIMIT = 420_000
_DT = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
                ("intensity", "<i4"), ("id", "<u4")])
_IMIN, _IMAX = -(2**31), 2**31 - 1
_PAGE = 4096
_INDEX_VERSION = 3
_STREAM_LIMIT = 8_000_000


def _digest(data):
    canonical = json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _write_metadata(path, payload):
    payload["metadata_sha256"] = _digest(payload)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")


def _read_metadata(path):
    payload = json.loads(path.read_text("utf-8"))
    if not isinstance(payload, dict) or payload.pop("metadata_sha256", None) != _digest(payload):
        raise ValueError("索引元数据校验失败")
    return payload


class _PageDigests:
    """Hash the bytes emitted by the source parser, before any cache readback."""
    def __init__(self):
        self.values = []
        self.pending = hashlib.sha256()
        self.remaining = _PAGE * _DT.itemsize

    def append(self, data):
        while len(data):
            n = min(len(data), self.remaining)
            self.pending.update(data[:n])
            data = data[n:]
            self.remaining -= n
            if not self.remaining:
                self.values.append(self.pending.hexdigest())
                self.pending = hashlib.sha256()
                self.remaining = _PAGE * _DT.itemsize

    def finish(self):
        return self.values + ([self.pending.hexdigest()] if self.remaining < _PAGE * _DT.itemsize else [])


def _station_axis(source):
    stations = {}
    for file in source.parent.glob("*.txt"):
        match = re.search(r"(?:setup|设置)\s*[-_ ]*(\d+)\s*$", file.stem, re.I)
        if not match:
            continue
        number = int(match[1])
        if number in stations:
            raise ValueError(f"站号 {number} 匹配多个位姿文件，请检查位姿来源")
        value = re.search(r"\bposition\s*=\s*\[([^\]]+)\]", file.read_text("utf-8-sig"))
        try:
            xyz = [float(x.strip()) for x in value[1].split(",")] if value else []
            if len(xyz) != 3 or not all(map(math.isfinite,xyz)):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"{file.name} 的 position 无效") from exc
        stations[number] = xyz
    if len(stations) < 2:
        return None
    ordered = sorted(stations)
    a, b = np.array(stations[ordered[0]]), np.array(stations[ordered[-1]])
    d = b[:2]-a[:2]; norm = np.hypot(*d)
    if norm <= 1e-10:
        raise ValueError("首末站平面位置重合")
    return {"direction":(d/norm).tolist(),"origin":a[:2].tolist(),
            "method":f"站位 {ordered[0]:03} → {ordered[-1]:03}",
            "stations":[stations[k] for k in ordered],"station_numbers":ordered}


@functools.lru_cache(maxsize=1)
def _fast_parser():
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None
    try:
        # Only load the shipped library from this module's absolute directory.
        dll = ctypes.CDLL(str(Path(__file__).resolve().with_name("pts_fast_x64.dll")))
        proc = dll.parse_xyz3
        proc.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t)
        proc.restype = ctypes.c_int
        return proc
    except (OSError, AttributeError):
        return None


def _axis(source):
    poses = []
    for idx in ("001", "004"):
        files = sorted(source.parent.glob(f"*Setup {idx}.txt"))
        if len(files) > 1:
            raise ValueError(f"Setup {idx} 匹配多个位姿文件，无法确定方向")
        if not files:
            poses.append(None)
            continue
        match = re.search(r"\bposition\s*=\s*\[([^\]]+)\]", files[0].read_text("utf-8-sig"))
        try:
            xyz = [float(v.strip()) for v in match[1].split(",")] if match else []
            if len(xyz) != 3 or not all(map(math.isfinite, xyz)):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"{files[0].name} 的 position 无效") from exc
        poses.append(xyz[:2])
    if None in poses:
        return {"origin": [0.0, 0.0], "direction": [1.0, 0.0],
                "method": "X 轴（缺少首末站位姿）"}
    (x0, y0), (x1, y1) = poses
    norm = math.hypot(x1 - x0, y1 - y0)
    if not np.isfinite(norm) or norm <= 1e-10:
        raise ValueError("首末站平面位置重合或无效，无法定义沿程方向")
    return {"origin": [x0, y0], "direction": [(x1 - x0)/norm, (y1 - y0)/norm],
            "method": "Setup 001 → Setup 004"}


def _signature(source):
    st = source.stat()
    h = hashlib.sha256()
    with source.open("rb") as f:
        for start in sorted(set((0, max(0, (st.st_size - _SAMPLE)//2),
                                 max(0, st.st_size - _SAMPLE)))):
            f.seek(start)
            h.update(f.read(_SAMPLE))
    return {"path": os.path.normcase(str(source)), "size": st.st_size,
            "mtime_ns": st.st_mtime_ns, "file_id": st.st_ino, "sample_sha256": h.hexdigest()}


def _coord(x, y, axis, transverse=False):
    x0, y0 = axis["origin"]
    dx, dy = axis["direction"]
    if transverse:
        dx, dy = -dy, dx
    return (x - x0) * dx + (y - y0) * dy


def _problem(source, physical_line, detail):
    return ValueError(f"{source.name} 第 {physical_line} 行：{detail}")


def _parse_block(blob, physical_line, source, n=None):
    if n is None:
        n = blob.count(b"\n") + (0 if blob.endswith(b"\n") else 1)
    fast = _fast_parser()
    if fast is not None:
        arr = np.empty((n,4), np.float64)
        if fast(blob,len(blob),arr.ctypes.data,n):
            return arr
    try:
        # loadtxt checks the number of fields on each line, unlike fromstring.
        a = np.loadtxt(io.BytesIO(blob), dtype=np.float64, ndmin=2, comments=None)
        if a.shape != (n, 4):
            raise ValueError("行数或列数不符")
    except ValueError as exc:
        for offset, line in enumerate(blob.split(b"\n")[:n]):
            tokens = line.split()
            if len(tokens) != 4:
                raise _problem(source, physical_line + offset, f"预期四列，实际 {len(tokens)} 列") from exc
            try:
                list(map(float, tokens))
            except ValueError:
                raise _problem(source, physical_line + offset, "含非数值字段") from exc
            # Reject exotic tokens that Python accepts but this parser does not.
            if any(b"_" in t for t in tokens):
                raise _problem(source, physical_line + offset, "含不支持的数字格式") from exc
        raise _problem(source, physical_line, f"该数据块不能解析（{exc}）") from exc
    valid = np.isfinite(a).all(axis=1)
    if not valid.all():
        raise _problem(source, physical_line + int(np.flatnonzero(~valid)[0]), "坐标或第四列不是有限数")
    values = a[:, 3]
    valid = (values >= _IMIN) & (values <= _IMAX) & (values == np.trunc(values))
    if not valid.all():
        raise _problem(source, physical_line + int(np.flatnonzero(~valid)[0]),
                       "本版第四列须为有符号 32 位整数")
    return a


def _part(directory, bucket):
    return directory / f"bucket_{bucket}.bin"


def _prepare_block(blob, source, axis, count, n, expected, stride):
    a = _parse_block(blob, count + 2, source, n)
    if count + n > expected:
        raise ValueError(f"{source.name} 点数超出表头声明 {expected}，首个多余点在第 {expected+2} 行")
    s = _coord(a[:, 0], a[:, 1], axis)
    scaled = s / _BUCKET
    if not np.isfinite(scaled).all() or np.max(np.abs(scaled)) > 2**52:
        raise ValueError(f"{source.name} 第 {count+2} 行起的数据块超出可分段坐标范围")
    off = (-count) % stride
    sample = np.column_stack((s[off::stride], a[off::stride, 2]))
    keys = np.floor(scaled).astype(np.int64)
    order = np.argsort(keys, kind="stable")
    grouped = keys[order]
    starts = np.r_[0, np.flatnonzero(np.diff(grouped)) + 1]
    records = np.empty(n, dtype=_DT)
    for col, field in enumerate(("x", "y", "z", "intensity")):
        records[field] = a[order, col]
    records["id"] = order.astype(np.uint32) + np.uint32(count + 1)
    return float(s.min()), float(s.max()), sample, records, starts, grouped[starts]


def _ordered_blocks(f, source, axis, expected, size, sha):
    """Overlap parsing and sorting with sequential hashing and bucket writes.

    Line numbers are assigned only by the reader. Futures are consumed in file
    order to preserve error reporting, point IDs and every byte in each bucket.
    """
    stride = max(1, math.ceil(expected / _OVERVIEW_LIMIT))
    count = 0
    pending = deque()
    workers = min(os.cpu_count() or 1, 3) if size > _CHUNK else 1
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pts") as pool:
        while True:
            blob = f.read(_CHUNK)
            if not blob:
                break
            if not blob.endswith(b"\n"):
                tail = f.readline(1 << 20)
                if len(tail) == 1 << 20 and not tail.endswith(b"\n"):
                    raise _problem(source, count+2+blob.count(b"\n"), "单行超过大小限制")
                blob += tail
            n = blob.count(b"\n") + int(not blob.endswith(b"\n"))
            sha.update(blob)
            args = blob, source, axis, count, n, expected, stride
            count += n
            if workers == 1:
                yield f.tell(), _prepare_block(*args)
                continue
            pending.append((f.tell(), pool.submit(_prepare_block,*args)))
            if len(pending) > workers:
                pos, job = pending.popleft()
                yield pos, job.result()
        for pos, job in pending:
            yield pos, job.result()


def _build(source, directory, signature, axis, notify):
    count, buckets, sampled = 0, {}, []
    digests = {}
    least, greatest = math.inf, -math.inf
    sha = hashlib.sha256()
    from contextlib import ExitStack
    from collections import OrderedDict
    with ExitStack() as stack, source.open("rb") as f:
        handles = OrderedDict()
        stack.callback(lambda: [h.close() for h in handles.values()])
        header = f.readline(128)
        sha.update(header)
        if not re.fullmatch(rb"[ \t]*[0-9]+[ \t]*(?:\r?\n)?", header) or len(header) == 128:
            raise _problem(source, 1, "首行必须是 PTS 点数")
        expected = int(header)
        if not 0 < expected <= 2**32 - 1:
            raise _problem(source, 1, "点数须在 1 至 4294967295 之间")
        blocks = _ordered_blocks(f, source, axis, expected, signature["size"], sha)
        stack.callback(blocks.close)
        for pos, (low, high, sample, records, starts, keys) in blocks:
            least, greatest = min(least, low), max(greatest, high)
            sampled.append(sample)
            n = len(records)
            for key, left, right in zip(keys, starts, np.r_[starts[1:], n]):
                k = int(key)
                if k in handles:
                    out = handles[k]
                    handles.move_to_end(k)
                else:
                    if len(handles) >= 96:
                        handles.popitem(last=False)[1].close()
                    out = handles[k] = _part(directory,k).open("ab", buffering=262144)
                if k not in digests:
                    digests[k] = _PageDigests()
                buf = memoryview(records[left:right]).cast("B")
                digests[k].append(buf)
                out.write(buf)
                buckets[k] = buckets.get(k, 0) + int(right-left)
            count += n
            notify(min(.98, pos / signature["size"] * .98), f"正在建立分段缓存  {count:,} / {expected:,} 点")
    if count != expected:
        raise ValueError(f"{source.name} 点数不符：表头 {expected}，实际读到 {count} 点")
    if _signature(source) != signature:
        raise ValueError("导入期间源文件发生变化，请重新打开")
    overview = np.concatenate(sampled)
    np.save(directory / "overview.npy", overview, allow_pickle=False)
    manifest = dict(version=_VERSION, source=signature, sha256=sha.hexdigest(), count=count,
                    axis=axis, s_range=[least, greatest], bucket_width=_BUCKET,
                    buckets={str(k): v for k, v in buckets.items()}, overview_count=len(overview))
    manifest["page_size"] = _PAGE
    manifest["page_sha256"] = {str(k): v.finish() for k,v in digests.items()}
    _write_metadata(directory / "manifest.json", manifest)


class _Raw:
    """A read-only cloud. Section coordinates and interval limits use source units."""

    def __init__(self, directory, signature, axis, cache_hit, *, workspace=None):
        self.signature = dict(signature)
        self.cache_dir = Path(directory)
        # A previous cache supplies immutable input only. Mark bad data and write any
        # replacement indices, including old overview upgrades, in V5.
        self.workspace = self.cache_dir if workspace is None else Path(workspace)
        info = _read_metadata(self.cache_dir / "manifest.json")
        if (info["version"] != _VERSION or info["source"] != signature or
                (axis is not None and info["axis"] != axis) or info["bucket_width"] != _BUCKET):
            raise ValueError("缓存与源数据或站位不符")
        self.count = int(info["count"])
        self.fingerprint = info["sha256"]
        self.axis = info["axis"]
        self.s_range = tuple(map(float, info["s_range"]))
        self.cache_hit = cache_hit
        self._buckets = {int(k): int(v) for k, v in info["buckets"].items()}
        self._digests = {int(k): tuple(v) for k, v in info["page_sha256"].items()}
        if (info["page_size"] != _PAGE or (self.cache_dir / "rebuild.required").exists()
                or (self.workspace != self.cache_dir and (self.workspace / "rebuild.required").exists())):
            raise ValueError("缓存需要重新建立")
        if (not re.fullmatch("[0-9a-f]{64}", self.fingerprint) or self.count <= 0 or
                sum(self._buckets.values()) != self.count or not self._buckets or
                len(self.s_range) != 2 or not all(map(math.isfinite, self.s_range)) or
                self.s_range[0] > self.s_range[1]):
            raise ValueError("缓存清单无效")
        for key, n in self._buckets.items():
            if n <= 0 or _part(directory, key).stat().st_size != n * _DT.itemsize:
                raise ValueError("分段缓存长度不符")
            if len(self._digests[key]) != (n + _PAGE - 1) // _PAGE:
                raise ValueError("分段缓存校验表长度不符")
        # The legacy s,Z overview uses the old frame. Leave it on disk intact;
        # an aligned sidecar holds the displayed s,h overview.

    def verify(self, key, start, records):
        """Check the actual byte buffer before using its positions or point IDs."""
        if start % _PAGE:
            raise ValueError("缓存偏移没有与校验页对齐")
        digests = self._digests[key]
        for i in range(0, len(records), _PAGE):
            page = (start+i)//_PAGE
            if hashlib.sha256(records[i:i+_PAGE]).hexdigest() != digests[page]:
                try:
                    self.workspace.mkdir(parents=True, exist_ok=True)
                    (self.workspace / "rebuild.required").touch()
                except OSError:
                    pass
                raise ValueError(f"缓存校验失败，桶 {key} 第 {page+1} 页。已阻止编辑，请重新打开 PTS 重建。")


def _records(a):
    records = np.zeros(len(a), dtype=_DT)
    for j,k in enumerate(("x","y","z","intensity")):
        records[k] = a[:,j]
    return records


def _header(source):
    with source.open("rb") as f:
        head = f.readline(128)
    if len(head) == 128 or not re.fullmatch(rb"[ \t]*[0-9]+[ \t]*(?:\r?\n)?",head):
        raise _problem(source,1,"首行必须是 PTS 点数")
    n = int(head)
    if not 0 < n <= 2**32-1:
        raise _problem(source,1,"点数须在 1 至 4294967295 之间")
    return n,len(head)


def _sample_text(source, size):
    """Independent byte windows across the file. Never claim IDs for these samples."""
    n, offset = _header(source)
    blocks = []
    with source.open("rb") as f:
        if size <= 3 << 20:
            f.seek(offset)
            data = f.read()
            if not data:
                raise ValueError(f"{source.name} 点数不符：表头 {n}，实际 0")
            a = _records(_parse_block(data,2,source))
            a["id"] = np.arange(1,len(a)+1,dtype=np.uint32)
            return n,a
        # This first frame is draw-only. A smaller stratified sample saves
        # random reads and fitting time without changing the final alignment.
        width = 4096
        for pos in np.linspace(offset, size-width, min(384,(size-offset)//width),dtype=np.int64):
            f.seek(int(pos))
            if pos != offset:
                f.readline(1<<16)
            buf=f.read(width)
            cut=buf.rfind(b"\n")
            if cut<0:
                continue
            try:
                blocks.append(_records(_parse_block(buf[:cut+1],2,source)))
            except ValueError:
                # Only the full sequential pass can reliably report physical line numbers.
                continue
    return n,np.concatenate(blocks) if blocks else np.empty(0,_DT)


def _sample_raw(raw):
    blocks=[]
    for k,n in sorted(raw._buckets.items()):
        # Small, spatially spread windows avoid reading the entire binary cache for a preview.
        want=min(n, max(768, min(12000,round(n/raw.count*190000))))
        if want==n:
            blocks.append(np.fromfile(_part(raw.cache_dir,k),dtype=_DT))
        else:
            mm=np.memmap(_part(raw.cache_dir,k),dtype=_DT,mode="r",shape=(n,))
            width=min(32,want)
            starts=np.linspace(0,n-width,max(1,want//width),dtype=np.int64)
            blocks.append(np.asarray(mm[starts[:,None]+np.arange(width)]).reshape(-1))
            del mm
    return np.concatenate(blocks)


class _BaseCloud:
    def project_xyz(self,x,y,z):
        return project(self.alignment,x,y,z)

    def section_preview(self,lo,hi):
        """Small drawing arrays in the current frame. These carry no point IDs."""
        lo,hi=self._interval(lo,hi)
        s,u,h=self._preview_coords
        take=(s>=lo)&(s<=hi)
        return {"s":s[take],"u":u[take],"h":h[take]}

    @staticmethod
    def _values(rec,s,u,h):
        return {**{k:rec[k] for k in _DT.names},"s":s,"u":u,"h":h}

    @staticmethod
    def _interval(lo,hi):
        lo,hi=float(lo),float(hi)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo<=hi):
            raise ValueError("范围须是有限值，且起点不能大于终点")
        return lo,hi


class _Preview(_BaseCloud):
    def __init__(self,sample,count,seed,raw=None):
        self.count=count
        self.axis=seed or {"origin":[0.,0.],"direction":[1.,0.],"method":"缺少站位"}
        self.fingerprint=raw.fingerprint if raw else ""
        self.is_preview=True
        self.cache_hit=raw is not None
        self.cache_dir=raw.cache_dir if raw else None
        self.records=sample
        self.alignment=fit_alignment(sample["x"],sample["y"],sample["z"],seed)
        self.s,self.u,self.h=self.project_xyz(sample["x"],sample["y"],sample["z"])
        self._preview_coords=self.s,self.u,self.h
        self.overview=self.s,self.h
        self.s_range=tuple(map(float,(self.s.min(),self.s.max()))) if len(sample) else (0.,1.)
        self.sample_count=len(sample)

    def section(self,lo,hi):
        lo,hi=self._interval(lo,hi)
        which=(self.s>=lo)&(self.s<=hi)
        return self._values(self.records[which],self.s[which],self.u[which],self.h[which])


class Cloud(_BaseCloud):
    def __init__(self, raw, directory, seed, cache_hit, index_hit):
        self.cache_dir=raw.cache_dir
        self.count=raw.count
        self.fingerprint=raw.fingerprint
        self.is_preview=False
        self.cache_hit=cache_hit
        self.alignment_cache_hit=index_hit
        self.axis=seed or raw.axis
        self._buckets=raw._buckets
        self._raw=raw
        info=_read_metadata(directory/"index.json")
        if info["source_sha256"]!=self.fingerprint or info["schema"]!=_INDEX_VERSION or info["seed"]!=seed:
            raise ValueError("校正索引与点云或站位不符")
        self.alignment=info["alignment"]
        self.alignment_hash=_digest([seed, self.alignment, _geometry_revision()])
        self.s_range=tuple(info["s_range"])
        page_data=(directory/"pages.npy").read_bytes()
        if hashlib.sha256(page_data).hexdigest()!=info["pages_sha256"]:
            raise ValueError("区段页表校验失败")
        self._pages=np.load(io.BytesIO(page_data),allow_pickle=False)
        # Earlier aligned indices stored (s,h) only. Attach a small draw-only
        # sample without rebuilding their full-density page index or reading PTS.
        upgraded=directory/"section_overview.npy"
        if directory.parent != raw.workspace:
            repaired=raw.workspace/(directory.name+"-section.npy")
            if repaired.is_file() or not upgraded.is_file():
                upgraded=repaired
        preview_data=(upgraded if upgraded.is_file() else directory/"overview.npy").read_bytes()
        if hashlib.sha256(preview_data).hexdigest()!=info["overview_sha256"]:
            sample=_sample_raw(raw)
            s,u,h=self.project_xyz(sample["x"],sample["y"],sample["z"])
            pts=np.column_stack((s,h,u))
            if directory.parent != raw.workspace:
                upgraded=raw.workspace/(directory.name+"-section.npy")
                raw.workspace.mkdir(parents=True, exist_ok=True)
            stage=raw.workspace/f".section-overview-{uuid.uuid4().hex}.tmp"
            try:
                with stage.open("xb") as f:
                    np.save(f,pts,allow_pickle=False)
                if hashlib.sha256(stage.read_bytes()).hexdigest()!=info["overview_sha256"]:
                    raise ValueError("概览与缓存不一致")
                os.replace(stage,upgraded)
            finally:
                stage.unlink(missing_ok=True)
        else:
            pts=np.load(io.BytesIO(preview_data),allow_pickle=False)
        if (self._pages.ndim!=2 or self._pages.shape[1]!=5 or not self._pages.size or
                not np.isfinite(self._pages).all() or
                int(self._pages[:,2].sum())!=self.count or
                pts.ndim!=2 or pts.shape[1]!=3 or not len(pts) or not np.isfinite(pts).all()):
            raise ValueError("校正索引不完整")
        self.overview=pts[:,0],pts[:,1]
        self._preview_coords=pts[:,0],pts[:,2],pts[:,1]

    def _prefilter(self,lo,hi):
        """Only skip a point when its normal-plane root cannot lie in this interval."""
        m=self.alignment
        if m["kind"]!="curve":
            return None
        p0,t0,_,_=frame_at(m,lo)
        p1,t1,_,_=frame_at(m,hi)
        pm,_,_,_=frame_at(m,(lo+hi)*.5)
        vx,vy=m["direction"]
        # Uniform bounds for |C''|, including zero curvature on extrapolated tails.
        dk=np.diff(m["q"])
        curvature=[]
        for coeff in m["coefs"]:
            a,b,c,d=np.asarray(coeff).T
            curvature.append(max(np.max(np.abs(2*c)),np.max(np.abs(2*c+6*d*dk))))
        lu,lz=m["slope_limit"]
        # Arc length bounds the change in base q even over curved sections.
        span=(hi-lo)*.5+1.e-6
        eps=2.e-6+np.finfo(float).eps*64*max(1.,abs(lo),abs(hi),np.max(np.abs(pm)))
        def keep(rec):
            x,y,z=rec["x"],rec["y"],rec["z"]
            # F(q)=(C(q)-P)·C'(q), F' >= 1 - |C_u-P_u|K_u - |C_z-P_z|K_z.
            # Strict monotonicity permits these two endpoint halfspace tests.
            # Ambiguous/far points always reach the full projection.
            du=np.abs(-(x-pm[0])*vy+(y-pm[1])*vx)+span*lu
            dz=np.abs(z-pm[2])+span*lz
            monotone=curvature[0]*du+curvature[1]*dz < .95
            g0=(x-p0[0])*t0[0]+(y-p0[1])*t0[1]+(z-p0[2])*t0[2]
            g1=(x-p1[0])*t1[0]+(y-p1[1])*t1[1]+(z-p1[2])*t1[2]
            return (~monotone)|((g0>=-eps)&(g1<=eps))
        keep.planes=(*p0,*t0,*p1,*t1,*pm,span*lu,span*lz,*curvature,eps)
        return keep

    def _section_pages(self,lo,hi):
        lo,hi=self._interval(lo,hi)
        p=self._pages
        return p[(p[:,3]<=hi)&(p[:,4]>=lo)]

    def section_files(self,lo,hi):
        """Raw files used by a request, including conservative page overlaps."""
        return tuple(_part(self.cache_dir,int(k)) for k in np.unique(self._section_pages(lo,hi)[:,0]))

    def section(self,lo,hi,*,cancelled=None):
        """Read verified intervals in source order, with bounded concurrent projection."""
        def check():
            if cancelled is not None and cancelled():
                raise InterruptedError("区段读取已取消")

        check()
        lo,hi=self._interval(lo,hi)
        selected=self._section_pages(lo,hi)
        # Keep V3's exact run boundaries. Convergence of the curve solver
        # is tested per run, not per point. Pooling must not change the result.
        runs=[]
        for kb,offset,num,_,_ in selected:
            k,start,n=int(kb),int(offset),int(num)
            if runs and runs[-1][0]==k and runs[-1][1]+runs[-1][2]==start and runs[-1][2]<131072:
                runs[-1][2]+=n
            else:
                runs.append([k,start,n])
        if not runs:
            empty=np.empty(0,float)
            return self._values(np.empty(0,_DT),empty,empty,empty)

        prefilter=self._prefilter(lo,hi)
        native=section_kernel(self.alignment,prefilter,lo,hi)

        def extract(rec):
            if native is not None:
                result=native(rec)
                if result is not None:
                    return result
            if prefilter:
                keep=prefilter(rec)
                if not np.any(keep):
                    return None
                if not np.all(keep):
                    rec=rec[keep]
            s,u,h=self.project_xyz(rec["x"],rec["y"],rec["z"])
            mask=(s>=lo)&(s<=hi)
            if mask.any():
                return rec[mask],s[mask],u[mask],h[mask]

        def read_group(group):
            out=[]
            for k,spans in groupby(group, key=lambda run:run[0]):
                check()
                with _part(self.cache_dir,k).open("rb",buffering=0) as f:
                    for _,start,n in spans:
                        check()
                        f.seek(start*_DT.itemsize)
                        rec=np.empty(n,_DT)
                        if f.readinto(rec)!=rec.nbytes:
                            raise ValueError("分段缓存读取不完整，请重新打开")
                        self._raw.verify(k,start,rec)
                        check()
                        result=extract(rec)
                        if result and len(result[0]):
                            out.append(result)
            return out

        # Group short, disjoint runs to reuse file handles. At most four
        # independent 128K buffers are read at once, without persistent pools.
        groups=[]
        size=0
        for run in runs:
            if not groups or size>=131072:
                groups.append([])
                size=0
            groups[-1].append(run)
            size+=run[2]
        workers=min(len(groups),os.cpu_count() or 1,4 if native else 2)

        def blocks():
            if workers==1:
                for group in groups:
                    yield from read_group(group)
                return
            # Older Python versions submit all pool.map arguments eagerly.
            # Bound the live futures as well as the per-worker scratch space.
            window=workers*4
            with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="section") as pool:
                for start in range(0,len(groups),window):
                    for chunk in pool.map(read_group,groups[start:start+window]):
                        yield from chunk

        total=int(selected[:,2].sum())
        interior=selected[(selected[:,3]>=lo)&(selected[:,4]<=hi),2].sum()
        if total>=_STREAM_LIMIT and interior>=.60*total:
            # Wide, dense intervals can be streamed straight into a single
            # allocation. Conservative page counts provide a safe upper bound.
            source=blocks()
        else:
            parts=list(blocks())
            check()
            if len(parts)==1:
                return self._values(*parts[0])
            total=sum(len(part[0]) for part in parts)
            parts.reverse()
            source=(parts.pop() for _ in range(len(parts)))
        rec=np.empty(total,_DT)
        coords=[np.empty(total,dtype=np.float64) for _ in range(3)]
        start=0
        for part in source:
            check()
            end=start+len(part[0])
            rec[start:end].view(np.uint8)[:]=part[0].view(np.uint8)
            for column in range(3):
                coords[column][start:end]=part[column+1]
            start=end
        check()
        if start<total:
            # Private allocations, not yet exposed to callers or worker threads.
            for array in (rec,*coords):
                array.resize(start,refcheck=False)
        return self._values(rec,*coords)


def _make_index(raw, directory, preview, seed, notify):
    model=preview.alignment
    pages=[]; done=0
    # Per-page exact XYZ extrema are measured over every point. Legacy buckets may be
    # oriented along world X. Never reject points using sampled bounds.
    for k,n in sorted(raw._buckets.items()):
        mm=np.memmap(_part(raw.cache_dir,k),dtype=_DT,mode="r",shape=(n,))
        for offset in range(0,n,128*_PAGE):
            group=mm[offset:offset+128*_PAGE]
            raw.verify(k,offset,group)
            starts=np.arange(0,len(group),_PAGE)
            amin=np.column_stack([np.minimum.reduceat(group[c],starts) for c in ("x","y","z")])
            amax=np.column_stack([np.maximum.reduceat(group[c],starts) for c in ("x","y","z")])
            low,high=s_bounds_for_bbox(model,amin,amax)
            pages.append(np.column_stack((np.full(len(starts),k),offset+starts,np.minimum(_PAGE,len(group)-starts),low,high)))
        del group,mm
        done+=n
        notify(done/raw.count,f"优化断面索引  {done:,} / {raw.count:,} 点")
    pages=np.concatenate(pages)
    # Refine global extrema from only pages potentially exceeding sampled extrema.
    low,high=preview.s_range
    for k,off,n,bot,top in pages:
        if bot>=low and top<=high:
            continue
        a=np.fromfile(_part(raw.cache_dir,int(k)),dtype=_DT,count=int(n),offset=int(off)*_DT.itemsize)
        s,_,_=project(model,a["x"],a["y"],a["z"])
        low=min(low,float(s.min())); high=max(high,float(s.max()))
    np.save(directory/"pages.npy",pages,allow_pickle=False)
    np.save(directory/"overview.npy",np.column_stack((preview.s,preview.h,preview.u)),allow_pickle=False)
    info={"schema":_INDEX_VERSION,"seed":seed,"source_sha256":raw.fingerprint,
          "alignment":model,"s_range":[low,high]}
    info["pages_sha256"]=hashlib.sha256((directory/"pages.npy").read_bytes()).hexdigest()
    info["overview_sha256"]=hashlib.sha256((directory/"overview.npy").read_bytes()).hexdigest()
    _write_metadata(directory/"index.json",info)


@functools.lru_cache(maxsize=1)
def _geometry_revision():
    from . import alignment
    return hashlib.sha256(Path(alignment.__file__).read_bytes()).hexdigest()[:16]


def _key(data):
    return hashlib.sha256(json.dumps(data,ensure_ascii=True,sort_keys=True).encode("ascii")).hexdigest()[:24]


def _publish_work(work,final):
    try:
        work.rename(final)
    except OSError:
        if not final.is_dir():
            raise


def _previous_projects(root):
    """Only standard project roots opt in. Never publish under a borrowed path."""
    if root.name.casefold() != "projects":
        return
    versions={"v5":("V4","V3"),"v4":("V3",)}
    for name in versions.get(root.parent.name.casefold(),()):
        old=root.parent.parent/name/"projects"
        if old.is_dir() and old.resolve()!=root:
            yield old


_CACHE_ERRORS = (ValueError, FileNotFoundError, EOFError, TypeError, KeyError, IndexError)


def _quarantine(directory):
    try:
        directory.rename(directory.with_name(directory.name+".invalid-"+uuid.uuid4().hex[:10]))
    except FileNotFoundError:
        pass


def open_cloud(source: Path, project_root: Path, progress=None, preview=None) -> Cloud:
    """Publish a bounded, read-only sample on first open; then load the full cloud.

    V5 can read verified V4 and V3 buckets. V2 buckets have no corresponding
    digests and are never adopted or re-signed. Writes stay in the project root.
    preview(cloud) and progress(fraction,message) execute on the calling thread.
    """
    source,root=Path(source).resolve(strict=True),Path(project_root).resolve()
    if source.suffix.lower()!=".pts":
        raise ValueError("只支持带点数首行的 .pts 文件")
    notify=progress or (lambda f,m:None)
    notify(0.,"检查点云缓存和站位")
    seed=_station_axis(source)
    signature=_signature(source)
    root.mkdir(parents=True,exist_ok=True)
    raw=None
    directory=root/("cloud-"+_key([_VERSION,signature]))
    if directory.is_dir():
        try:
            raw=_Raw(directory,signature,None,True)
        except _CACHE_ERRORS:
            _quarantine(directory)
    if raw is None:
        for neighbor in _previous_projects(root):
            if not (neighbor/directory.name).is_dir():
                continue
            try:
                raw=_Raw(neighbor/directory.name,signature,None,True,
                         workspace=root/("shared-"+directory.name))
                break
            except (OSError, *_CACHE_ERRORS):
                # Absent, inaccessible or invalid legacy files are never patched.
                continue
    hit=raw is not None
    index_name="aligned-"+_key([_INDEX_VERSION,_geometry_revision(),_PAGE,seed])
    if raw is not None:
        for parent in dict.fromkeys((raw.workspace, raw.cache_dir)):
            dest=parent/index_name
            if not dest.is_dir():
                continue
            try:
                full=Cloud(raw,dest,seed,True,True)
            except _CACHE_ERRORS:
                if parent == raw.workspace:
                    _quarantine(dest)
            except OSError:
                if parent == raw.workspace:
                    raise
                # Unreadable legacy index. Build in our own workspace.
            else:
                notify(1.,"已复用点云与方向索引")
                return full
        p=_Preview(_sample_raw(raw),raw.count,seed,raw)
    elif preview is not None:
        n,samples=_sample_text(source,signature["size"])
        p=_Preview(samples,n,seed)
    show_preview=preview is not None and p.sample_count>0
    if show_preview:
        preview(p)
    notify(.02,"抽样预览已就绪，准备全密度点" if show_preview else "准备全密度点")
    if raw is None:
        # Physical storage follows the historical v2 layout so stratification by
        # physical bin and source row is reproducible for cold and migrated caches.
        # This layout never defines the displayed or selected geometry.
        axis=_axis(source)
        work=root/f".{directory.name}.building-{uuid.uuid4().hex}"
        work.mkdir()
        try:
            _build(source,work,signature,axis,lambda f,m:notify(.02+.85*f,m))
            _Raw(work,signature,axis,False)
            _publish_work(work,directory)
        finally:
            if work.exists():
                shutil.rmtree(work)
        raw=_Raw(directory,signature,axis,False)
        # Refit against spatially balanced full-resolution samples. A file-window
        # preview is fast but underrepresents the sparsely scanned tunnel ends.
        p=_Preview(_sample_raw(raw),raw.count,seed,raw)
    raw.workspace.mkdir(parents=True, exist_ok=True)
    dest=raw.workspace/index_name
    stage=raw.workspace/f".{index_name}.building-{uuid.uuid4().hex}"
    stage.mkdir()
    try:
        _make_index(raw,stage,p,seed,lambda f,m:notify((.02+.97*f) if hit else (.87+.12*f),m))
        if _signature(source)!=signature or _station_axis(source)!=seed:
            raise ValueError("打开期间源点云或站位发生变化，请重新打开")
        _publish_work(stage,dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    result=Cloud(raw,dest,seed,hit,False)
    notify(1.,"断面索引就绪")
    return result
