"""Local per-window return channel. Messages carry original point IDs, never classes.

The host opens one fresh directory for one specific snapshot. Only a fully
published request is visible. An ACK means the host actually accepted or
rejected it; spawning a process or writing a request is not acceptance.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import uuid
import zipfile

import numpy as np


class ReturnClosed(OSError):
    """The annotator that owns this window is no longer receiving candidates."""


_ID = re.compile(r"[0-9a-f]{32}")
_SHA = re.compile(r"[0-9a-f]{64}")
_CLOSED = "原主程序已关闭，当前窗口仍可另存候选 CSV。"


def _valid_id(value):
    if not isinstance(value,str) or not _ID.fullmatch(value):
        raise ValueError("候选回传标识无效。")
    return value


def _json_file(path):
    with path.open("rb") as f:
        data=f.read(65537)
    if len(data)>65536:
        raise ValueError("回传信息过大。")
    obj=json.loads(data.decode("utf-8"))
    if not isinstance(obj,dict):
        raise ValueError("回传信息格式无效。")
    return obj


def _write_json(path, obj):
    tmp=path.parent/("stage_"+uuid.uuid4().hex+".tmp")
    try:
        with tmp.open("x",encoding="utf-8") as f:
            json.dump(obj,f,ensure_ascii=False,allow_nan=False)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def open_channel(snapshot_path,source_sha256):
    p=Path(snapshot_path).resolve(strict=True)
    m=re.fullmatch(r"roi_([0-9a-f]{32})\.npz",p.name)
    if not m or not _SHA.fullmatch(str(source_sha256)):
        raise ValueError("无法识别主程序的区段快照或源文件标识。")
    base=p.parent/".return_channels";base.mkdir(exist_ok=True)
    token=uuid.uuid4().hex
    folder=base/token;folder.mkdir()
    try:
        _write_json(folder/"owner.json",dict(version=1,token=token,pid=os.getpid(),
                    snapshot_id=m[1],source_sha256=source_sha256))
    except Exception:
        folder.rmdir()
        raise
    return folder


def _pid_alive(pid):
    if pid==os.getpid():return True
    if os.name=="nt":
        import ctypes
        from ctypes import wintypes as wt
        k=ctypes.WinDLL("kernel32",use_last_error=True)
        k.OpenProcess.argtypes=(wt.DWORD,wt.BOOL,wt.DWORD);k.OpenProcess.restype=wt.HANDLE
        k.WaitForSingleObject.argtypes=(wt.HANDLE,wt.DWORD);k.WaitForSingleObject.restype=wt.DWORD
        k.CloseHandle.argtypes=(wt.HANDLE,);k.CloseHandle.restype=wt.BOOL
        handle=k.OpenProcess(0x100000,False,pid)  # SYNCHRONIZE only
        if not handle:return ctypes.get_last_error()!=87  # ERROR_INVALID_PARAMETER for a dead PID
        try:return k.WaitForSingleObject(handle,0)!=0
        finally:k.CloseHandle(handle)
    try:os.kill(pid,0)
    except ProcessLookupError:return False
    except PermissionError:pass
    return True


def _owner(channel,*,live=True):
    path=Path(channel)
    if live and (path/"closed.json").exists():raise ReturnClosed(_CLOSED)
    try:m=_json_file(path/"owner.json")
    except FileNotFoundError as e:raise ReturnClosed(_CLOSED) from e
    if (m.get("version")!=1 or m.get("token")!=path.name or not _ID.fullmatch(path.name)
            or not _ID.fullmatch(str(m.get("snapshot_id",""))) or not _SHA.fullmatch(str(m.get("source_sha256","")))
            or type(m.get("pid")) is not int or m["pid"]<1):
        raise ValueError("此回传通道与打开它的主程序不匹配。")
    if live and not _pid_alive(m["pid"]):raise ReturnClosed(_CLOSED)
    return m


def is_open(channel):
    try:_owner(channel);return True
    except (OSError,ValueError):return False


def _check_scene(owner,meta):
    if meta.get("snapshot_id")!=owner["snapshot_id"] or meta.get("source_sha256")!=owner["source_sha256"]:
        raise ValueError("候选来源与本窗口的点云或快照不一致。")


def _ids(ids,count):
    v=np.asarray(ids)
    if (v.ndim!=1 or v.dtype.kind not in "ui" or type(count) is not int or not 0<len(v)<=count
            or v.min()<1 or v.max()>np.iinfo(np.uint32).max):
        raise ValueError("候选须包含有效的原始点号，且数量不能超出输入壁带。")
    if np.unique(v).size!=v.size:raise ValueError("回传中出现了重复的原始点号。")
    return np.ascontiguousarray(v,dtype=np.uint32)


def pending_request(channel):
    path=Path(channel)
    for f in path.glob("request_*.npz"):
        rid=f.stem[8:]
        if _ID.fullmatch(rid) and not (path/f"ack_{rid}.json").exists():return rid
    return None


def send_candidate(channel,snapshot_meta,ids):
    path=Path(channel);own=_owner(path);_check_scene(own,snapshot_meta)
    if pending_request(path) is not None:
        raise ValueError("上次回传尚未处理，请等待主程序回复。")
    vals=_ids(ids,snapshot_meta.get("point_count"))
    rid=uuid.uuid4().hex
    packet=dict(version=1,request_id=rid,token=own["token"],snapshot_id=own["snapshot_id"],
                source_sha256=own["source_sha256"],count=len(vals))
    target=path/f"request_{rid}.npz";tmp=path/f"stage_{rid}.tmp"
    try:
        with tmp.open("xb") as f:
            np.savez(f,point_id=vals,meta_json=np.array(json.dumps(packet)))
        _owner(path)
        os.replace(tmp,target)
        if not is_open(path) and not (path/f"ack_{rid}.json").exists():
            target.unlink(missing_ok=True)
            raise ReturnClosed(_CLOSED)
    finally:
        tmp.unlink(missing_ok=True)
    return rid


def read_candidate(channel,request_id,snapshot_path):
    """Background read. Validate against the actual launched snapshot, not only its interval."""
    path=Path(channel);rid=_valid_id(request_id);own=_owner(path)
    snap=Path(snapshot_path)
    if snap.name!=f"roi_{own['snapshot_id']}.npz":
        raise ValueError("不能将候选应用到另一个区段快照。")
    with snap.open("rb") as fp,np.load(fp,allow_pickle=False) as z:
        meta=json.loads(str(z["meta_json"].item()));_check_scene(own,meta)
        if str(z["source_sha256"].item())!=own["source_sha256"]:
            raise ValueError("原始点云标识不一致。")
        original=z["point_id"]
    if original.ndim!=1 or original.dtype.kind not in "ui" or original.size!=meta["point_count"]:
        raise ValueError("区段快照的原点索引不完整。")
    with (path/f"request_{rid}.npz").open("rb") as fp:
        with zipfile.ZipFile(fp) as archive:
            if (sorted(archive.namelist())!=["meta_json.npy","point_id.npy"]
                    or archive.getinfo("point_id.npy").file_size>4*original.size+1024
                    or archive.getinfo("meta_json.npy").file_size>4096):
                raise ValueError("回传文件内容或大小与选区不符。")
        fp.seek(0)
        with np.load(fp,allow_pickle=False) as f:
            packet=json.loads(str(f["meta_json"].item()))
            _check_scene(own,packet)
            if packet.get("version")!=1 or packet.get("request_id")!=rid or packet.get("token")!=own["token"]:
                raise ValueError("回传请求不属于当前试验窗口。")
            v=_ids(f["point_id"],meta["point_count"])
    if packet.get("count")!=len(v) or not np.isin(v,original).all():
        raise ValueError("候选点号不全属于打开智能点选时的原始选区。")
    return v


def reply(channel,request_id,status,message):
    path=Path(channel);rid=_valid_id(request_id)
    if status not in ("accepted","rejected"):raise ValueError("未知回传状态。")
    own=_owner(path);ack=path/f"ack_{rid}.json"
    if not ack.exists():
        _write_json(ack,dict(request_id=rid,token=own["token"],status=status,message=str(message)[:1000]))
    # The ACK is authoritative even when Windows temporarily holds the data file.
    try:(path/f"request_{rid}.npz").unlink(missing_ok=True)
    except OSError:pass


def read_ack(channel,request_id):
    path=Path(channel);rid=_valid_id(request_id)
    try:ack=_json_file(path/f"ack_{rid}.json")
    except FileNotFoundError:
        _owner(path)
        return None
    if ack.get("request_id")!=rid or ack.get("token")!=path.name or ack.get("status") not in ("accepted","rejected"):
        raise ValueError("主程序回执与本次点击不匹配。")
    return ack


def close_channel(channel):
    path=Path(channel)
    if not path.is_dir():return
    _owner(path,live=False)
    _write_json(path/"closed.json",{"closed":True})
    for f in path.glob("request_*.npz"):
        if _ID.fullmatch(f.stem[8:]):
            try:f.unlink(missing_ok=True)
            except OSError:pass


def release_channel(channel):
    """Both users of this private channel are done. Never remove a saved ROI or a CSV."""
    path=Path(channel)
    if not path.is_dir():return
    _owner(path,live=False)
    if path.parent.name!=".return_channels":raise ValueError("不是本次试验的回传目录。")
    files=list(path.iterdir())
    allowable=re.compile(r"(?:request_[0-9a-f]{32}\.npz|ack_[0-9a-f]{32}\.json|stage_[0-9a-f]{32}\.tmp)")
    if any(f.name not in {"closed.json","owner.json"} and not allowable.fullmatch(f.name) for f in files):
        raise ValueError("回传目录含未识别的文件，已保留。")
    # Keep the ownership record available for a retry when a payload is
    # temporarily locked by the antivirus or file indexer on Windows.
    for f in files:
        if f.name!="owner.json":
            f.unlink(missing_ok=True)
    (path/"owner.json").unlink(missing_ok=True)
    path.rmdir()
