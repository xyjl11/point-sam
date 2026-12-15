"""Pass a full-density, read-only scene to the separate Point-SAM process.

The viewer sends a fixed selection of original PTS rows. This module knows
nothing about annotation stores and never imports torch into the host process.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import uuid
import zipfile

import numpy as np
from .model_paths import lab_dependency


ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "point_sam_lab"
SNAPSHOTS = LAB / "snapshots"
FIELDS = ("x", "y", "z", "s", "u", "h", "source_value", "point_id")
MODES = {"section", "left", "right", "custom", "example"}


def _check_data(d, meta):
    if meta.get("schema_version") != 1 or meta.get("wall_mode") not in MODES:
        raise ValueError("快照格式或壁带模式不受支持。")
    sha = str(d["source_sha256"])
    if (not re.fullmatch(r"[a-f0-9]{64}", sha) or meta.get("source_sha256") != sha
            or not re.fullmatch(r"[a-f0-9]{32}", str(meta.get("snapshot_id","")))):
        raise ValueError("快照缺少有效的来源或快照标识。")
    if not isinstance(meta.get("source_name"),str) or not meta["source_name"]:
        raise ValueError("缺少来源文件名。")
    ids = d["point_id"]
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids) or ids.min()<1
            or len(ids)!=len(np.unique(ids)) or len(ids)!=meta.get("point_count")):
        raise ValueError("快照缺少有效且唯一的原始点号。")
    if len(ids)<3:
        raise ValueError("选区不足 3 个原始点，请扩大区段或壁带。")
    for key in FIELDS[:-1]:
        arr = d[key]
        if arr.shape!=ids.shape or arr.dtype.kind not in "fiu" or not np.isfinite(arr).all():
            raise ValueError(f"快照字段 {key} 有无效值，或与点号数量不符。")
    if all(d[k].min()==d[k].max() for k in ("x","y","z")):
        raise ValueError("选中点的位置完全重合，请扩大区段或壁带。")
    lo,hi = meta["s_range"]
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= d["s"].min() <= d["s"].max() <= hi):
        raise ValueError("快照沿程范围与选中点不一致。")
    box = meta["wall_bounds"]
    mode = meta["wall_mode"]
    if mode in {"left","right","custom"}:
        if not isinstance(box,list) or len(box)!=4 or (mode=="custom" and None in box):
            raise ValueError("快照缺少有效的壁带边界。")
        for key,left,right in (("u",box[0],box[1]),("h",box[2],box[3])):
            if ((left is not None and (not math.isfinite(left) or d[key].min()<left))
                    or (right is not None and (not math.isfinite(right) or d[key].max()>right))):
                raise ValueError("快照点超出指定壁带。")
    elif box is not None:
        raise ValueError("全宽或邻管示例不应附加断面框。")


def write_snapshot(part, mask, *, source_path, source_sha256, interval, mode, bounds, directory=None):
    """Publish an NPZ only after the entire captured selection has been checked."""
    if "id" not in part or "intensity" not in part:
        raise ValueError("当前只有抽稀预览，请等待全密度区段载入。")
    ids = np.asarray(part["id"])
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype!=np.bool_ or mask.shape!=ids.shape:
            raise ValueError("壁带筛选与当前区段不一致。")
        if not mask.any():
            raise ValueError("当前壁带没有原始点，请扩大范围或重新框取。")
    elif not len(ids):
        raise ValueError("当前区段没有原始点，请更换区段。")
    take = slice(None) if mask is None else mask
    d = {}
    for key in FIELDS:
        arr = np.asarray(part[{"point_id":"id","source_value":"intensity"}.get(key,key)])
        if arr.ndim!=1 or arr.shape!=ids.shape:
            raise ValueError(f"当前区段的 {key} 与点号数量不符。")
        d[key] = arr[take]
    sha = str(source_sha256)
    d["source_sha256"] = np.array(sha)
    box = None
    if bounds is not None:
        lo_u,hi_u,lo_h,hi_h = map(float,bounds)
        if not (lo_u<=hi_u and lo_h<=hi_h):
            raise ValueError("当前壁带范围为空或无效。")
        box = [None if math.isinf(v) else v for v in (lo_u,hi_u,lo_h,hi_h)]
    source = Path(source_path).absolute()
    sid = uuid.uuid4().hex
    meta = dict(schema_version=1,snapshot_id=sid,source_name=source.name,
                source_path=str(source),source_sha256=sha,s_range=list(map(float,interval)),
                wall_mode=mode,wall_bounds=box,point_count=len(d["point_id"]))
    _check_data(d,meta)
    folder = Path(directory) if directory is not None else SNAPSHOTS
    folder.mkdir(parents=True,exist_ok=True)
    path = folder / f"roi_{sid}.npz"
    tmp = path.with_suffix(".partial")
    try:
        with tmp.open("xb") as fp:
            # Uncompressed for fast interprocess handoff; no pickled Python objects.
            np.savez(fp,**d,meta_json=np.array(json.dumps(meta,ensure_ascii=False,allow_nan=False)))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_snapshot(path):
    """Return (point arrays, metadata); the backend opens no PTS or label file."""
    try:
        with Path(path).open("rb") as stream, np.load(stream,allow_pickle=False) as f:
            d = {key:f[key] for key in (*FIELDS,"source_sha256")}
            meta = json.loads(str(f["meta_json"].item()))
        if not isinstance(meta,dict):
            raise ValueError("缺少快照信息")
        _check_data(d,meta)
    except (KeyError,TypeError,IndexError,ValueError,EOFError,zipfile.BadZipFile) as e:
        raise ValueError(f"不能读取区段快照。{e}") from e
    return d,meta


def discard_snapshot(path):
    """Discard only an unpublished viewer handoff in the workspace snapshot store."""
    p=Path(path)
    if (p.parent.resolve()!=SNAPSHOTS.resolve()
            or not re.fullmatch(r"roi_[0-9a-f]{32}\.npz",p.name)):
        raise ValueError("只能清理本次试验目录内的区段快照。")
    p.unlink(missing_ok=True)


def trial_environment():
    child=os.environ.copy()
    child.update(PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",PYTHONIOENCODING="utf-8",
                 HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",PIP_DISABLE_PIP_VERSION_CHECK="1")
    # Mirror the legacy standalone launcher's project-local caches and temp files.
    for key,sub in {"TEMP":"tmp","TMP":"tmp","TMPDIR":"tmp","XDG_CACHE_HOME":"cache",
                    "PIP_CACHE_DIR":"cache/pip","HF_HOME":"cache/huggingface","TORCH_HOME":"cache/torch",
                    "TORCH_EXTENSIONS_DIR":"cache/extensions","CUDA_CACHE_PATH":"cache/cuda",
                    "TORCHINDUCTOR_CACHE_DIR":"cache/inductor","MPLCONFIGDIR":"cache/matplotlib",
                    "NUMBA_CACHE_DIR":"cache/numba","TRITON_CACHE_DIR":"cache/triton"}.items():
        dest=LAB/sub
        dest.mkdir(parents=True,exist_ok=True)
        child[key]=str(dest)
    for key in ("PYTHONPATH","PYTHONHOME"):
        child.pop(key,None)
    return child


def launch_trial(path,*,return_dir=None):
    """Start the local venv with a literal argument list and no console flash."""
    path=Path(path).resolve(strict=True)
    py = lab_dependency(LAB,"env/Scripts/python.exe")
    script = LAB/"interactive_trial.py"
    for item in (py,script,lab_dependency(LAB,"weights/model.safetensors")):
        if not item.is_file():
            raise FileNotFoundError(f"智能点选环境不完整，请先用人工标注。未找到 {item}")
    flags=getattr(subprocess,"CREATE_NO_WINDOW",0)
    cmd=[str(py),"-B",str(script),"--input",str(path)]
    if return_dir is not None:
        cmd+=["--return-dir",str(Path(return_dir).resolve(strict=True))]
    with path.with_suffix(".log").open("a",encoding="utf-8") as log:
        environment = trial_environment()
        # Resolve relative user overrides once, before changing the child cwd.
        environment["POINT_SAM_WEIGHTS"] = str(lab_dependency(LAB, "weights/model.safetensors").resolve())
        return subprocess.Popen(cmd,cwd=str(ROOT),
                                env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                                creationflags=flags)
