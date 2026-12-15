"""Local Point-SAM dependencies. Keep the viewer completely independent of torch."""
import hashlib
import os
import re
from pathlib import Path

OFFICIAL_SHA256 = "bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2"
_OVERRIDES = {"env/Scripts/python.exe": "POINT_SAM_PYTHON",
              "weights/model.safetensors": "POINT_SAM_WEIGHTS"}


def lab_dependency(lab, relative):
    lab = Path(lab)
    variable = _OVERRIDES.get(Path(relative).as_posix())
    if variable and os.environ.get(variable):
        return Path(os.environ[variable]).expanduser().resolve()
    local = lab / relative
    if local.is_file() or lab.parent.name not in ("V2", "V3", "V4", "V5"):
        return local
    archived = lab.parent.parent / "V1" / "point_sam_lab" / relative
    return archived if archived.is_file() else local


def verify_checkpoint(path):
    """Validate in the inference worker so checksum I/O never blocks Tk."""
    expected = os.environ.get("POINT_SAM_SHA256", OFFICIAL_SHA256).strip().lower()
    if not re.fullmatch("[a-f0-9]{64}", expected):
        raise ValueError("POINT_SAM_SHA256 需要 64 位十六进制 SHA-256。")
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError("Point-SAM 权重 SHA-256 校验失败。请核对模型文件，仍可在主窗口手工标注。")
    return expected


def choose_device(cuda, requested="auto"):
    """Default to a visible CUDA device with the most free memory."""
    requested = str(requested or "auto").lower().strip()
    if requested == "cpu":
        return "cpu"
    count = cuda.device_count() if cuda.is_available() else 0
    if count == 0:
        raise RuntimeError("没有可用 CUDA 显卡，请在主窗口使用圈选或双图框选。")
    if requested in ("auto", "cuda"):
        if count == 1:
            return "cuda:0"
        free = {}
        for i in range(count):
            try:
                free[i] = cuda.mem_get_info(i)[0]
            except (RuntimeError, OSError):
                continue
        best = max(free, key=free.get) if free else 0
        return f"cuda:{best}"
    if not re.fullmatch(r"cuda:[0-9]+", requested) or int(requested[5:]) >= count:
        raise ValueError(f"设备 {requested} 不可用。请将 POINT_SAM_DEVICE 改为 auto 或使用手工标注。")
    return requested
