"""Write one training sample from a single pass over transformed point blocks."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np


_DTYPES = {"xyz": np.dtype("<f8"), "class_id": np.dtype("u1"),
           "point_id": np.dtype("<u4"), "intensity": np.dtype("<i4")}
_IO_BYTES = 1 << 20
_TEXT_ROWS = 8192


def _shape(name, count):
    return (count, 3) if name == "xyz" else (count,)


def _columns(block):
    values = {name: np.asarray(block[name]) for name in _DTYPES}
    count = values["point_id"].size
    for name, dtype in _DTYPES.items():
        array = values[name]
        if array.shape != _shape(name, count) or array.dtype != dtype:
            raise ValueError(f"训练样本的 {name} 形状或数据类型与约定不符。")
    if not np.isfinite(values["xyz"]).all():
        raise ValueError("训练样本含无效坐标。")
    if np.any(values["class_id"] > 7):
        raise ValueError("训练样本的类别编号须在 0 至 7 之间。")
    if np.any(values["point_id"] == 0):
        raise ValueError("训练样本的原始点号须从 1 开始。")
    return count, values


def _archive(out, streams, count, check):
    # The final shapes are known only after consuming all input blocks. Each
    # column becomes one ordinary C-order .npy member, including beyond 4 GiB.
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name, stream in streams.items():
            check()
            stream.seek(0)
            dtype = _DTYPES[name]
            with archive.open(name + ".npy", "w", force_zip64=True) as member:
                np.lib.format.write_array_header_1_0(member, {
                    "descr": np.lib.format.dtype_to_descr(dtype),
                    "fortran_order": False, "shape": _shape(name, count)})
                while data := stream.read(_IO_BYTES):
                    check()
                    member.write(data)
            stream.close()


def _text_files(pts, csv, streams, count, check):
    pts.write(f"{count}\n".encode("ascii"))
    csv.write(b"row_id,point_id,class_id\n")
    for stream in streams.values():
        stream.seek(0)
    for start in range(0, count, _TEXT_ROWS):
        check()
        n = min(_TEXT_ROWS, count-start)
        # Python's float repr round-trips binary64, including signed zero.
        def read(name):
            shape = _shape(name, n)
            buf = streams[name].read(n * (3 if name == "xyz" else 1) * _DTYPES[name].itemsize)
            return np.frombuffer(buf, dtype=_DTYPES[name]).reshape(shape).tolist()

        text = "".join(f"{x!r} {y!r} {z!r} {intensity}\n"
                       for (x, y, z), intensity in zip(read("xyz"), read("intensity")))
        pts.write(text.encode("ascii"))
        labels = zip(read("point_id"), read("class_id"))
        csv.write("".join(f"{i},{pid},{label}\n"
                          for i, (pid, label) in enumerate(labels, start+1)).encode("ascii"))


def _digest(path, check):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(_IO_BYTES):
            check()
            h.update(data)
    return h.hexdigest()


def write_sample(path, blocks, *, pts=False, cancelled=None) -> dict:
    """Write one .npz in a caller-owned staging directory, optionally with .pts/.csv.

    Iteration order defines the output rows. Point IDs refer to the source PTS,
    while CSV row IDs refer to the new PTS. Both are one-based. The caller owns
    publication of the finished dataset and manifest.
    """
    def check():
        if cancelled is not None and cancelled():
            raise InterruptedError("已取消训练样本导出。")

    check()
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("训练样本路径必须以 .npz 结尾。")
    targets = [path]
    if pts:
        targets.extend((path.with_suffix(".pts"), path.with_suffix(".csv")))
    for target in targets:
        if os.path.lexists(target):
            raise FileExistsError(f"目标文件已存在，未覆盖 {target.name}。")

    counts = np.zeros(8, dtype=np.int64)
    total = 0
    with ExitStack() as rollback:
        def create(target):
            # Exclusive creation also handles a destination appearing after
            # preflight. Only files this invocation actually created are removed.
            f = target.open("xb")
            rollback.callback(target.unlink, missing_ok=True)
            return f

        with ExitStack() as scratch:
            streams = {key: scratch.enter_context(tempfile.TemporaryFile(dir=path.parent))
                       for key in _DTYPES}
            for block in blocks:
                check()
                n, values = _columns(block)
                if not n:
                    continue
                total += n
                if pts and total > 2**32-1:
                    raise ValueError("输出点数超过 PTS 可重新载入的范围。")
                counts += np.bincount(values["class_id"], minlength=8)
                for key, stream in streams.items():
                    stream.write(memoryview(np.ascontiguousarray(values[key])).cast("B"))
                check()
            check()
            if total == 0:
                raise ValueError("没有可导出的训练样本点。")
            if pts:
                with create(targets[1]) as points, create(targets[2]) as table:
                    _text_files(points, table, streams, total, check)
            check()
            with create(path) as out:
                _archive(out, streams, total, check)

        files = {target.name: _digest(target, check) for target in targets}
        check()
        rollback.pop_all()
    return {"count": total, "counts": counts.tolist(), "files": files}
