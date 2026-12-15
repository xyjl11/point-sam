"""Export a separate PTS minus verified original point IDs. No label writes."""
from __future__ import annotations

import codecs
from datetime import datetime
import hashlib
import json
import operator
import os
from pathlib import Path
import re
import tempfile
import time
import uuid

import numpy as np

from .export_csv import ExportCancelled, _BLANK_AFTER_LF, _HEADER, _file_stat

PTS_NAME = "清洁点云.pts"
EXCLUDED_NAME = "剔除点号.csv"
MANIFEST_NAME = "清洁清单.json"
_CHUNK = 4 << 20


def _excluded_ids(excluded, count):
    ids = np.asarray(excluded)
    if ids.ndim != 1 or not ids.size:
        raise ValueError("请先复核并确定要剔除的原始点号。")
    if (ids.dtype.kind not in "iu" or int(ids[0]) < 1 or int(ids[-1]) > count
            or np.any(ids[1:] <= ids[:-1])):
        raise ValueError("剔除点号必须是源文件范围内严格递增、无重复的原始整数点号。")
    if len(ids) == count:
        raise ValueError("剔除后没有保留点，请检查去噪范围。")
    return ids.astype(np.uint32, copy=True)


def _retained(blob, n, remove):
    """Select complete physical lines by zero-based block row, preserving every byte."""
    if not len(remove):
        return blob
    if n == len(remove):
        return b""
    raw = np.frombuffer(blob, np.uint8)
    offsets = np.empty(n + 1, dtype=np.intp)
    offsets[0], offsets[-1] = 0, len(blob)
    offsets[1:-1] = np.flatnonzero(raw == 10)[:n-1] + 1
    # Sparse edits need a handful of contiguous copies. For a dense mask,
    # expand the row selection to the bounded byte block using NumPy.
    if len(remove) < 128:
        pieces = []
        start = 0
        view = memoryview(blob)
        for row in remove:
            pieces.append(view[start:offsets[row]])
            start = offsets[row+1]
        pieces.append(view[start:])
        return b"".join(pieces)
    keep = np.ones(n, dtype=bool)
    keep[remove] = False
    return raw[np.repeat(keep, np.diff(offsets))].tobytes()


def _write(out, digest, blob):
    out.write(blob)
    digest.update(blob)


def _verify(path, expected_sha, rows, header, stop):
    digest = hashlib.sha256()
    seen = 0
    last = b""
    with path.open("rb") as f:
        line = f.readline(128)
        if line != header:
            raise ValueError(f"{path.name} 表头复核失败。")
        digest.update(line)
        while blob := f.read(_CHUNK):
            stop()
            digest.update(blob)
            seen += blob.count(b"\n")
            last = blob[-1:]
    if seen + int(last not in (b"", b"\n")) != rows or digest.hexdigest() != expected_sha:
        raise ValueError(f"{path.name} 摘要或行数复核失败。")


def export_clean(source, fingerprint, point_count, excluded, export_root, *,
                 progress=None, cancelled=None) -> Path:
    """Stream the original PTS and a sorted list of excluded one-based source IDs.

    All source bytes are hashed, including excluded rows. The distinct output
    directory becomes visible under its final name only after readback.
    """
    def stop():
        if cancelled is not None and cancelled():
            raise ExportCancelled("已取消清洁点云导出。")

    def update(fraction, message):
        stop()
        if progress is not None:
            progress(fraction, message)
        stop()

    stop()
    if not isinstance(fingerprint, str) or not re.fullmatch("[0-9a-fA-F]{64}", fingerprint):
        raise ValueError("请提供已校验源文件的 SHA-256 指纹。")
    if isinstance(point_count, (bool, np.bool_)) or not 1 <= operator.index(point_count) < 2**32:
        raise ValueError("原始点数无效。")
    count = int(point_count)
    ids = _excluded_ids(excluded, count)
    kept = count - len(ids)
    source, root = Path(source), Path(export_root)
    signature = _file_stat(source.stat())
    update(0., "正在核对原始 PTS 和剔除点号…")
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final = root/f"{source.stem[:36]}_清洁_{stamp}_{uuid.uuid4().hex[:10]}"
    original, clean, excluded_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix=".clean-", dir=root) as tmp:
        stage = Path(tmp)/"checked"
        stage.mkdir()
        rows = cursor = 0
        report_at = 0.
        with source.open("rb") as src, (stage/PTS_NAME).open("xb") as out, (stage/EXCLUDED_NAME).open("xb") as table:
            header = src.readline(128)
            if len(header) == 128 or not _HEADER.fullmatch(header) or int(header) != count:
                raise ValueError("PTS 表头与原始点数不一致。")
            original.update(header)
            new_header = str(kept).encode("ascii") + (b"\r\n" if header.endswith(b"\r\n") else b"\n")
            id_header = codecs.BOM_UTF8 + b"point_id\r\n"
            _write(out, clean, new_header)
            _write(table, excluded_hash, id_header)
            while blob := src.read(_CHUNK):
                stop()
                if not blob.endswith(b"\n"):
                    tail = src.readline(1 << 20)
                    if len(tail) == 1 << 20 and not tail.endswith(b"\n"):
                        raise ValueError("源 PTS 行过长。")
                    blob += tail
                original.update(blob)
                last = len(blob) - int(blob.endswith(b"\n"))
                first = blob.find(b"\n")
                if (not blob[:first if first >= 0 else last].strip()
                        or _BLANK_AFTER_LF.search(blob, 0, last)):
                    raise ValueError(f"原始点号 {rows+1} 起的 PTS 数据块含空行。")
                n = blob.count(b"\n") + int(last == len(blob))
                if rows+n > count:
                    raise ValueError("源 PTS 行数超过原始点数。")
                end = int(ids.searchsorted(np.uint32(rows+n), side="right"))
                remove = ids[cursor:end].astype(np.intp) - (rows+1)
                _write(out, clean, _retained(blob, n, remove))
                for pos in range(cursor, end, 65536):
                    stop()
                    group = ids[pos:min(pos+65536, end)].tolist()
                    _write(table, excluded_hash, ("\r\n".join(map(str, group)) + "\r\n").encode("ascii"))
                rows += n
                cursor = end
                if time.monotonic() >= report_at:
                    report_at = time.monotonic() + .12
                    update(min(.8, .8*src.tell()/max(1, signature[2])),
                           f"已核对 {rows:,} / {count:,} 点，保留 {rows-cursor:,} 点")
            if rows != count or cursor != len(ids):
                raise ValueError("源 PTS 点数与工程不匹配。")
            if original.hexdigest() != fingerprint.lower():
                raise ValueError("源 PTS 指纹已变化，未生成清洁副本。")
            for f in (out, table):
                f.flush()
                os.fsync(f.fileno())
        update(.81, "回读清洁 PTS，复核点数和摘要…")
        _verify(stage/PTS_NAME, clean.hexdigest(), kept, new_header, stop)
        update(.96, "回读剔除点号清单…")
        _verify(stage/EXCLUDED_NAME, excluded_hash.hexdigest(), len(ids), id_header, stop)
        report = dict(
            schema=1, created=datetime.now().astimezone().isoformat(timespec="seconds"),
            source=source.name, source_sha256=original.hexdigest(), source_points=count,
            clean_points=kept, excluded_points=len(ids),
            files={PTS_NAME:clean.hexdigest(), EXCLUDED_NAME:excluded_hash.hexdigest()},
            point_id_mapping=(
                "点号均从表头后一行的 1 开始。剔除点号.csv 按升序记录原文件点号。"
                "保留点的新点号等于原点号减去比它小的剔除点数。"
                "反查时按原顺序跳过剔除点，第 j 个保留点对应清洁文件点号 j。"
                "清洁副本已重新编号，不能直接套用原文件标签。"))
        with (stage/MANIFEST_NAME).open("x", encoding="utf-8") as meta:
            json.dump(report, meta, indent=2, ensure_ascii=False)
            meta.flush()
            os.fsync(meta.fileno())
        update(1., f"已复核清洁点云，保留 {kept:,} 点，剔除 {len(ids):,} 点。")
        if _file_stat(source.stat()) != signature:
            raise ValueError("导出期间源 PTS 已变化，未生成清洁副本。")
        stage.rename(final)
    return final
