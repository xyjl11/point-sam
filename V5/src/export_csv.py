"""Publish confirmed labels with the exact four source PTS tokens for each point."""
from __future__ import annotations

import codecs
from dataclasses import dataclass
from datetime import datetime
import hashlib
import math
import operator
import os
from pathlib import Path
import re
import time
import uuid

import numpy as np

from .annotations import FACILITY_IDS, LABEL_NAMES


_CHUNK = 4 << 20
_BLANK_AFTER_LF = re.compile(rb"\n[ \t\v\f\r]*(?:\n|\Z)")
_HEADER = re.compile(rb"[ \t]*[0-9]+[ \t]*(?:\r?\n)?")
CSV_NAME = "仅已标点.csv"
DICTIONARY_NAME = "类别字典.csv"


class ExportCancelled(InterruptedError):
    """A cancellation requested before the files were published."""


@dataclass(frozen=True)
class ExportResult:
    directory: Path
    csv_path: Path
    dictionary_path: Path
    count: int
    class_counts: dict[int, int]
    csv_sha256: str = ""


def _checked_fields(line, row):
    fields = line.split()
    if len(fields) != 4:
        raise ValueError(f"PTS 第 {row+1} 行应有四列，实际为 {len(fields)} 列。")
    try:
        nums = [float(token) for token in fields]
        if not all(map(math.isfinite, nums)) or any(b"_" in token for token in fields):
            raise ValueError
        if not nums[3].is_integer() or not -(2**31) <= nums[3] < 2**31:
            raise ValueError
    except ValueError as exc:
        raise ValueError(f"PTS 第 {row+1} 行不是有效的 XYZ 与有符号整数第四列。") from exc
    return fields


def _file_stat(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def export_labeled_points(source, labels, fingerprint, point_count, export_root, *,
                          progress=None, cancelled=None):
    """Write one new result directory, visible under its final name only on success.

    All bytes, including header, whitespace and unselected rows, feed SHA-256.
    The supplied hash is the validated full import's hash. Sparse selections
    therefore need not parse the coordinates of millions of unselected rows.
    """
    def check_cancel():
        if cancelled is not None and cancelled():
            raise ExportCancelled("已取消导出，未生成结果。")

    check_cancel()
    source, root = Path(source), Path(export_root)
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", fingerprint):
        raise ValueError("缺少已校验源文件的完整 SHA-256 指纹。")
    if isinstance(point_count, (bool, np.bool_)) or not 1 <= operator.index(point_count) < 2**32:
        raise ValueError("点云原始点数无效。")
    if labels is not None:
        labels = np.asarray(labels)
        if labels.dtype != np.uint8 or labels.shape != (point_count,):
            raise ValueError("逐点标签的类型或点数与源点云不一致。")
        if labels.flags.writeable:
            labels = labels.copy()
        if labels.max() >= len(LABEL_NAMES):
            raise ValueError("逐点标签中含有未知类别。")
    total = 0 if labels is None else int(np.count_nonzero(labels))
    if not total:
        raise ValueError("没有已确认的标注点。请先选择点并确认赋类，再导出。")
    check_cancel()
    suffix = uuid.uuid4().hex
    result_dir = root / f"{source.stem[:64]}_仅已标点_{datetime.now():%Y%m%d_%H%M%S}_{suffix[:10]}"
    staging = root / (".export-" + suffix + ".tmp")
    counts = dict.fromkeys(FACILITY_IDS, 0)
    row_ends = {i: f",{i},{LABEL_NAMES[i]}\r\n".encode("utf-8") for i in counts}
    root.mkdir(parents=True, exist_ok=True)
    staging.mkdir()
    published = False
    try:
        digest = hashlib.sha256()
        rows = written = 0
        with source.open("rb") as raw, (staging / CSV_NAME).open("xb", buffering=256*1024) as out:
            signature = _file_stat(os.fstat(raw.fileno()))
            header = raw.readline(128)
            if len(header) == 128 or not _HEADER.fullmatch(header) or int(header) != point_count:
                raise ValueError("源 PTS 表头点数与标注工程不符。")
            digest.update(header)
            csv_digest = hashlib.sha256()
            def write_record(data):
                out.write(data)
                csv_digest.update(data)
            write_record(codecs.BOM_UTF8 + b"point_id,x,y,z,source_value,class_id,class_name\r\n")
            if progress:
                progress(0., "正在读取原始 PTS，核对点号及源文件指纹…")
            last_report = 0.
            while True:
                check_cancel()
                blob = raw.read(_CHUNK)
                if not blob:
                    break
                if not blob.endswith(b"\n"):
                    tail = raw.readline(1 << 20)
                    if len(tail) == 1 << 20 and not tail.endswith(b"\n"):
                        raise ValueError("源 PTS 含有超过长度限制的行。")
                    blob += tail
                digest.update(blob)
                # Import gives each physical data row one ID and rejects blank
                # rows. Never skip a blank and silently shift subsequent IDs.
                last = len(blob) - int(blob.endswith(b"\n"))
                first_lf = blob.find(b"\n")
                if (not blob[:first_lf if first_lf >= 0 else last].strip()
                        or _BLANK_AFTER_LF.search(blob, 0, last)):
                    raise ValueError(f"源 PTS 第 {rows+2} 行起的数据块含空行。")
                n = blob.count(b"\n") + int(last == len(blob))
                if rows + n > point_count:
                    raise ValueError("源 PTS 数据行数超过表头点数。")
                idx = np.flatnonzero(labels[rows:rows+n])
                if len(idx):
                    nl = np.flatnonzero(np.frombuffer(blob, np.uint8) == 10)
                    for j, local in enumerate(idx):
                        if not j % 4096:
                            check_cancel()
                        i = int(local)
                        start = int(nl[i-1])+1 if i else 0
                        stop = int(nl[i]) if i < len(nl) else len(blob)
                        point_id = rows+i+1
                        fields = _checked_fields(blob[start:stop], point_id)
                        kind = int(labels[point_id-1])
                        write_record(str(point_id).encode("ascii")+b","+b",".join(fields)+row_ends[kind])
                        counts[kind] += 1
                    written += len(idx)
                rows += n
                now = time.monotonic()
                if progress and now-last_report >= .12:
                    progress(min(.99, raw.tell()/max(signature[2],1)*.99),
                             f"已核对 {rows:,} / {point_count:,} 个原点，已写 {written:,} 个已标点")
                    last_report = now
            if rows != point_count or written != total:
                raise ValueError(f"点数不符。原始数据 {rows:,} 行，应有 {point_count:,} 行。")
            if digest.hexdigest() != fingerprint.lower() or _file_stat(source.stat()) != signature:
                raise ValueError("原始 PTS 与工程指纹不一致或导出期间源文件发生变化，未发布结果。")
            out.flush()
            os.fsync(out.fileno())
        with (staging / DICTIONARY_NAME).open("x", encoding="utf-8-sig", newline="") as d:
            d.write("class_id,class_name\r\n")
            for i, name in enumerate(LABEL_NAMES):
                d.write(f"{i},{name}\r\n")
            d.flush()
            os.fsync(d.fileno())
        if progress:
            progress(1., "源文件和导出点数核对完成。")
        check_cancel()
        staging.rename(result_dir)
        published = True
        return ExportResult(result_dir, result_dir/CSV_NAME, result_dir/DICTIONARY_NAME, written, counts,
                            csv_digest.hexdigest())
    finally:
        if not published:
            for name in (CSV_NAME, DICTIONARY_NAME):
                (staging/name).unlink(missing_ok=True)
            staging.rmdir()
