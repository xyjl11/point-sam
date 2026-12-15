"""Point labels indexed by the 1-based PTS data row; independent of the render cache."""

from __future__ import annotations

import hashlib
import json
import math
import operator
import os
import re
import struct
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from threading import RLock

import numpy as np


# V2 and V3.0 use this exact prefix. Existing byte values never move.
LEGACY_LABEL_NAMES = ("未标", "管线", "支架", "箱柜")
V31_LABEL_NAMES = LEGACY_LABEL_NAMES + ("衬砌", "轨道")
LABEL_NAMES = V31_LABEL_NAMES + ("轨枕", "道床")
FACILITY_IDS = tuple(range(1, len(LABEL_NAMES)))
_MAGIC = b"TUNLABEL"
_PREFIX = struct.Struct("<8sI")
_BLOCK = 4 << 20
_PAGED_AT = 32 << 20
_UNDO_BYTES = 64 << 20
_MAX_UNDO = 20


class _PagedLabels:
    """An editable uint8 vector without reserving a byte per source row.

    Empty blocks are absent. Each populated block holds either sorted offsets
    and labels or a dense array. Never map labels.tla itself: replacing a file
    with active mappings would break concurrent writers on Windows.
    """
    def __init__(self, count):
        self.count = count
        self.pages = {}

    def _size(self, key):
        return min(_BLOCK, self.count - key * _BLOCK)

    @staticmethod
    def _groups(idx):
        """Group a request by block, preserving arbitrary order and repetitions."""
        if not idx.size:
            return
        pages = (idx // _BLOCK).astype(np.uint16)
        order = None
        if np.any(pages[1:] < pages[:-1]):
            order = np.argsort(pages, kind="stable")
            pages = pages[order]
        starts = np.r_[0, np.flatnonzero(pages[1:] != pages[:-1]) + 1, pages.size]
        for a, b in zip(starts[:-1], starts[1:]):
            key = int(pages[a])
            rows = slice(a, b) if order is None else order[a:b]
            yield key, rows, idx[rows] - np.uint32(key * _BLOCK)

    def __getitem__(self, idx):
        result = np.zeros(idx.size, np.uint8)
        for key, rows, offsets in self._groups(idx.reshape(-1)):
            page = self.pages.get(key)
            if page is None:
                continue
            if isinstance(page, tuple):
                keys, vals = page
                loc = np.searchsorted(keys, offsets)
                np.minimum(loc, len(keys)-1, out=loc)
                result[rows] = np.where(keys[loc] == offsets, vals[loc], np.uint8(0))
            else:
                result[rows] = page[offsets]
        return result.reshape(idx.shape)

    def __setitem__(self, idx, values):
        """Assign distinct offsets. Stage changes before replacing the live pages."""
        updated = self.pages.copy()
        scalar = np.isscalar(values)
        for key, rows, offsets in self._groups(idx.reshape(-1)):
            page = self.pages.get(key)
            target = values if scalar else values[rows]
            size = self._size(key)
            if isinstance(page, np.ndarray) or len(offsets) > size // 64:
                data = self._expand(key)
                data[offsets] = target
                page = self._compact(data)
            else:
                # Edits and history are sorted. A rollback may be out of order.
                if page is None:
                    keys = np.unique(offsets)
                    vals = np.zeros(len(keys), np.uint8)
                else:
                    old_keys, old_vals = page
                    keys = np.union1d(old_keys, offsets)
                    vals = np.zeros(len(keys), np.uint8)
                    vals[np.searchsorted(keys, old_keys)] = old_vals
                vals[np.searchsorted(keys, offsets)] = target
                keep = vals != 0
                n = np.count_nonzero(keep)
                if n > size // 64:
                    page = np.zeros(size, np.uint8)
                    page[keys] = vals
                else:
                    page = (keys[keep], vals[keep]) if n else None
            if page is None:
                updated.pop(key, None)
            else:
                updated[key] = page
        self.pages = updated

    @staticmethod
    def _compact(data):
        n = np.count_nonzero(data)
        if not n:
            return None
        if n > len(data) // 64:
            return data
        offsets = np.flatnonzero(data != 0).astype(np.uint32)
        return offsets, data[offsets]

    def load_block(self, pos, block):
        page = self._compact(block)
        if page is not None:
            # The reader reuses the same buffer for the following block.
            self.pages[pos // _BLOCK] = page.copy() if page is block else page

    def _expand(self, key):
        page = self.pages.get(key)
        if isinstance(page, np.ndarray):
            return page.copy()
        result = np.zeros(self._size(key), np.uint8)
        if page is not None:
            result[page[0]] = page[1]
        return result

    def any(self):
        return bool(self.pages)

    def blocks(self):
        zero = memoryview(bytes(_BLOCK))
        for pos in range(0, self.count, _BLOCK):
            key = pos // _BLOCK
            page = self.pages.get(key)
            if page is None:
                yield zero[:self._size(key)]
            elif isinstance(page, tuple):
                yield memoryview(self._expand(key))
            else:
                yield memoryview(page)

    def copy(self):
        """Materialize only for the public, detached ndarray export API."""
        result = np.zeros(self.count, np.uint8)
        for key, page in self.pages.items():
            start = key * _BLOCK
            block = result[start:start + self._size(key)]
            if isinstance(page, tuple):
                block[page[0]] = page[1]
            else:
                block[:] = page
        return result


@dataclass(frozen=True)
class _Edit:
    rows: int | np.ndarray
    previous: np.ndarray
    label: int
    before: int
    after: int
    interval: tuple | None
    segments: tuple = ()

    def indices(self, one_based=False):
        if isinstance(self.rows, int):
            start = self.rows + int(one_based)
            return np.arange(start, start + self.previous.size, dtype=np.uint32)
        return self.rows + np.uint32(1) if one_based else self.rows

    @cached_property
    def audit(self):
        """The same edit is logged on assignment, undo and redo."""
        digest = hashlib.sha256()
        counts = np.zeros(len(LABEL_NAMES), dtype=np.int64)
        for start in range(0, self.previous.size, 1 << 18):
            end = min(self.previous.size, start + (1 << 18))
            if isinstance(self.rows, int):
                ids = np.arange(self.rows+1+start, self.rows+1+end, dtype="<u4")
            else:
                ids = (self.rows[start:end] + np.uint32(1)).astype("<u4", copy=False)
            digest.update(ids)
            if self.previous.strides[0]:
                counts += np.bincount(self.previous[start:end], minlength=len(LABEL_NAMES))
        if not self.previous.strides[0]:
            counts[self.previous[0]] = self.previous.size
        return digest.hexdigest(), tuple(counts.tolist())

    @property
    def nbytes(self):
        rows = 4 if isinstance(self.rows, int) else self.rows.nbytes
        return rows + (1 if not self.previous.strides[0] else self.previous.nbytes)


class AnnotationError(ValueError):
    """Invalid source identity, metadata, or label data. Never auto-recover by overwriting."""


class SaveConflict(RuntimeError):
    """Another window changed this project after it was opened."""


def _range(interval):
    if interval is None:
        return None
    if not isinstance(interval, (list, tuple, np.ndarray)) or len(interval) != 2:
        raise AnnotationError("标注工程的区段范围无效。")
    lo, hi = map(float, interval)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise AnnotationError("标注工程的区段范围无效。")
    return lo, hi


@contextmanager
def _writer_lock(path):
    # OS locks are released even if the app exits abnormally. The file remains in place.
    with path.open("a+b") as f:
        if os.fstat(f.fileno()).st_size == 0:
            f.write(b"\0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            lock = lambda: msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            unlock = lambda: msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            lock = lambda: fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            unlock = lambda: fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        try:
            lock()
        except OSError as exc:
            raise SaveConflict("另一个窗口正在保存此工程，请稍后再试。") from exc
        try:
            yield
        finally:
            f.seek(0)
            unlock()


def _replace(temp, target):
    # Windows readers or a scanner may briefly have the previous snapshot open.
    for attempt in range(5):
        try:
            os.replace(temp, target)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.04 * (attempt + 1))


class AnnotationStore:
    """Session editing and atomic snapshot persistence. get() always returns a detached copy."""

    def __init__(self, project_root, fingerprint, count):
        if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", fingerprint):
            raise AnnotationError("需要完整源点云的 SHA-256 指纹，不能在抽样预览上写标签。")
        if isinstance(count, (bool, np.bool_)):
            raise AnnotationError("源点数无效。")
        self.count = operator.index(count)
        if not 0 < self.count <= np.iinfo(np.uint32).max:
            raise AnnotationError("源点数无效。")
        self.fingerprint = fingerprint.lower()
        self.directory = Path(project_root) / "annotations" / self.fingerprint
        self.path = self.directory / "labels.tla"
        self._lock = RLock()
        self._labels = None
        self._generation = None
        self._loaded_meta = None
        self.interval = None
        self._undo = deque()
        self._redo = deque()
        self._undo_bytes = 0
        self._next = self._current = self._saved = 0
        snapshot = self._read(load=True)
        if snapshot is not None:
            self._generation, self.interval, self._labels = snapshot

    @property
    def dirty(self):
        return self._current != self._saved

    @property
    def can_undo(self):
        return bool(self._undo)

    @property
    def can_redo(self):
        return bool(self._redo)

    @property
    def generation(self):
        return self._generation

    @property
    def revision(self):
        return self._current

    def history_info(self, redo=False):
        """Detached source IDs of the next edit, for review locks and navigation."""
        with self._lock:
            history = self._redo if redo else self._undo
            if not history:
                return None
            op = history[-1]
            return dict(ids=op.indices(one_based=True), interval=op.interval, segments=op.segments,
                        class_id=op.label, token=op.after)

    def _validate_ids(self, ids):
        a = np.asarray(ids)
        if a.size and (a.dtype.kind not in "ui" or int(a.min()) < 1 or int(a.max()) > self.count):
            raise AnnotationError("原点号必须是从 1 到当前源点数的整数。")
        return a

    def _indices(self, ids):
        a = self._validate_ids(ids)
        if not a.size:
            return np.empty(a.shape, np.uint32)
        return np.subtract(a, 1, dtype=np.uint32, casting="unsafe")

    def get(self, ids):
        with self._lock:
            if self._labels is None:
                return np.zeros(self._validate_ids(ids).shape, dtype=np.uint8)
            return self._labels[self._indices(ids)]

    def get_snapshot(self, ids):
        """Read a section and its revision together, including across undo/redo."""
        with self._lock:
            return self._current, self.get(ids)

    def export_snapshot(self):
        """Capture committed labels in source-row order, independent of later edits."""
        with self._lock:
            if self._labels is None or not self._labels.any():
                return None
            result = self._labels.copy()
        result.flags.writeable = False
        return result

    def assign(self, ids, label, interval=None, *, segments=()):
        """Apply one undoable operation and return the number of distinct changed points."""
        if isinstance(label, (bool, np.bool_)) or operator.index(label) not in range(len(LABEL_NAMES)):
            raise AnnotationError("未知标注类别。可用类别为" + "、".join(LABEL_NAMES) + "。")
        label = int(label)
        interval = _range(interval)
        segments = tuple(_range(pair) for pair in segments)
        idx = self._indices(ids).reshape(-1)
        if np.any(idx[1:] <= idx[:-1]):
            idx = np.unique(idx)
        with self._lock:
            if not idx.size or (label == 0 and self._labels is None):
                return 0
            if self._labels is None:
                self._labels = (_PagedLabels(self.count) if self.count >= _PAGED_AT
                                else np.zeros(self.count, dtype=np.uint8))
            old = self._labels[idx]
            change = old != label
            if not change.any():
                return 0
            if not change.all():
                idx, old = idx[change], old[change]
            # The usual "fill unlabelled" operation has only one previous value.
            if old.size > 1 and old.min() == old.max():
                old = np.broadcast_to(old[0], old.shape)
            rows = int(idx[0]) if int(idx[-1]) - int(idx[0]) + 1 == len(idx) else idx
            change = _Edit(rows, old, label, self._current, self._next + 1, interval, segments)
            self._labels[idx] = label
            self._redo.clear()
            self._undo.append(change)
            self._undo_bytes += change.nbytes
            while len(self._undo) > 1 and (self._undo_bytes > _UNDO_BYTES or len(self._undo) > _MAX_UNDO):
                self._undo_bytes -= self._undo.popleft().nbytes
            self._next += 1
            self._current = self._next
            return len(idx)

    def undo(self):
        with self._lock:
            if not self._undo:
                return 0
            op = self._undo[-1]
            self._labels[op.indices()] = op.previous
            self._undo.pop()
            self._redo.append(op)
            self._undo_bytes -= op.nbytes
            self._current = op.before
            return op.previous.size

    def redo(self):
        with self._lock:
            if not self._redo:
                return 0
            op = self._redo[-1]
            self._labels[op.indices()] = op.label
            self._redo.pop()
            self._undo.append(op)
            self._undo_bytes += op.nbytes
            self._current = op.after
            return op.previous.size

    def assert_current_generation(self):
        """Check a dialog's base version without hashing the full payload per click.

        Saving still rereads and hashes the previous full snapshot under its file lock.
        """
        with self._lock:
            disk = self._read(load=False, header_only=True)
            if (disk[0] if disk else None) != self._generation:
                raise SaveConflict("磁盘上的标签已变化，请保留本窗口并重新核对版本。")

    def _read(self, load, header_only=False):
        try:
            f = self.path.open("rb")
        except FileNotFoundError:
            return None
        try:
            with f:
                magic, nmeta = _PREFIX.unpack(f.read(_PREFIX.size))
                if magic != _MAGIC or not 0 < nmeta <= 8192:
                    raise AnnotationError("标注文件头损坏或版本不受支持。")
                header = f.read(nmeta)
                if len(header) != nmeta or hashlib.sha256(header).digest() != f.read(32):
                    raise AnnotationError("标注工程元数据校验失败。")
                meta = json.loads(header.decode("utf-8"))
                if not isinstance(meta, dict) or meta.get("version") != 1:
                    raise AnnotationError("标注工程版本不受支持。")
                if meta["source_sha256"] != self.fingerprint or meta["point_count"] != self.count:
                    raise AnnotationError("标注工程的源指纹或点数与当前点云不一致。")
                classes = meta["classes"]
                if classes not in (list(LABEL_NAMES), list(V31_LABEL_NAMES), list(LEGACY_LABEL_NAMES)):
                    raise AnnotationError("标注工程的类别字典不匹配。")
                generation = meta["generation"]
                if not isinstance(generation, str) or not re.fullmatch(r"[0-9a-f]{32}", generation):
                    raise AnnotationError("标注工程的保存版本无效。")
                interval = _range(meta["interval"])
                mode = meta["encoding"]
                if mode not in ("all-zero", "uint8"):
                    raise AnnotationError("标注工程的编码无效。")
                expected = self.count if mode == "uint8" else 0
                if os.fstat(f.fileno()).st_size - f.tell() != expected:
                    raise AnnotationError("逐点标签长度不匹配或文件不完整。")
                if header_only:
                    return generation, interval, None
                data = None
                if load and expected:
                    data = (_PagedLabels(expected) if expected >= _PAGED_AT
                            else np.empty(expected, dtype=np.uint8))
                buffer = memoryview(data if isinstance(data, np.ndarray)
                                    else bytearray(min(expected, _BLOCK)))
                digest = hashlib.sha256()
                pos = 0
                while pos < expected:
                    n = min(_BLOCK, expected-pos)
                    block = buffer[pos:pos+n] if isinstance(data, np.ndarray) else buffer[:n]
                    if f.readinto(block) != n:
                        raise AnnotationError("逐点标签文件读取不完整。")
                    digest.update(block)
                    # Old files cannot silently reinterpret codes introduced after the saved version.
                    array = np.frombuffer(block, np.uint8)
                    top = array.max()
                    if top >= len(classes):
                        raise AnnotationError("逐点标签文件包含未知类别。")
                    if top and isinstance(data, _PagedLabels):
                        data.load_block(pos, array)
                    pos += n
                if digest.hexdigest() != meta["payload_sha256"]:
                    raise AnnotationError("逐点标签内容校验失败，文件可能损坏。")
                if load:
                    self._loaded_meta = meta
                return generation, interval, data
        except (KeyError, TypeError, UnicodeError, json.JSONDecodeError, struct.error, OverflowError) as exc:
            raise AnnotationError("标注工程文件损坏，无法安全读取。") from exc

    def _payload(self):
        if isinstance(self._labels, _PagedLabels):
            yield from self._labels.blocks()
        else:
            yield memoryview(self._labels)

    def save(self, interval=None):
        """Commit labels and viewport together; refuse stale writers, including a deleted snapshot."""
        viewport = _range(interval) if interval is not None else self.interval
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            with _writer_lock(self.directory / "save.lock"):
                disk = self._read(load=False)
                if (None if disk is None else disk[0]) != self._generation:
                    raise SaveConflict("磁盘上的标注已被其他窗口修改或删除。本次未覆盖，请保留当前窗口并核对工程。")
                if self._generation is not None and not self.dirty and viewport == self.interval:
                    return
                generation = uuid.uuid4().hex
                # Canonical empty payload keeps a draft valid after undo to an all-zero project.
                has_labels = self._labels is not None and self._labels.any()
                encoding = "uint8" if has_labels else "all-zero"
                # The previous file was fully verified above, even on a ledger-only
                # save. The in-memory bytes and their checksum are unchanged then.
                if (self._current == self._saved and self._loaded_meta is not None
                        and self._loaded_meta["encoding"] == encoding):
                    checksum = self._loaded_meta["payload_sha256"]
                else:
                    digest = hashlib.sha256()
                    if has_labels:
                        for block in self._payload():
                            digest.update(block)
                    checksum = digest.hexdigest()
                meta = dict(version=1, source_sha256=self.fingerprint, point_count=self.count,
                            generation=generation, interval=viewport, classes=list(LABEL_NAMES),
                            encoding=encoding, payload_sha256=checksum)
                if hasattr(self, "_prepare_save"):
                    self._prepare_save(meta)
                header = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode("utf8")
                if len(header) > 8192:
                    raise AnnotationError("标注工程元数据过大。")
                temp = self.directory / (".writing-" + generation + ".tmp")
                try:
                    with temp.open("xb") as f:
                        f.write(_PREFIX.pack(_MAGIC, len(header)))
                        f.write(header)
                        f.write(hashlib.sha256(header).digest())
                        if has_labels:
                            for block in self._payload():
                                f.write(block)
                        f.flush()
                        os.fsync(f.fileno())
                    _replace(temp, self.path)
                finally:
                    temp.unlink(missing_ok=True)
                self._generation = generation
                self._loaded_meta = meta
                self.interval = viewport
                self._saved = self._current
