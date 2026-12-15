"""V3 review ledger. Immutable sidecars are committed by the labels.tla replacement."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np

from .annotations import AnnotationError, AnnotationStore, SaveConflict, LABEL_NAMES, _PagedLabels, _range
from .alignment import frame_at
from .side_detail import wall_mask
from .denoise import subset

STATES = ("标注中", "待复核", "通过", "退回")
SPEC = "十号线七类设施 · 试行 0.3"
MODES = ("section", "example", "left", "right", "custom")


def _valid_category(value, classes=LABEL_NAMES, *, allow_clear=False):
    return (isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
            and (0 if allow_clear else 1) <= value < len(classes))


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _immutable(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise AnnotationError("审核附件发生变化，拒绝覆盖。")
        return
    tmp = path.with_name("." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def anchor(cloud, interval):
    return [float(x) for x in frame_at(cloud.alignment, sum(interval) / 2)[0]]


def relocate(cloud, xyz, interval):
    s = float(cloud.project_xyz(*(np.array([x]) for x in xyz))[0][0])
    r = (interval[1] - interval[0]) / 2
    return s-r, s+r


def make_scope(cloud, interval, mode="section", region=None):
    lo, hi = _range(interval)
    if mode == "overview":
        mode = "section"
    if mode not in MODES or (mode == "custom" and (region is None or len(region) != 4)):
        raise ValueError("请选择有效壁带。")
    return dict(interval=[lo, hi], mode=mode, box=list(map(float, region)) if mode=="custom" else None,
                alignment=cloud.alignment_hash, anchor=anchor(cloud, (lo, hi)),
                last=hi >= cloud.s_range[1])


def core_mask(scope, part, cloud):
    if scope["alignment"] != cloud.alignment_hash:
        raise ValueError("坐标模型已改变，请重新划定任务范围。")
    lo, hi = scope["interval"]
    s = part["s"]
    keep = (s >= lo) & ((s <= hi) if scope["last"] else (s < hi))
    if scope["mode"] == "example":
        from .viewer import _side_wall_mask
        band = _side_wall_mask(part)
    else:
        width = cloud.alignment.get("quality", {}).get("median_section_width")
        band = wall_mask(part, scope["mode"], scope["box"], width)
    if band is not None:
        keep &= band
    return keep


def scoped_ids(scope, part, cloud, store, category):
    ids = part["id"][core_mask(scope, part, cloud)]
    if not ids.size:
        raise ValueError("任务范围没有原始点，不能判定为已查无目标。")
    return np.unique(ids[store.get(ids) == category])


class ReviewStore(AnnotationStore):
    """One writer, one generation. A failed write cannot publish a partial review."""
    def __init__(self, root, fingerprint, count):
        self._extra_dirty = False
        self.cloud = None
        self.alignment_changed = False
        self._locked = None
        self.actor = ""
        super().__init__(root, fingerprint, count)
        self.folder = self.directory / "review"
        self.book = dict(schema=1, source=fingerprint, tasks=[], drafts=[], log=[], alignment=None)
        meta = self._loaded_meta or {}
        if "review_sha256" in meta:
            try:
                raw = (self.folder / (self.generation + ".json")).read_bytes()
                if sha(raw) != meta["review_sha256"]:
                    raise AnnotationError("任务记录校验失败。")
                book = json.loads(raw)
                if (book["schema"] != 1 or book["source"] != self.fingerprint or
                        book["generation"] != self.generation or book["payload"] != meta["payload_sha256"]):
                    raise AnnotationError("任务与标签不属于同一版本。")
                self.book = book
                for draft in self.drafts:
                    if not _valid_category(draft["category"], meta["classes"], allow_clear=True):
                        raise AnnotationError("草稿类别异常。")
                for task in self.tasks:
                    if task["status"] not in STATES or not _valid_category(task["category"], meta["classes"]):
                        raise AnnotationError("任务状态或类别异常。")
                    if task["kind"] not in ("区段", "追踪目标", "自动预标"):
                        raise AnnotationError("任务类型异常。")
                    if task["status"] == "通过":
                        ids = self.ids(task["points"])
                        if np.any(self.get(ids) != task["category"]) or task.get("doubt"):
                            raise AnnotationError("已审点与标签不一致。")
            except (OSError, TypeError, KeyError, ValueError) as exc:
                raise AnnotationError(f"无法验证审核附件，请恢复完整工程。{exc}") from exc

    @property
    def dirty(self):
        return self._extra_dirty or super().dirty

    @property
    def tasks(self):
        return self.book["tasks"]

    @property
    def drafts(self):
        return self.book["drafts"]

    def bind(self, cloud):
        if self.fingerprint != cloud.fingerprint or self.count != cloud.count:
            raise AnnotationError("审核工程和当前点云不匹配。")
        self.cloud = cloud
        ref = self.book.get("noise")
        excluded = self.ids(ref) if ref else np.empty(0,np.uint32)
        if self.get(excluded).any():
            raise AnnotationError("去噪范围包含已标点，请核查工程版本。")
        cloud.excluded_ids = excluded
        old = self.book.get("alignment")
        if old and old != cloud.alignment_hash:
            self.alignment_changed = True
            for t in self.tasks:
                t.update(status="退回", reason="坐标模型已变，请按原锚点检查并重新划定范围。")
            self.touch("坐标模型变化，原审核已失效")
            if self.interval and self.book.get("anchor"):
                self.interval = relocate(cloud, self.book["anchor"], self.interval)
        self.book["alignment"] = cloud.alignment_hash
        return self.interval

    def touch(self, action, task=None, **details):
        self._extra_dirty = True
        self.book["log"].append(dict(at=now(), action=action, task=task, **details))

    def _prepare_save(self, meta):
        # Preserve the previous generation if a linked file is missing or damaged.
        if self.book.get("noise") and self.get(self.ids(self.book["noise"])).any():
            raise AnnotationError("去噪记录与已标点冲突。")
        for t in self.tasks:
            if t["status"] in ("通过","待复核"):
                checked = self.ids(t["points"])
                if np.any(self.get(checked) != t["category"]):
                    raise AnnotationError("审核点已变化，请先退回。")
        self.book.update(generation=meta["generation"], payload=meta["payload_sha256"])
        if self.cloud is not None and meta["interval"] is not None:
            self.book["anchor"] = anchor(self.cloud, meta["interval"])
        raw = encode(self.book)
        _immutable(self.folder / (meta["generation"] + ".json"), raw)
        meta["review_sha256"] = sha(raw)

    def save(self, interval=None):
        with self._lock:
            super().save(interval)
            self._extra_dirty = False

    def check_current(self):
        saved = self._read(load=False)
        if self.dirty or not saved or saved[0] != self.generation:
            raise SaveConflict("当前版本未保存或磁盘版本已变化，请先核对并保存。")

    def points(self, ids):
        ids = self._validate_ids(ids).reshape(-1).astype("<u4", copy=True)
        if np.any(ids[1:] <= ids[:-1]):
            ids = np.unique(ids)
        raw = memoryview(ids).cast("B")
        digest = sha(raw)
        _immutable(self.folder / (digest + ".ids"), raw)
        return dict(count=len(ids), sha256=digest)

    def ids(self, ref):
        digest = ref["sha256"]
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise AnnotationError("无效的审核点集指纹。")
        raw = (self.folder / (digest + ".ids")).read_bytes()
        if len(raw) != ref["count"]*4 or sha(raw) != digest:
            raise AnnotationError("审核或草稿点集已损坏。")
        ids = np.frombuffer(raw, "<u4")
        self._validate_ids(ids)
        if np.any(ids[1:] <= ids[:-1]):
            raise AnnotationError("点号次序或唯一性异常。")
        return ids

    @property
    def lock_token(self):
        return tuple(t["points"]["sha256"] for t in self.tasks if t["status"] == "通过")

    def locked(self, ids):
        # A few targets on a large scan need only their sorted IDs. For dense
        # linings use one bit per point, adding new sets incrementally. Returning
        # a task rebuilds the union so overlapping approved sets remain locked.
        current={t["points"]["sha256"]:t["points"] for t in self.tasks if t["status"]=="通过"}
        if not current:
            self._locked=None
            return np.zeros(np.shape(ids), bool)
        total = sum(entry["count"] for entry in current.values())
        sparse = total <= self.count // 64
        if (self._locked is None or not self._locked[0].issubset(current)
                or sparse != (self._locked[1].dtype == np.uint32)):
            self._locked = (set(), np.empty(0, np.uint32)) if sparse else (
                set(), np.zeros((self.count+7)//8, dtype=np.uint8))
        loaded,bits=self._locked
        pending = current.keys()-loaded
        if sparse:
            query = self._validate_ids(ids)
            if pending:
                additions = [self.ids(current[k]) for k in pending]
                bits = np.unique(np.concatenate([bits, *additions]))
                self._locked = (set(current), bits)
            return subset(bits, query)
        for key in pending:
            approved = self.ids(current[key])
            for start in range(0, len(approved), 1 << 18):
                loc = approved[start:start+(1 << 18)] - np.uint32(1)
                np.bitwise_or.at(bits,loc>>3,(1<<(loc&7)).astype(np.uint8))
            loaded.add(key)
        loc=self._indices(ids)
        return (bits[loc>>3]&(1<<(loc&7)))!=0

    def _scope_additions(self, ids, target, interval):
        """A full category review also covers absence. Keep exact tracks independent."""
        affected = []
        if not self.tasks or self.cloud is None or not len(ids):
            return affected
        for t in self.tasks:
            if t["status"] not in ("通过","待复核") or t["kind"] != "区段":
                continue
            a,b = t["scope"]["interval"]
            if interval and (interval[0] > b or interval[1] < a):
                continue
            if np.isscalar(target):
                if target != t["category"]:
                    continue
                subset = ids
            else:
                subset = ids[target == t["category"]]
                if not subset.size:
                    continue
            part = self.cloud.section(a,b)
            within = part["id"][core_mask(t["scope"], part, self.cloud)]
            if not np.isin(subset,within).any():
                continue
            if t["status"] == "通过":
                raise AnnotationError(f"将改变已通过任务“{t['name']}”的同类点集，请先退回。")
            affected.append(t)
        return affected

    def assign(self, ids, label, interval=None, *, segments=()):
        ids = np.asarray(ids)
        if subset(getattr(self.cloud,"excluded_ids",None),ids).any():
            raise AnnotationError("选择中有已隐藏的噪点。请先还原去噪。")
        changes = self.get(ids) != label
        if np.any(self.locked(ids) & changes):
            raise AnnotationError("选区含已审点，先退回对应任务。")
        affected = self._scope_additions(ids if changes.all() else ids[changes], label, _range(interval))
        n = super().assign(ids, label, interval, segments=segments)
        if n:
            self._event("赋类", self._undo[-1])
            for t in affected:
                self.return_task(t, "区段新增同类点，需重新送审。")
            self._check_submissions()
        return n

    def _event(self, name, op):
        # Record diagnostics in the next saved ledger. An exact undo to the last
        # saved state must not force a redundant disk save.
        fingerprint, counts = op.audit
        self.book["log"].append(dict(
            at=now(), action=name, operator=self.actor, interval=op.interval, segments=op.segments,
            number=op.previous.size, ids_sha256=fingerprint, original_counts=list(counts), assigned_class=op.label))

    def _history(self, redo):
        history = self._redo if redo else self._undo
        if not history:
            return 0
        op = history[-1]
        excluded = getattr(self.cloud, "excluded_ids", None)
        affected = []
        if self.tasks or excluded is not None and len(excluded):
            ids = op.indices(one_based=True)
            if subset(excluded, ids).any():
                raise AnnotationError("此操作包含当前隐藏的噪点，先还原去噪再操作。")
            if self.locked(ids).any():
                raise AnnotationError("该操作包含已审核点，请先退回对应任务。")
            target = op.label if redo else op.previous
            if not redo and not target.strides[0]:
                target = target[0]
            affected = self._scope_additions(ids, target, op.interval)
            del ids
        n = super().redo() if redo else super().undo()
        if n:
            self._event("重做" if redo else "撤销", (self._undo if redo else self._redo)[-1])
            for t in affected:
                self.return_task(t, "区段新增同类点，需重新送审。")
            self._check_submissions()
        return n

    def undo(self):
        return self._history(False)

    def redo(self):
        return self._history(True)

    def _check_submissions(self):
        for t in self.tasks:
            if t["status"] != "待复核":
                continue
            try:
                if np.any(self.get(self.ids(t["points"])) != t["category"]):
                    self.return_task(t, "提交的点已变化，需重新送审。")
            except (OSError, ValueError):
                self.return_task(t, "送审附件校验失败，请重划范围并重新送审。")

    def create(self, scope, category, name, operator, *, exact_ids=None, kind=None):
        if not _valid_category(category) or not operator.strip():
            raise ValueError("请填写标注员并选择设施类别。")
        if kind is None:
            kind = "区段" if exact_ids is None else "追踪目标"
        if kind not in ("区段", "追踪目标", "自动预标") or (kind == "区段") != (exact_ids is None):
            raise ValueError("追踪目标与自动预标需要指定原点号，区段任务按范围送审。")
        task = dict(id=uuid.uuid4().hex, name=name.strip() or f"任务 {len(self.tasks)+1:03}",
                    category=int(category), scope=copy.deepcopy(scope), operator=operator.strip(),
                    created=now(), status="标注中", reason="", reviewer="", points=None,
                    doubt=None, kind=kind)
        if exact_ids is not None:
            if not len(exact_ids) or np.any(self.get(exact_ids) != category):
                raise ValueError("待审点未经确认或类别不匹配。")
            task.update(points=self.points(exact_ids), status="待复核", submitted=now())
        self.tasks.append(task)
        self.touch("创建" + task["kind"], task["id"], operator=operator)
        return task

    def question(self, task, ids, reason):
        if task["status"] == "通过":
            raise ValueError("已通过任务须先退回。")
        task.update(doubt=self.points(ids) if len(ids) else None, reason=reason,
                    status="标注中")
        self.touch("登记疑问" if len(ids) else "解除疑问", task["id"], reason=reason)

    def submit(self, task, ids, allow_empty=False):
        if task["status"] == "通过" or task.get("doubt"):
            raise ValueError("请先退回已通过任务或处理疑问点。")
        if not len(ids) and not allow_empty:
            raise ValueError("没有目标点，需要单独确认已查无目标。")
        if np.any(self.get(ids) != task["category"]):
            raise ValueError("送审点类别有变化。")
        task.update(points=self.points(ids), status="待复核", reason="", submitted=now(),
                    reviewer="", empty=not len(ids))
        self.touch("送审", task["id"], count=len(ids))

    def approve(self, task, ids, reviewer):
        if task["status"] != "待复核" or task.get("doubt") or not reviewer.strip():
            raise ValueError("请选择待复核且无疑问的任务，并填写复核人。")
        if task["scope"]["alignment"] != self.book["alignment"]:
            raise ValueError("任务的坐标模型已失效。")
        if not np.array_equal(self.ids(task["points"]), np.unique(ids)) or np.any(self.get(ids) != task["category"]):
            raise ValueError("现有标注与送审版本不符，需重新送审。")
        task.update(status="通过", reviewer=reviewer.strip(), approved=now())
        self.touch("复核通过", task["id"], reviewer=reviewer.strip())

    def return_task(self, task, reason):
        if not reason.strip():
            raise ValueError("请说明退回原因。")
        task.update(status="退回", reason=reason.strip())
        self.touch("退回", task["id"], reason=reason.strip())

    def store_draft(self, scope, category, ids):
        if not _valid_category(category, allow_clear=True):
            raise ValueError("草稿类别无效。")
        if not len(ids):
            raise ValueError("没有可保存的候选点。")
        ref = self.points(ids)
        previous = (self._loaded_meta or {}).get("payload_sha256", sha(b""))
        if super().dirty:
            raise ValueError("请先保存已确认的类别。")
        item = dict(id=uuid.uuid4().hex, created=now(), scope=scope, category=int(category),
                    points=ref, payload=previous, base=self.generation)
        self.drafts.append(item)
        self.touch("暂存候选", item["id"], count=ref["count"])
        return item

    def read_draft(self, item):
        if item["scope"]["alignment"] != self.book["alignment"]:
            raise ValueError("草稿的坐标模型已改变，不能直接恢复。")
        if super().dirty or item["payload"] != (self._loaded_meta or {}).get("payload_sha256", sha(b"")):
            raise ValueError("草稿对应的正式标签版本已变化。请核对原工程，未覆盖当前选择。")
        ids=self.ids(item["points"])
        if subset(getattr(self.cloud,"excluded_ids",None),ids).any():
            raise ValueError("草稿包含被去噪隐藏的点。请先在“去噪…”中还原。")
        return ids

    def available_ids(self, ids):
        """Automatic operations may touch only unassigned, visible and undisputed points."""
        ids=np.asarray(ids)
        keep=(self.get(ids)==0)&~subset(getattr(self.cloud,"excluded_ids",None),ids)
        for task in self.tasks:
            if task.get("doubt"):
                keep &= ~subset(self.ids(task["doubt"]),ids)
        return ids[keep]

    def apply_exclusion(self, ids, interval, *, evidence=None, restore=False):
        """Attach one immutable exclusion set to the same atomic review generation."""
        self.assert_current_generation()
        old = self.cloud.excluded_ids
        if restore:
            updated = np.empty(0, np.uint32)
        else:
            ids = np.unique(np.asarray(ids))
            if not len(ids) or len(self.available_ids(ids))!=len(ids):
                raise AnnotationError("噪点集为空或包含受保护的点，请重新预览。")
            updated = np.union1d(old,ids.astype(np.uint32,copy=False))
            if len(updated)>=self.count:
                raise AnnotationError("不能将整份点云都作为噪点隐藏。")
        if np.array_equal(updated,old):
            raise AnnotationError("没有新的去噪变化。")
        saved = copy.deepcopy(self.book),self._extra_dirty
        try:
            self.book["noise"]=self.points(updated) if len(updated) else None
            if restore:
                self.book.pop("filtered",None)
            elif evidence:
                states=self.book.setdefault("filtered",{})
                for index in evidence["indices"]:
                    states[f"{evidence['batch']}-{index}"]=now()
            self.touch("还原去噪" if restore else "应用去噪",operator=self.actor,
                       before=len(old),after=len(updated),result=self.book["noise"],evidence=evidence)
            self.save(interval)
        except Exception:
            self.book,self._extra_dirty=saved
            self._locked=None
            raise
        updated.flags.writeable=False
        self.cloud.excluded_ids=updated
        return abs(len(old)-len(updated))

    @contextmanager
    def addition_batch(self, ids):
        """Keep section readers outside the provisional edit and its rollback."""
        with self._lock:
            labels = self._labels
            # _PagedLabels replaces its dictionary and never mutates old pages.
            # Retaining the previous map lets rollback survive an allocation failure.
            pages = labels.pages if isinstance(labels, _PagedLabels) else None
            offsets = None
            if isinstance(labels, np.ndarray):
                # Reserve the smaller rollback buffer before touching live data.
                if ids.size * 5 >= labels.nbytes:
                    labels = labels.copy()
                else:
                    offsets = self._indices(ids)
                    before = labels[offsets]
            previous = (copy.deepcopy(self.book), self._extra_dirty, self._undo.copy(),
                        self._redo.copy(), self._undo_bytes, self._current, self._next)
            try:
                yield
            except Exception:
                if pages is not None:
                    labels.pages = pages
                elif offsets is not None:
                    labels[offsets] = before
                self._labels = labels
                (self.book, self._extra_dirty, self._undo, self._redo,
                 self._undo_bytes, self._current, self._next) = previous
                self._locked = None
                raise

    def accept_auto(self, ids, scope, category, operator, evidence, reviewer=None):
        """Assign reviewed original rows and persist their exact task as a single change."""
        self.assert_current_generation()
        ids=np.unique(ids)
        if (not _valid_category(category) or not operator.strip() or not len(ids)
                or scope["alignment"]!=self.cloud.alignment_hash or len(self.available_ids(ids))!=len(ids)):
            raise AnnotationError("预标范围、标注员或已有类别发生变化，请核对。")
        if reviewer is not None and not reviewer.strip():
            raise ValueError("请填写复核人。")
        interval=scope["interval"]
        if interval[0]<self.cloud.s_range[0] or interval[1]>self.cloud.s_range[1] or not 0<interval[1]-interval[0]<=5.000001:
            raise AnnotationError("预标范围异常。")
        if evidence["key"] in self.book.get("automatic",{}):
            raise AnnotationError("该条预标已有处理记录。")
        # The caller verifies the editor's current full-density part, including any manual edits.
        with self.addition_batch(ids):
            self.assign(ids,category,interval)
            name=f"自动{LABEL_NAMES[category]} · {interval[0]:.3f}"
            task=self.create(scope,category,name,operator,exact_ids=ids,kind="自动预标")
            task["proposal"]=evidence
            if reviewer is not None:
                self.approve(task,ids,reviewer)
            self.book.setdefault("automatic",{})[evidence["key"]]=task["id"]
            self.save(interval)
            return task


def import_legacy(legacy_root, store):
    """A one-way, content-checked import, never writes or locks the old project."""
    old = AnnotationStore(legacy_root, store.fingerprint, store.count)
    if old.generation is None:
        raise ValueError("V2 中没有与此点云指纹对应的已保存标签。")
    if (store.generation or store.dirty or store.path.exists() or store.can_undo or
            store.directory.resolve() == old.directory.resolve()):
        raise ValueError("只允许导入到从未保存、没有编辑记录的 V5 空工程。")
    # This read-only source instance is local. Transfer its in-memory vector,
    # preserving sparse pages instead of materializing multiple dense exports.
    store._labels, old._labels = old._labels, None
    store.touch("只读导入 V2", old_generation=old.generation)
    try:
        store.save(old.interval)
    except Exception:
        store._labels = None
        store.book["log"].pop()
        store._extra_dirty = False
        raise
    check = ReviewStore(store.directory.parent.parent, store.fingerprint, store.count)
    if check.generation != store.generation or (check._loaded_meta["payload_sha256"] !=
                                               store._loaded_meta["payload_sha256"]):
        raise AnnotationError("导入逐点复查失败，请重新打开工程。")
    if store._labels is None or not store._labels.any():
        return 0
    count = 0
    for before, after in zip(store._payload(), check._payload(), strict=True):
        a, b = np.frombuffer(before, np.uint8), np.frombuffer(after, np.uint8)
        if not np.array_equal(a, b):
            raise AnnotationError("导入逐点复查失败，请重新打开工程。")
        count += int(np.count_nonzero(a))
    return count
