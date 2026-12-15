"""Publish only saved, reviewed scopes, atomically and independently of quick export."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np

from .annotations import FACILITY_IDS, LABEL_NAMES, SaveConflict, _writer_lock
from .export_csv import CSV_NAME, DICTIONARY_NAME, export_labeled_points, _file_stat
from .review import ReviewStore, SPEC, core_mask, scoped_ids, now


def _digest(path, stop):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(4 << 20):
            stop()
            h.update(block)
    return h.hexdigest()


def _verify(path, labels, stop):
    """The exporter already checks all source bytes. Read back the actual released IDs."""
    prev = n = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if n % 16384 == 0:
                stop()
            i, k = int(r["point_id"]), int(r["class_id"])
            if (not prev < i <= len(labels) or k not in FACILITY_IDS or
                    k != labels[i-1] or r["class_name"] != LABEL_NAMES[k]):
                raise ValueError("交付点号、类别或排序复核失败。")
            prev = i
            n += 1
    if n != int(np.count_nonzero(labels)):
        raise ValueError("交付行数与已审点集不匹配。")
    return n


def publish(source, project_root, cloud, generation, export_root, *, progress=None, cancelled=None):
    source, root = Path(source), Path(export_root)
    signature = _file_stat(source.stat())
    def stop():
        if cancelled and cancelled():
            raise InterruptedError("发布已取消。")
    def update(f, text):
        stop()
        if progress:
            progress(f, text)
    update(0., "核对保存版本和已审核范围")
    store = ReviewStore(project_root, cloud.fingerprint, cloud.count)
    stop()
    if not generation or store.generation != generation:
        raise SaveConflict("保存版本已变化，请重开后复核。")
    if store.book.get("alignment") != cloud.alignment_hash:
        raise ValueError("坐标基准不同，请重新复核任务。")
    if store.book.get("noise"):
        noise_ids=store.ids(store.book["noise"])
        if store.get(noise_ids).any():
            raise ValueError("隐藏点与正式标签有冲突，请先还原去噪检查。")
    approved = [t for t in store.tasks if t["status"] == "通过"]
    if not approved:
        raise ValueError("没有审核通过的已保存任务。")
    stop()
    labels = np.zeros(cloud.count, np.uint8)
    disputed = []
    for t in store.tasks:
        if t.get("doubt"):
            stop()
            disputed.append(store.ids(t["doubt"]))
    stop()
    doubts = np.unique(np.concatenate(disputed)) if disputed else None
    del disputed
    for idx, t in enumerate(approved):
        update(.2*idx/len(approved), f"逐段核验 {idx+1}/{len(approved)}  {t['name']}")
        scope = t["scope"]
        part = cloud.section(*scope["interval"])
        ids = store.ids(t["points"])
        if t["kind"] == "区段":
            current = scoped_ids(scope, part, cloud, store, t["category"])
            valid = np.array_equal(current, ids)
        else:
            valid = len(ids) > 0 and np.isin(ids, part["id"][core_mask(scope, part, cloud)]).all()
        if not valid or np.any(store.get(ids) != t["category"]):
            raise ValueError(f"任务“{t['name']}”与已审点集不一致，请退回并重新送审。")
        if doubts is not None:
            covered = part["id"][core_mask(scope,part,cloud)] if t["kind"] == "区段" else ids
            conflict = int(np.count_nonzero(np.isin(doubts,covered)))
            if conflict:
                raise ValueError(f"任务“{t['name']}”与 {conflict:,} 个未解除的疑问点重叠。请先复核。")
        labels[ids-1] = t["category"]
        del part
    labels.flags.writeable = False
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final = root / f"{source.stem[:36]}_已审_{stamp}_{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory(dir=root, prefix=".release-") as tmp:
        if labels.any():
            result = export_labeled_points(source, labels, cloud.fingerprint, cloud.count, tmp,
                progress=lambda p, text:update(.2+.6*p, text), cancelled=cancelled)
            stage, counts = result.directory, result.class_counts
            expected_csv = result.csv_sha256
        else:
            if _digest(source, stop) != cloud.fingerprint:
                raise ValueError("源文件已变化。")
            stage = Path(tmp) / "empty"
            stage.mkdir()
            (stage / CSV_NAME).write_text("point_id,x,y,z,source_value,class_id,class_name\n", "utf-8-sig")
            (stage / DICTIONARY_NAME).write_text("class_id,class_name\n" + "".join(
                f"{i},{s}\n" for i,s in enumerate(LABEL_NAMES)), "utf-8-sig")
            counts = dict.fromkeys(FACILITY_IDS, 0)
            expected_csv = _digest(stage / CSV_NAME, stop)
        update(.81, "回读 CSV 点号与类别")
        n = _verify(stage / CSV_NAME, labels, stop)
        update(.9, "生成范围清单与文件摘要")
        other = [{k:t[k] for k in ("id","name","status","category","scope","reason")}
                 for t in store.tasks if t["status"] != "通过"]
        for row, task in zip(other,(t for t in store.tasks if t["status"] != "通过")):
            row["doubt_count"] = (task.get("doubt") or {}).get("count",0)
        # A track is an approved subset, not proof that the entire region was inspected.
        manifest = dict(schema=1, created=now(), source=source.name, source_sha256=cloud.fingerprint,
            source_points=cloud.count, generation=generation, labels_sha256=store.book["payload"],
            alignment_sha256=cloud.alignment_hash, review_sha256=store._loaded_meta["review_sha256"],
            specification=SPEC, coverage="仅列出的已通过任务，追踪目标和自动预标仅覆盖所审点号",
            noise=store.book.get("noise"), noise_history=[ev for ev in store.book["log"]
                if ev["action"] in ("应用去噪","还原去噪")],
            tracking=[ev for ev in store.book["log"] if ev["action"]=="追踪批次"],
            classes=dict(enumerate(LABEL_NAMES)), point_count=n, class_counts=counts,
            approved=approved, excluded=other, draft_count=len(store.drafts),
            files={name:_digest(stage / name, stop) for name in (CSV_NAME, DICTIONARY_NAME)})
        if expected_csv != manifest["files"][CSV_NAME]:
            raise ValueError("交付 CSV 与原始导出数据不一致。")
        with (stage / DICTIONARY_NAME).open(encoding="utf-8-sig", newline="") as f:
            if list(csv.reader(f)) != [["class_id","class_name"]]+[[str(i),v] for i,v in enumerate(LABEL_NAMES)]:
                raise ValueError("类别字典回查失败。")
        (stage / "发布清单.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), "utf-8")
        with _writer_lock(store.directory / "save.lock"):
            store.check_current()
            if _file_stat(source.stat()) != signature:
                raise ValueError("交付期间原始文件发生变化，请重新检查。")
            stop()
            stage.rename(final)
    return final
