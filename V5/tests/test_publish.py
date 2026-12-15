"""Exercise the saved review, PTS, staging and final release together."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.annotations import LABEL_NAMES, SaveConflict, _writer_lock
from src.export_csv import CSV_NAME, DICTIONARY_NAME
from src.point_cache import open_cloud
from src.publish import publish
from src.review import ReviewStore, make_scope


class PublishTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = self.root / "projects"
        self.output = self.root / "交付"
        self.output.mkdir()
        self.source = self.root / "主点云.pts"
        self.source.write_bytes(
            b"5\n0 0 0 -1\n4.50 -2.2 2.500 2047\n5 0 0 12\n8 0 1 32\n4.5 3.0 -0.5 -11\n"
        )
        self.cloud = open_cloud(self.source, self.project)
        self.store = self.open_store()
        # Both 2 and 5 lie in this segment. Point 3 is outside it.
        self.scope = make_scope(self.cloud, (4.49, 4.51))

    def open_store(self):
        store = ReviewStore(self.project, self.cloud.fingerprint, self.cloud.count)
        store.bind(self.cloud)
        return store

    def approve(self, empty=False):
        ids = [] if empty else [2]
        if ids:
            self.store.assign(ids, 1)
        task = self.store.create(self.scope, 1, "管线普查", "甲")
        self.store.submit(task, ids, allow_empty=empty)
        self.store.approve(task, ids, "乙")
        self.store.save()
        return task

    def release(self, **kwargs):
        return publish(self.source, self.project, self.cloud, self.store.generation,
                       self.output, **kwargs)

    def read_release(self):
        folder = self.release()
        self.assertEqual(list(self.output.iterdir()), [folder])
        manifest = json.loads((folder / "发布清单.json").read_text("utf-8"))
        self.assertEqual(manifest["generation"], self.store.generation)
        self.assertEqual(manifest["source_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())
        for name in (CSV_NAME, DICTIONARY_NAME):
            digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
            self.assertEqual(manifest["files"][name], digest)
        with (folder / CSV_NAME).open(encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(f)
            self.assertEqual(next(rows), "point_id x y z source_value class_id class_name".split())
            return manifest, list(rows)

    def test_release_only_saved_approved_points(self):
        approved = self.approve()
        self.store.assign([3], 1)
        self.store.assign([5], 2)
        pending = self.store.create(self.scope, 2, "支架", "甲")
        self.store.submit(pending, [5])
        self.store.save()
        manifest, rows = self.read_release()
        self.assertEqual(rows, [["2", "4.50", "-2.2", "2.500", "2047", "1", LABEL_NAMES[1]]])
        self.assertEqual(manifest["point_count"], 1)
        self.assertEqual(manifest["class_counts"], {"1": 1, "2": 0, "3": 0, "4": 0, "5": 0, "6": 0, "7": 0})
        self.assertEqual([t["id"] for t in manifest["approved"]], [approved["id"]])
        self.assertEqual([t["id"] for t in manifest["excluded"]], [pending["id"]])

    def test_explicit_empty_review_releases_header_only(self):
        self.approve(empty=True)
        manifest, rows = self.read_release()
        self.assertEqual(rows, [])
        self.assertEqual(manifest["point_count"], 0)
        self.assertEqual(manifest["class_counts"], {"1": 0, "2": 0, "3": 0, "4": 0, "5": 0, "6": 0, "7": 0})
        self.assertTrue(manifest["approved"][0]["empty"])

    def test_no_approval_is_not_an_empty_review(self):
        self.store.create(self.scope, 1, "管线", "甲")
        self.store.save()
        with self.assertRaisesRegex(ValueError, "没有审核通过"):
            self.release()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_unresolved_question_blocks_overlapping_review(self):
        self.approve()
        task = self.store.create(self.scope, 2, "异议", "丙")
        self.store.question(task, [2], "支架还是管线")
        self.store.save()
        with self.assertRaisesRegex(ValueError, "疑问"):
            self.release()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_question_in_empty_scope_still_blocks_release(self):
        self.approve(empty=True)
        task = self.store.create(self.scope, 2, "异议", "丙")
        self.store.question(task, [5], "待检查")
        self.store.save()
        with self.assertRaisesRegex(ValueError, "疑问"):
            self.release()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_source_replaced_after_export(self):
        self.approve()

        def replace_source(progress, _):
            if progress == .9:
                other = self.root / "新点云.pts"
                other.write_bytes(self.source.read_bytes().replace(b"-2.2", b"-7.2"))
                other.replace(self.source)

        with self.assertRaisesRegex(ValueError, "原始文件|源文件"):
            self.release(progress=replace_source)
        self.assertIn(b"-7.2", self.source.read_bytes())
        self.assertEqual(list(self.output.iterdir()), [])

    def test_staged_coordinate_tampered_without_changing_id_or_class(self):
        self.approve()

        def corrupt_csv(progress, _):
            if progress == .81:
                path, = self.output.rglob(CSV_NAME)
                raw = path.read_bytes()
                self.assertIn(b"-2.2", raw)
                path.write_bytes(raw.replace(b"-2.2", b"-7.2"))

        with self.assertRaisesRegex(ValueError, "CSV"):
            self.release(progress=corrupt_csv)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_cancel_after_export_leaves_no_release(self):
        self.approve()
        cancelled = False

        def cancel(progress, _):
            nonlocal cancelled
            if progress == .81:
                cancelled = True

        with self.assertRaises(InterruptedError):
            self.release(progress=cancel, cancelled=lambda: cancelled)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_other_window_returns_review_before_commit(self):
        self.approve()
        other = self.open_store()

        def return_review(progress, _):
            if progress == .9:
                other.return_task(other.tasks[0], "重新检查")
                other.save()

        with self.assertRaises(SaveConflict):
            self.release(progress=return_review)
        self.assertNotEqual(other.generation, self.store.generation)
        self.assertEqual(self.open_store().tasks[0]["status"], "退回")
        self.assertEqual(list(self.output.iterdir()), [])

    def test_writer_busy_during_commit_discards_temporary_files(self):
        self.approve()
        with _writer_lock(self.store.directory / "save.lock"):
            with self.assertRaises(SaveConflict):
                self.release()
        self.assertEqual(list(self.output.iterdir()), [])
        self.assertEqual(self.open_store().generation, self.store.generation)

    def test_final_rename_conflict_preserves_previous_release(self):
        self.approve()
        previous = self.release()
        originals = {p: p.read_bytes() for p in previous.iterdir()}
        rename = Path.rename

        def refuse_final(path, target):
            if target.parent == self.output:
                raise FileExistsError("交付目录冲突")
            return rename(path, target)

        with patch.object(Path, "rename", refuse_final), self.assertRaises(FileExistsError):
            self.release()
        self.assertEqual(list(self.output.iterdir()), [previous])
        self.assertEqual({p: p.read_bytes() for p in previous.iterdir()}, originals)
