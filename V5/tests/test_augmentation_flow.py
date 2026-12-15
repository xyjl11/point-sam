"""Exercise the V5 augmentation pipeline with real, isolated PTS and ledger I/O."""
from dataclasses import replace
import errno
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src import augment_writer, augmentation as aug
from src.annotations import SaveConflict
from src.augment_transform import Settings
from src.point_cache import open_cloud
from src.review import ReviewStore, make_scope


def read_npz(folder, sample):
    with np.load(folder / sample["name"], allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


class AugmentationFlow(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = self.root / "工程"
        self.dest = self.root / "训练集"
        self.dest.mkdir()
        self.previous = self.dest / "existing.txt"
        self.previous.write_bytes(b"previous")
        # Exact binary fractions exercise points on adjacent intervals' boundaries.
        self.setup_cloud("区段", [f"{i/8} {i%3-1} {i%4} {-i}" for i in range(17)])
        self.span = (0., .75)

    def setup_cloud(self, name, rows):
        self.path = self.root / (name + ".pts")
        self.path.write_text(f"{len(rows)}\n" + "\n".join(rows) + "\n", encoding="ascii")
        self.cloud = open_cloud(self.path, self.root / "索引")
        self.store = ReviewStore(self.project, self.cloud.fingerprint, self.cloud.count)
        self.store.bind(self.cloud)

    def source(self):
        return aug.Source(self.cloud, self.path, self.project, self.span, self.store.generation)

    def task(self, ids, label, interval=None, approved=True):
        span = interval or self.span
        self.store.assign(ids, label, span)
        task = self.store.create(make_scope(self.cloud, span), label, "设施", "标注员", exact_ids=ids)
        if approved:
            self.store.approve(task, ids, "复核员")
        return task

    def export(self, opts, **kw):
        folder = aug.export_dataset(self.source(), opts, self.dest, **kw)
        manifest = json.loads((folder / aug.MANIFEST).read_text("utf8"))
        self.assertEqual(manifest["source_sha256"], self.cloud.fingerprint)
        self.assertEqual(manifest["split_group"], self.cloud.fingerprint)
        self.assertEqual(manifest["generation"], self.store.generation)
        self.assertEqual(manifest["sample_count"], len(manifest["samples"]))
        self.assertEqual(manifest["point_count"], sum(s["count"] for s in manifest["samples"]))
        for sample in manifest["samples"]:
            for file, digest in sample["files"].items():
                self.assertEqual(hashlib.sha256((folder/file).read_bytes()).hexdigest(), digest)
        return folder, manifest

    def assert_no_publication(self):
        self.assertEqual(list(self.dest.iterdir()), [self.previous])
        self.assertEqual(self.previous.read_bytes(), b"previous")

    def test_policies_respect_reviews_doubts_noise_and_unsaved_changes(self):
        self.task([1], 1)
        self.task([2], 4, approved=False)
        doubts = self.task([3], 5, approved=False)
        self.store.question(doubts, [3], "遮挡")
        self.store.assign([4], 6)
        self.store.apply_exclusion([5], self.span)
        self.store.store_draft(make_scope(self.cloud, self.span), 7, [6])
        self.store.save(self.span)
        self.store.assign([6], 3)  # In-memory changes must not leak into the saved snapshot.
        source_bytes = self.path.read_bytes()
        ledger = {p: p.read_bytes() for p in self.project.rglob("*") if p.is_file()}
        live_filter = self.cloud.excluded_ids
        for policy, context, ids, labels in (
                (aug.REVIEWED, True, [1,2,3,4,6], [1,0,0,0,0]),
                (aug.REVIEWED, False, [1], [1]),
                (aug.SAVED, True, [1,2,3,4,6], [1,4,0,6,0]),
                (aug.SAVED, False, [1,2,4], [1,4,6]),
                (aug.GEOMETRY, True, [1,2,3,4,6], [0,0,0,0,0])):
            with self.subTest(policy=policy, context=context):
                opts = aug.Options(policy=policy, context=context, copies=1)
                view = aug.preview(self.source(), opts)
                folder, report = self.export(opts)
                original = report["samples"][0]
                self.assertEqual(original["index"], 0)
                data = read_npz(folder, original)
                for values in (view.before, data):
                    np.testing.assert_array_equal(values["point_id"], ids)
                    np.testing.assert_array_equal(values["class_id"], labels)
                    np.testing.assert_array_equal(values["intensity"], 1-np.array(ids))
                np.testing.assert_array_equal(original["counts"], np.bincount(labels, minlength=8))
                self.assertEqual(report["excluded"]["count"], 1)
        self.assertEqual(self.path.read_bytes(), source_bytes)
        self.assertEqual(ledger, {p: p.read_bytes() for p in self.project.rglob("*") if p.is_file()})
        self.assertIs(self.cloud.excluded_ids, live_filter)
        self.assertTrue(self.store.dirty)
        self.assertEqual(self.store.get([6]).item(), 3)

    def test_doubt_in_a_second_task_removes_even_an_approved_label(self):
        self.task([1, 2], 3)
        question = self.store.create(make_scope(self.cloud, self.span), 2, "交叉", "甲")
        self.store.question(question, [2], "类别歧义")
        self.store.save(self.span)
        for policy in (aug.REVIEWED, aug.SAVED):
            opts = aug.Options(policy=policy, context=False)
            np.testing.assert_array_equal(aug.preview(self.source(), opts).before["point_id"], [1])

    def test_approved_scopes_deduplicate_nested_and_overlapping_tasks(self):
        self.task([1, 6], 1, (0., .75))
        self.task([2], 2, (0., .75))
        self.task([3], 3, (.25, .50))
        self.task([5, 7, 10], 5, (.5, 1.25))
        self.task([17], 7, (1.5, 2.))
        self.store.save(self.span)
        opts = aug.Options(scope=aug.APPROVED, settings=Settings(dropout=0), copies=1)
        folder, report = self.export(opts)
        by_copy = {0: [], 1: []}
        groups = {}
        for sample in report["samples"]:
            block = read_npz(folder, sample)
            ids = block["point_id"]
            by_copy[sample["index"]].extend(ids.tolist())
            groups.setdefault(sample["group"], []).append(sample["index"])
            np.testing.assert_array_equal(block["class_id"], self.store.get(ids))
        self.assertTrue(all(sorted(indices) == [0,1] for indices in groups.values()))
        for ids in by_copy.values():
            # First two spans meet at .75. The gap [1.25,1.5) stays out.
            self.assertEqual(sorted(ids), [*range(1,11), *range(13,18)])

    def test_geometry_tiling_with_no_saved_generation_covers_each_row_once(self):
        self.span = (0., .25)
        for scope, count in ((aug.NEXT_FIVE, 10), (aug.WHOLE, 17)):
            with self.subTest(scope=scope):
                opts = aug.Options(scope=scope, policy=aug.GEOMETRY, original=False,
                                   copies=1, settings=Settings(dropout=0))
                folder, report = self.export(opts)
                ids = []
                for item in report["samples"]:
                    self.assertEqual(item["index"], 1)
                    data = read_npz(folder, item)
                    self.assertFalse(data["class_id"].any())
                    ids.extend(data["point_id"].tolist())
                self.assertEqual(sorted(ids), list(range(1, count+1)))
        self.assertFalse(self.store.path.exists())

    def test_preview_advances_to_first_qualified_interval_and_skips_empty_tiles(self):
        self.task([11], 7, (1.2, 1.6))
        self.store.save(self.span)
        opts = aug.Options(scope=aug.WHOLE, context=False, copies=1, pts=True)
        view = aug.preview(self.source(), opts)
        self.assertEqual((view.position, view.span_count), (4, 5))
        folder, report = self.export(opts)
        self.assertEqual(len(report["skipped"]), 4)
        self.assertEqual(report["sample_count"], 2)
        for item in report["samples"]:
            self.assertEqual(item["group"], view.info.group)
            self.assertEqual(len(item["files"]), 3)
            data = read_npz(folder, item)
            np.testing.assert_array_equal(data["point_id"], [11])
            np.testing.assert_array_equal(data["class_id"], [7])

    def test_preview_and_export_are_identical_by_id_across_sampling_and_chunk_sizes(self):
        # Larger than the default preview budget. Retain one rare point per class.
        self.setup_cloud("密集段", [f"{i/200000} 1 2 {i}" for i in range(65003)])
        self.span = tuple(self.cloud.s_range)
        self.task([91], 1)
        self.task([64001], 7)
        self.store.save(self.span)
        opts = aug.Options(settings=Settings(seed=712, mirror=True, dropout=.9))
        with patch.object(aug, "BLOCK", 819):
            view = aug.preview(self.source(), opts)
            first, doc = self.export(opts)
        self.assertLessEqual(len(view.before["point_id"]), aug.PREVIEW)
        self.assertLess(len(view.before["point_id"]), self.cloud.count)
        self.assertEqual(set(view.info.keep), {91, 64001})
        with patch.object(aug, "BLOCK", 5001):
            again = aug.preview(self.source(), opts)
            second, doc2 = self.export(opts)
        np.testing.assert_array_equal(view.before["point_id"], again.before["point_id"])
        self.assertEqual(doc["sample_count"], 3)
        for a, b in zip(doc["samples"], doc2["samples"]):
            index = a["index"]
            data, repeated = read_npz(first, a), read_npz(second, b)
            projected, params = view.view(opts, index) if index else (view.before, None)
            self.assertEqual(a["params"], params)
            self.assertEqual(a["params"], b["params"])
            self.assertTrue({91, 64001}.issubset(data["point_id"]))
            mask = np.isin(data["point_id"], view.before["point_id"])
            for column in ("point_id", "class_id", "intensity", "xyz"):
                np.testing.assert_array_equal(data[column], repeated[column])
                np.testing.assert_array_equal(data[column][mask], projected[column])
        self.assertNotEqual(doc["samples"][1]["params"], doc["samples"][2]["params"])
        with self.assertRaises(ValueError):
            view.view(replace(opts, context=False))
        with self.assertRaises(ValueError):
            view.view(opts, 3)

    def test_absent_labels_absent_reviews_and_fully_hidden_ranges_do_not_publish(self):
        for opts in (aug.Options(), aug.Options(policy=aug.SAVED), aug.Options(scope=aug.APPROVED)):
            with self.assertRaises(ValueError):
                aug.preview(self.source(), opts)
            with self.assertRaises(ValueError):
                aug.export_dataset(self.source(), opts, self.dest)
        self.store.apply_exclusion([1,2,3,4,5,6], self.span)
        with self.assertRaises(ValueError):
            aug.export_dataset(self.source(), aug.Options(policy=aug.GEOMETRY), self.dest)
        self.assert_no_publication()

    def test_cancel_during_second_file_removes_the_entire_stage(self):
        opts = aug.Options(policy=aug.GEOMETRY, copies=1, pts=True)
        with self.assertRaises(InterruptedError):
            aug.preview(self.source(), opts, cancelled=lambda: True)
        stop = False
        def progress(value, text):
            nonlocal stop
            if value >= .5:
                stop = True
        with self.assertRaises(InterruptedError):
            self.export(opts, progress=progress, cancelled=lambda: stop)
        self.assertTrue(stop)
        self.assert_no_publication()

    def test_generation_change_during_export_invalidates_staged_and_future_results(self):
        self.task([2], 5)
        self.store.save(self.span)
        source = self.source()
        opts = aug.Options(copies=1)
        def save_from_editor(fraction, text):
            if fraction > .5 and self.store.generation == source.generation:
                self.store.assign([3], 1)
                self.store.save(self.span)
        with self.assertRaises(SaveConflict):
            aug.export_dataset(source, opts, self.dest, progress=save_from_editor)
        self.assertNotEqual(source.generation, self.store.generation)
        with self.assertRaises(SaveConflict):
            aug.preview(source, opts)
        self.assert_no_publication()

    def test_source_and_alignment_changes_fail_closed(self):
        self.task([2], 5)
        self.store.save(self.span)
        source = self.source()
        with patch.object(self.cloud, "alignment_hash", "f"*64):
            with self.assertRaisesRegex(ValueError, "坐标"):
                aug.preview(source, aug.Options())
        self.path.write_bytes(self.path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "源文件"):
            aug.export_dataset(source, aug.Options(), self.dest)
        self.assert_no_publication()

    def test_damaged_exclusion_attachment_blocks_unlabelled_export(self):
        self.store.apply_exclusion([3], self.span)
        ref = self.store.book["noise"]
        (self.store.folder / (ref["sha256"] + ".ids")).write_bytes(b"bad")
        with self.assertRaises(ValueError):
            aug.export_dataset(self.source(), aug.Options(policy=aug.GEOMETRY), self.dest)
        self.assert_no_publication()

    def test_disk_full_and_final_rename_failure_do_not_replace_existing_output(self):
        opts = aug.Options(policy=aug.GEOMETRY, copies=1, pts=True)
        archive = augment_writer._archive
        def interrupted(stream, *args):
            if stream.name.endswith("_01.npz"):
                stream.write(b"partial")
                raise OSError(errno.ENOSPC, "模拟磁盘空间不足")
            return archive(stream, *args)
        with patch.object(augment_writer, "_archive", side_effect=interrupted) as writer:
            with self.assertRaises(OSError) as error:
                self.export(opts)
            self.assertEqual(error.exception.errno, errno.ENOSPC)
            self.assertEqual(writer.call_count, 2)
        self.assert_no_publication()
        with patch.object(Path, "rename", side_effect=PermissionError("模拟发布失败")):
            with self.assertRaises(PermissionError):
                self.export(opts)
        self.assert_no_publication()


if __name__ == "__main__":
    unittest.main()
