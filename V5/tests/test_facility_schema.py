"""Seven-class V3.2 compatibility, review, export and rendering regressions."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.annotations import AnnotationError, AnnotationStore, LABEL_NAMES, LEGACY_LABEL_NAMES
from src.editor_ui import CLASSES
from src.export_csv import export_labeled_points
from src.point_cache import open_cloud
from src.publish import publish
from src.review import ReviewStore, import_legacy, make_scope
from src.scene3d import Camera, prepare_scene, render_scene
from src.scene3d_ui import NAMES
from src.selection import CLASS_COLORS, CONFLICT_COLOR, SELECTION_CODE, SELECTION_COLOR, overlay_ppm


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class FacilitySchemaTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.source = self.home / "test.pts"
        self.source.write_bytes(b"6\n0 -2 1 0\n1 2 1 3\n2 2 1 8\n3 -2 2 44\n4 -0.7 -1.2 -02\n5 0.7 -1.2 7\n")
        self.cloud = open_cloud(self.source, self.home/"cache")
        self.scope = make_scope(self.cloud, (0, 5))
        self.project = self.home / "current"

    def reopen(self):
        store = ReviewStore(self.project, self.cloud.fingerprint, self.cloud.count)
        store.bind(self.cloud)
        return store

    def accept(self, store, category, ids):
        store.assign(ids, category)
        task = store.create(self.scope, category, LABEL_NAMES[category], "甲",
                            exact_ids=ids, kind="自动预标")
        self.assertEqual(task["status"], "待复核")
        store.approve(task, ids, "乙")
        return task

    def test_v30_snapshot_preserves_approved_lock_draft_view_and_generation(self):
        old = self.reopen()
        with patch("src.annotations.LABEL_NAMES", LEGACY_LABEL_NAMES):
            old.assign([1], 1)
            t = old.create(self.scope, 1, "原管线", "甲", exact_ids=[1])
            old.approve(t, [1], "乙")
            old.save((1, 3))
            old.store_draft(self.scope, 3, [3])
            old.save()
        before = old.path.read_bytes()
        s = self.reopen()
        self.assertEqual(old.path.read_bytes(), before)
        self.assertEqual(s.generation, old.generation)
        self.assertEqual(s.interval, (1., 3.))
        self.assertEqual(s._loaded_meta["classes"], list(LEGACY_LABEL_NAMES))
        self.assertEqual(s.tasks[0]["kind"], "追踪目标")
        np.testing.assert_array_equal(s.read_draft(s.drafts[0]), [3])
        with self.assertRaises(AnnotationError):
            s.assign([1], 4)
        # A review-only save upgrades the dictionary, leaving the old payload untouched.
        s.create(self.scope, 4, "复核衬砌", "甲")
        s.save()
        b = self.reopen()
        self.assertEqual(b._loaded_meta["classes"], list(LABEL_NAMES))
        self.assertEqual(b.interval, (1., 3.))
        np.testing.assert_array_equal(b.read_draft(b.drafts[0]), [3])
        self.assertEqual(b.tasks[0]["id"], t["id"])
        self.assertTrue(b.locked([1]).all())
        self.accept(b, 5, [5, 6])
        b.save()
        np.testing.assert_array_equal(self.reopen().get([1, 5, 6]), [1, 5, 5])

    def test_v2_import_unchanged_then_new_labels_and_class_history(self):
        legacy = self.home / "legacy"
        old = AnnotationStore(legacy, self.cloud.fingerprint, 6)
        with patch("src.annotations.LABEL_NAMES", LEGACY_LABEL_NAMES):
            for code in (1, 2, 3):
                old.assign([code], code)
            old.save((1, 2))
        before = old.path.read_bytes()
        s = self.reopen()
        self.assertEqual(import_legacy(legacy, s), 3)
        s.assign([4, 5], 4)
        s.assign([5], 5)
        self.assertEqual(s.book["log"][-1]["original_counts"], [0, 0, 0, 0, 1, 0, 0, 0])
        self.assertEqual(s.undo(), 1)
        self.assertEqual(s.get([5]).item(), 4)
        self.assertEqual(s.redo(), 1)
        s.save()
        actual = self.reopen()
        np.testing.assert_array_equal(actual.get(range(1, 7)), [1, 2, 3, 4, 5, 0])
        self.assertEqual(old.path.read_bytes(), before)
        self.assertEqual(actual.interval, (1., 2.))
        quick = export_labeled_points(self.source, actual.export_snapshot(), self.cloud.fingerprint,
                                      6, self.home/"quick")
        self.assertEqual(quick.class_counts, {i:int(i<=5) for i in range(1, 8)})
        self.assertEqual([r["class_name"] for r in read_csv(quick.csv_path)], list(LABEL_NAMES[1:6]))

    def test_legacy_payload_cannot_contain_new_codes_even_if_checksum_valid(self):
        old = self.reopen()
        old.assign([2], 4)
        # A correctly checksummed byte value 4 is invalid in a three-class snapshot.
        with patch("src.annotations.LABEL_NAMES", LEGACY_LABEL_NAMES):
            old.save()
        with self.assertRaisesRegex(AnnotationError, "未知类别"):
            self.reopen()

    def test_pending_only_after_manual_review_and_no_pending_points_in_publish(self):
        s = self.reopen()
        for code in (1, 4, 5):
            self.accept(s, code, [code])
        s.assign([6], 5)
        pending = s.create(self.scope, 5, "另一轨", "甲", exact_ids=[6], kind="自动预标")
        s.save((0, 5))
        b = self.reopen()
        self.assertEqual([t["kind"] for t in b.tasks], ["自动预标"] * 4)
        np.testing.assert_array_equal(b.locked([1, 4, 5, 6]), [True, True, True, False])
        folder = publish(self.source, self.project, self.cloud, b.generation, self.home/"out")
        manifest = json.loads((folder/"发布清单.json").read_text("utf8"))
        self.assertEqual(manifest["class_counts"], {"1":1,"2":0,"3":0,"4":1,"5":1,"6":0,"7":0})
        self.assertEqual([t["id"] for t in manifest["excluded"]], [pending["id"]])
        rows = read_csv(folder/"仅已标点.csv")
        self.assertEqual([(r["point_id"], r["class_id"], r["class_name"]) for r in rows],
                         [("1","1","管线"), ("4","4","衬砌"), ("5","5","轨道")])
        self.assertEqual(rows[-1]["source_value"], "-02")
        self.assertEqual([r["class_name"] for r in read_csv(folder/"类别字典.csv")], list(LABEL_NAMES))

    def test_invalid_task_classes_kind_and_inconsistent_exact_ids_rejected(self):
        s = self.reopen()
        for value in (True, 4.0, "5", -1, 8):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    s.create(self.scope, value, "测试", "甲")
                with self.assertRaises(ValueError):
                    s.store_draft(self.scope, value, [4])
        for kwargs in (dict(kind="自动预标"), dict(kind="区段", exact_ids=[4]), dict(kind="未知"),
                       dict(kind="自动预标", exact_ids=[]), dict(kind="自动预标", exact_ids=[4])):
            with self.assertRaises(ValueError):
                s.create(self.scope, 4, "测试", "甲", **kwargs)
        self.assertEqual(s.tasks, [])
        self.assertFalse(s.dirty)


class FacilityColourTest(unittest.TestCase):
    def test_pipelines_lining_rails_candidates_and_conflict_have_distinct_2d_colors(self):
        self.assertEqual(LABEL_NAMES, ("未标", "管线", "支架", "箱柜", "衬砌", "轨道", "轨枕", "道床"))
        self.assertEqual(NAMES, {i:LABEL_NAMES[i] for i in range(1, 8)})
        self.assertEqual([CLASSES[i] for i in NAMES], list(LABEL_NAMES[1:]))
        colors = [*CLASS_COLORS.values(), SELECTION_COLOR, CONFLICT_COLOR]
        self.assertEqual(len(set(colors)), 9)
        x = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 0.], float)
        y = np.zeros(len(x))
        labels = np.array([1, 2, 3, 4, 5, 6, 7, 4, 5, 4], np.uint8)
        cand = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 0], bool)
        base = b"P6\n9 1\n255\n" + bytes(27)
        out = overlay_ppm(base, x, y, 9, 1, (0., 8., -1., 1.), labels, cand, target_label=4)
        self.assertEqual(out[-27:], b"".join(bytes.fromhex(c[1:]) for c in colors))
        self.assertEqual(labels.tolist(), [1, 2, 3, 4, 5, 6, 7, 4, 5, 4])
        labels[0] = SELECTION_CODE
        with self.assertRaises(ValueError):
            overlay_ppm(base, x, y, 9, 1, (0., 8., -1., 1.), labels, cand)

    def test_3d_candidate_has_no_overlap_with_rail_or_lining_label_codes(self):
        p = dict(x=np.array([0., 1., 2., 2.]), y=np.zeros(4), z=np.zeros(4), id=np.arange(1,5))
        labels = np.array([4, 5, 5, 4], np.uint8)
        scene = prepare_scene(p, labels, np.array([0, 0, 0, 1], bool))
        self.assertEqual(scene.class_counts, {1:0, 2:0, 3:0, 4:2, 5:2, 6:0, 7:0})
        self.assertEqual(scene.candidate_count, 1)
        ppm, ids = render_scene(scene, 101, 51, Camera(0.,0.), return_ids=True)
        rgb = np.frombuffer(ppm.split(b"\n", 3)[-1], dtype=np.uint8).reshape(51,101,3)
        for pid, color in ((1, CLASS_COLORS[4]), (2, CLASS_COLORS[5]), (4, SELECTION_COLOR)):
            self.assertTrue((ids==pid).any())
            self.assertTrue(np.all(rgb[ids==pid] == np.frombuffer(bytes.fromhex(color[1:]), np.uint8)))
        self.assertFalse((ids==3).any())
        with self.assertRaises(ValueError):
            prepare_scene(p, np.array([0, 1, 5, SELECTION_CODE]))
