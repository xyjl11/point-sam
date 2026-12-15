"""Headless tests for bounded annotation memory and unchanged TUNLABEL semantics."""

import gc
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from src import annotations
from src.annotations import AnnotationError, AnnotationStore, SaveConflict
from src.editor_ui import Editor, _pack, _restore
from src.review import ReviewStore
from src.workflow import Workflow


class LargeAnnotationTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = temp.name
        self.fp = "ac" * 32

    def test_max_pts_count_uses_only_populated_pages_and_small_lock_index(self):
        last = (1 << 32) - 1
        ids = np.array([last, 2, 1, last - 1, 2], np.uint32)
        store = ReviewStore(self.root, self.fp, last)
        self.assertEqual(store.assign(ids, 2), 4)
        self.assertEqual(len(store._labels.pages), 2)
        np.testing.assert_array_equal(store.get(ids), np.full(5, 2))
        np.testing.assert_array_equal(store.history_info()["ids"], np.unique(ids))
        task = store.create(dict(alignment=None), 2, "支架", "甲", exact_ids=ids)
        store.approve(task, ids, "乙")
        self.assertTrue(store.locked(ids).all())
        self.assertLess(store._locked[1].nbytes, 128)
        with self.assertRaises(AnnotationError):
            store.undo()
        store.return_task(task, "复查")
        self.assertEqual(store.undo(), 4)
        self.assertFalse(store._labels.pages)
        self.assertIsNone(store.export_snapshot())
        store.save()
        self.assertEqual(store._loaded_meta["encoding"], "all-zero")
        self.assertLess(store.path.stat().st_size, 8192)
        store.assign([last - 1, last], 7)
        np.testing.assert_array_equal(store.history_info()["ids"], [last - 1, last])
        self.assertEqual(store.book["log"][-1]["ids_sha256"],
                         sha256(np.asarray([last - 1, last], dtype="<u4")).hexdigest())

    def test_snapshot_revision_is_read_after_acquiring_the_label_lock(self):
        store = AnnotationStore(self.root, self.fp, 100)
        store.assign([10], 1)
        entered = Event()
        lock = store._lock

        class SignallingLock:
            def __enter__(self):
                entered.set()
                return lock.__enter__()

            def __exit__(self, *args):
                return lock.__exit__(*args)

        # Force the reader to wait while the writer changes the revision.
        with ThreadPoolExecutor(1) as pool, patch.object(store, "_lock", SignallingLock()):
            with lock:
                pending = pool.submit(store.get_snapshot, [10])
                self.assertTrue(entered.wait(3))
                store.undo()
            revision, values = pending.result(3)
        self.assertEqual(revision, store.revision)
        self.assertEqual(values.tolist(), [0])
        store.redo()
        self.assertEqual(values.tolist(), [0])

    @patch.object(annotations, "_PAGED_AT", 1)
    @patch.object(annotations, "_BLOCK", 1024)
    def test_auto_and_tracking_rollback_without_a_second_page_write(self):
        store = ReviewStore(self.root, self.fp, 4096)
        cloud = SimpleNamespace(fingerprint=self.fp, count=4096, is_preview=False,
                                alignment_hash="ok", s_range=(0., 4.))
        store.bind(cloud)
        store.assign([1, 4096], 3)
        store.assign([10], 2)
        store.undo()
        store.save()
        initial = store._labels.pages
        revision = store.revision
        scope = dict(interval=(0., 1.), alignment="ok")
        w = Workflow.__new__(Workflow)
        w.v = SimpleNamespace(cloud=cloud, current_interval=(0., 1.), _picking_band=False)
        w.ed = Mock(store=store, drag=None, rects={}, n=1)
        w.scope = Mock(return_value=scope)
        w.operator = Mock()
        w.operator.get.return_value = "甲"
        w.focus_id = "old"
        ids = np.arange(2, 300, dtype=np.uint32)
        write = annotations._PagedLabels.__setitem__
        for action in (lambda: w.commit_track(ids, [(0., 1.)], [ids]),
                       lambda: store.accept_auto(ids, scope, 1, "甲", {"key":"test"}, "乙")):
            calls = []
            def fail_on_second_write(labels, idx, value):
                if calls:
                    raise MemoryError("rollback attempted to allocate new pages")
                calls.append(True)
                write(labels, idx, value)

            with patch.object(annotations._PagedLabels, "__setitem__", fail_on_second_write), \
                    patch.object(store, "save", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    action()
            self.assertEqual(calls, [True])
            self.assertIs(store._labels.pages, initial)
            self.assertEqual(store.revision, revision)
            self.assertFalse(store.dirty or store.tasks or store.get(ids).any())
            self.assertEqual(w.focus_id, "old")
            self.assertEqual(store.history_info(redo=True)["ids"].tolist(), [10])
            np.testing.assert_array_equal(store.get([1, 4096]), [3, 3])

    @patch.object(annotations, "_PAGED_AT", 1)
    @patch.object(annotations, "_BLOCK", 16384)
    def test_sparse_dense_empty_tail_and_cross_format_roundtrip(self):
        count = 7 * annotations._BLOCK + 23
        s = AnnotationStore(self.root, self.fp, count)
        rng = np.random.default_rng(42)
        truth = np.zeros(count, np.uint8)
        groups = (np.arange(1, 12000), [16384, 16385, 32768, 32769, count],
                  rng.integers(1, 56000, size=8000), np.arange(1, 16384))
        for ids, value in zip(groups, [1, 2, 4, 0]):
            ids = np.asarray(ids)
            old = truth.copy()
            truth[ids-1] = value
            n = np.count_nonzero(truth != old)
            self.assertEqual(s.assign(ids, value), n)
            self.assertEqual(s.undo(), n)
            if old.any():
                np.testing.assert_array_equal(s.export_snapshot(), old)
            self.assertEqual(s.redo(), n)
            probe = rng.integers(1, count+1, size=(300, 2))
            np.testing.assert_array_equal(s.get(probe), truth[probe-1])
            s.save((0., 1.))
            self.assertEqual(s.path.read_bytes()[-count:], truth.tobytes())
            self.assertEqual(s._loaded_meta["payload_sha256"], sha256(truth).hexdigest())
            reopened = AnnotationStore(self.root, self.fp, count)
            np.testing.assert_array_equal(reopened.export_snapshot(), truth)
        with patch.object(annotations, "_PAGED_AT", count+1):
            other = AnnotationStore(self.root, self.fp, count)
            np.testing.assert_array_equal(other.export_snapshot(), truth)
            other.assign([count], 3)
            other.save()
            truth[-1] = 3
        np.testing.assert_array_equal(AnnotationStore(self.root, self.fp, count).export_snapshot(), truth)

    @patch.object(annotations, "_PAGED_AT", 1)
    @patch.object(annotations, "_BLOCK", 16384)
    def test_stale_writer_atomic_failure_and_corruption_still_block_save(self):
        count = 98304
        s = AnnotationStore(self.root, self.fp, count)
        other = AnnotationStore(self.root, self.fp, count)
        s.assign([1, count], 6)
        s.save()
        other.assign([2], 4)
        with self.assertRaises(SaveConflict):
            other.save()
        before = s.path.read_bytes()
        s.assign([3], 1)
        with patch.object(annotations, "_replace", side_effect=OSError("write failed")):
            with self.assertRaises(OSError):
                s.save()
        self.assertEqual(s.path.read_bytes(), before)
        self.assertTrue(s.dirty)
        s.undo()
        self.assertFalse(s.dirty)
        with s.path.open("r+b") as f:
            f.seek(-count // 2, 2)
            f.write(b"\x01")
        with self.assertRaises(AnnotationError):
            s.save((1., 2.))

    def test_contiguous_history_is_compact_detached_and_audited(self):
        count = 600000
        s = ReviewStore(self.root, self.fp, count)
        ids = np.arange(10, count-1, dtype=np.uint32)
        s.assign(ids, 4)
        self.assertLess(s._undo_bytes, 64)
        s.history_info()["ids"][:] = 1
        expected = sha256(ids.astype("<u4", copy=False)).hexdigest()
        ids[:] = 2
        n = s.undo()
        self.assertIsNone(s.export_snapshot())
        self.assertEqual(s.redo(), n)
        for event in s.book["log"]:
            self.assertEqual(event["ids_sha256"], expected)
            self.assertEqual(event["original_counts"][0], n)
        np.testing.assert_array_equal(s.get([9, 10, count-2, count-1]), [0, 4, 4, 0])

    def test_lock_union_survives_sparse_dense_transition_and_overlapping_returns(self):
        s = ReviewStore(self.root, self.fp, 1024)
        s.assign(np.arange(1, 128), 2)
        def approve(ids):
            task = s.create(dict(alignment=None), 2, "支架", "甲", exact_ids=ids)
            s.approve(task, ids, "乙")
            return task
        first = approve([1, 3, 5])
        probe = np.array([1, 2, 3, 5, 8, 127])
        np.testing.assert_array_equal(s.locked(probe), [1, 0, 1, 1, 0, 0])
        second = approve(np.arange(2, 24))
        np.testing.assert_array_equal(s.locked(probe), [1, 1, 1, 1, 1, 0])
        s.return_task(second, "重查")
        np.testing.assert_array_equal(s.locked(probe), [1, 0, 1, 1, 0, 0])
        s.return_task(first, "重查")
        self.assertFalse(s.locked(probe).any())

    def test_repeated_summary_does_not_rescan_until_lock_mask_or_labels_change(self):
        s = ReviewStore(self.root, self.fp, 1000)
        s.assign([3], 2)
        e = Editor.__new__(Editor)
        e.part = {"id": np.arange(1, 11)}
        e.store, e.n, e.candidate = s, 10, np.ones(10, bool)
        e.v = SimpleNamespace(workflow=SimpleNamespace(locked=s.locked))
        with patch.object(s, "get", wraps=s.get) as get:
            for _ in range(5):
                counts, protected = e._selection_counts()
            self.assertEqual(get.call_count, 1)
            self.assertEqual((counts[0], counts[2], protected), (9, 1, 0))
            e.candidate = e.candidate.copy()
            e._selection_counts()
            self.assertEqual(get.call_count, 2)
        task = s.create(dict(alignment=None), 2, "支架", "甲", exact_ids=[3])
        s.approve(task, [3], "乙")
        self.assertEqual(e._selection_counts()[1], 1)
        s.return_task(task, "改类")
        s.assign([3], 1)
        counts, protected = e._selection_counts()
        self.assertEqual((counts[1], counts[2], protected), (1, 0, 0))

    def test_large_mask_history_packs_bits_and_restores_identity_if_pinned(self):
        mask = np.arange(2**20 + 11) % 5 == 2
        packed = _pack(mask)
        self.assertIs(_restore(packed), mask)
        self.assertLessEqual(packed.nbytes, (mask.size + 7) // 8)
        expected = mask.copy()
        del mask
        gc.collect()
        np.testing.assert_array_equal(_restore(packed), expected)

    def test_worker_store_handoff_skips_second_read_and_binding(self):
        s = ReviewStore(self.root, self.fp, 30)
        cloud = SimpleNamespace(count=30, fingerprint=self.fp, alignment_hash="ok", is_preview=False)
        s.interval = (2., 3.)
        s.bind(cloud)
        e = Editor.__new__(Editor)
        e.root, e.instructions = self.root, Mock()
        w = Workflow.__new__(Workflow)
        w.v, w.ed = SimpleNamespace(cloud=cloud), e
        w._operator_changed, w.refresh = Mock(), Mock()
        with patch.object(s, "bind", side_effect=AssertionError("duplicate bind")):
            self.assertEqual(e.attach(cloud, store=s), (2., 3.))
            self.assertEqual(w.attached(), (2., 3.))
        e.attach(cloud, store=OSError("broken"))
        self.assertIsNone(e.store)
        self.assertIn("broken", e.store_error)
        cloud.count += 1
        e.attach(cloud, store=s)
        self.assertIsNone(e.store)
