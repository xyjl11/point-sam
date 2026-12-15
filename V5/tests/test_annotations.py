import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.annotations import AnnotationError, AnnotationStore, SaveConflict, _writer_lock


class AnnotationStoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "projects"
        self.fp = "a8" * 32
        self.s = AnnotationStore(self.root, self.fp, 20)

    def reopen(self):
        return AnnotationStore(self.root, self.fp, 20)

    def test_lazy_empty_and_source_key(self):
        self.assertFalse(self.root.exists())
        self.assertFalse(self.s.dirty)
        self.assertEqual(self.s.assign([1], 0), 0)
        self.assertEqual(self.s.undo(), 0)
        self.assertFalse(self.root.exists())
        np.testing.assert_array_equal(self.s.get([20, 1, 1]), [0, 0, 0])
        self.s.save((2., 3.))
        self.assertEqual(self.s.path.parent, self.root / "annotations" / self.fp)
        self.assertLess(self.s.path.stat().st_size, 1000)
        self.assertEqual(self.reopen().interval, (2., 3.))

    def test_distinct_ids_mixed_undo_and_new_branch(self):
        self.assertEqual(self.s.assign([1, 1, 3], 1), 2)
        self.assertEqual(self.s.assign([3, 20], 2), 2)
        self.assertEqual(self.s.assign([7], 3), 1)
        self.s.save((4.8, 5.2))
        self.assertFalse(self.s.dirty)
        self.assertTrue(self.s.can_undo)
        self.assertEqual(self.s.assign([1, 3, 7, 20], 0), 4)
        self.assertTrue(self.s.dirty)
        self.assertEqual(self.s.undo(), 4)
        self.assertFalse(self.s.dirty)
        np.testing.assert_array_equal(self.s.get([1, 3, 7, 20]), [1, 2, 3, 2])
        self.assertEqual(self.s.undo(), 1)
        self.assertTrue(self.s.dirty)
        self.s.assign([9], 1)
        self.assertTrue(self.s.dirty)
        # No-op writes don't overwrite undo entries.
        self.assertEqual(self.s.assign([9, 9], 1), 0)
        self.assertEqual(self.s.undo(), 1)
        np.testing.assert_array_equal(self.s.get([7, 9]), [0, 0])
        other = self.reopen()
        np.testing.assert_array_equal(other.get([1, 3, 7, 9, 20]), [1, 2, 3, 0, 2])
        self.assertEqual(other.interval, (4.8, 5.2))
        self.assertFalse(other.can_undo)

    def test_invalid_ids_classes_interval(self):
        for bad in ([0], [21], [-1], [4.4], [True], ["2"]):
            with self.subTest(ids=bad), self.assertRaises((TypeError, ValueError)):
                self.s.assign(bad, 1)
        for bad in (-1, 8, 255, True, 1.5):
            with self.subTest(label=bad), self.assertRaises((TypeError, ValueError)):
                self.s.assign([2], bad)
        for interval in ((2, 1), (0, np.nan), ("a", 0), (1,)):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                self.s.save(interval)
        self.assertFalse(self.root.exists())
        with self.assertRaises(AnnotationError):
            AnnotationStore(self.root, "../unsafe", 20)

    def test_atomic_fault_and_checksum(self):
        self.s.assign([1], 1)
        self.s.save((0., .4))
        self.s.assign([2], 2)
        with patch("src.annotations._replace", side_effect=OSError("injected")):
            with self.assertRaises(OSError):
                self.s.save((.4, .8))
        old = self.reopen()
        np.testing.assert_array_equal(old.get([1, 2]), [1, 0])
        self.assertEqual(old.interval, (0., .4))
        self.assertTrue(self.s.dirty)
        self.assertEqual(list(self.s.directory.glob("*.tmp")), [])
        with self.s.path.open("r+b") as f:
            f.seek(-1, 2)
            f.write(b"\x02")
        with self.assertRaisesRegex(AnnotationError, "校验"):
            self.reopen()
        checksum_after_corruption = self.s.path.read_bytes()
        with self.assertRaises(AnnotationError):
            self.s.save()
        self.assertEqual(self.s.path.read_bytes(), checksum_after_corruption)

    def test_wrong_file_or_count_blocked(self):
        self.s.assign([1, 2, 20], 2)
        self.s.save()
        with self.assertRaisesRegex(AnnotationError, "指纹|点数"):
            AnnotationStore(self.root, self.fp, 19)
        otherfp = "31" * 32
        o = AnnotationStore(self.root, otherfp, 20)
        o.directory.mkdir(parents=True)
        shutil.copyfile(self.s.path, o.path)
        with self.assertRaisesRegex(AnnotationError, "指纹"):
            AnnotationStore(self.root, otherfp, 20)
        with self.assertRaisesRegex(AnnotationError, "指纹"):
            o.save()

    def test_conflicts_leave_changes_and_reject_deleted_project(self):
        concurrent = self.reopen()
        self.s.assign([3], 3)
        self.s.save()
        concurrent.assign([4], 1)
        with self.assertRaises(SaveConflict):
            concurrent.save()
        self.assertTrue(concurrent.dirty)
        reloaded = self.reopen()
        np.testing.assert_array_equal(reloaded.get([3, 4]), [3, 0])
        concurrent = self.reopen()
        reloaded.assign([4], 1)
        reloaded.save()
        concurrent.assign([9], 1)
        with self.assertRaises(SaveConflict):
            concurrent.save()
        reloaded.path.unlink()
        with self.assertRaises(SaveConflict):
            reloaded.save()

    def test_lock_released_and_numpy_inputs_detached(self):
        self.s.directory.mkdir(parents=True)
        with _writer_lock(self.s.directory / "save.lock"):
            with self.assertRaises(SaveConflict):
                self.s.save()
        ids = np.array([20, 3, 3, 1], dtype=np.uint32)
        self.s.assign(ids, np.uint8(2))
        self.s.save()
        read = self.s.get(ids)
        read[:] = 0
        np.testing.assert_array_equal(self.s.get(ids), [2, 2, 2, 2])
        np.testing.assert_array_equal(ids, [20, 3, 3, 1])


if __name__ == "__main__":
    unittest.main()
