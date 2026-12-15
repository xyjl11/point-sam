"""Bounded sample export tests, using temporary synthetic clouds only."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src import augment_writer as writer
from src.point_cache import open_cloud


def example():
    return {
        "xyz": np.array([[1.2345678901234567, -0.0, -5.e-14], [-1.1, 0., 2.],
                         [1.2345678901234567, -0.0, -5.e-14], [3., 4.5678, np.pi]], np.float64),
        "intensity": np.array([-(2**31), 2**31-1, 12, -3], np.int32),
        "point_id": np.array([2**32-1, 15, 3, 1], np.uint32),
        "class_id": np.array([7, 1, 0, 7], np.uint8),
    }


def subset(values, selection):
    return {key: arr[selection] for key, arr in values.items()}


class Writer(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root/"样本 01.npz"

    def assert_npz(self, expected):
        with np.load(self.path, allow_pickle=False) as output:
            self.assertEqual(set(output.files), set(expected))
            for key, arr in expected.items():
                self.assertEqual(output[key].dtype, arr.dtype)
                self.assertEqual(output[key].shape, arr.shape)
                self.assertEqual(output[key].tobytes(), arr.tobytes(), key)

    def test_npz_csv_and_pts_round_trip_original_precision_and_order(self):
        src = example()
        expected = subset(src, [0, 2, 1, 3])

        def blocks():
            for selection in (slice(0, 0), slice(None, None, 2), slice(0, 0), slice(1, None, 2)):
                yield subset(src, selection)

        with patch.object(writer, "_TEXT_ROWS", 3), patch.object(writer, "_IO_BYTES", 23):
            report = writer.write_sample(self.path, blocks(), pts=True)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["count"], 4)
        self.assertEqual(report["counts"], [1, 1, 0, 0, 0, 0, 0, 2])
        self.assertEqual(set(report["files"]), {self.path.with_suffix(s).name
                                                for s in (".npz", ".pts", ".csv")})
        self.assertEqual({x.name for x in self.root.iterdir()}, set(report["files"]))
        for name, digest in report["files"].items():
            self.assertEqual(hashlib.sha256((self.root/name).read_bytes()).hexdigest(), digest)
        self.assert_npz(expected)

        with self.path.with_suffix(".csv").open(encoding="utf8", newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, ["row_id", "point_id", "class_id"])
            table = [[int(row[key]) for key in reader.fieldnames] for row in reader]
        self.assertEqual(table, [[i+1, int(pid), int(label)] for i, (pid, label) in enumerate(
            zip(expected["point_id"], expected["class_id"]))])

        cloud = open_cloud(self.path.with_suffix(".pts"), self.root/"cache")
        part = cloud.section(*cloud.s_range)
        order = np.argsort(part["id"])
        np.testing.assert_array_equal(part["id"][order], np.arange(1, 5))
        np.testing.assert_array_equal(part["intensity"][order], expected["intensity"])
        coords = np.column_stack([part[k][order] for k in "xyz"])
        self.assertEqual(coords.tobytes(), expected["xyz"].tobytes())

    def test_npz_only_snapshots_one_shot_reused_buffer(self):
        block = example()
        expected = {k: np.concatenate((v, v[::-1])) for k, v in block.items()}

        def reused():
            yield block
            for arr in block.values():
                arr[:] = arr[::-1]
            yield block
            for arr in block.values():
                arr.fill(0)

        result = writer.write_sample(self.path, reused())
        self.assertEqual(result["count"], 8)
        self.assertEqual(result["counts"], [2, 2, 0, 0, 0, 0, 0, 4])
        self.assertEqual(list(self.root.iterdir()), [self.path])
        self.assert_npz(expected)

    def test_large_full_block_crosses_copy_boundaries(self):
        n = 131072
        data = {"xyz": np.arange(n*3, dtype=np.float64).reshape(n, 3)/7.,
                "class_id": np.arange(n, dtype=np.uint8) % 8,
                "point_id": np.arange(n, 0, -1, dtype=np.uint32),
                "intensity": -np.arange(n, dtype=np.int32)}
        report = writer.write_sample(self.path, iter([data]))
        self.assertEqual(report["counts"], [n//8]*8)
        self.assert_npz(data)

    def test_invalid_data_empty_input_or_iterator_failure_cleans_all_files(self):
        def fail():
            yield example()
            raise RuntimeError("生成失败")

        for field, value in (("xyz", np.full((4, 3), np.nan)), ("xyz", np.empty((4, 2))),
                             ("point_id", np.array([1, 2, 0, 4], np.uint32)),
                             ("class_id", np.array([0, 1, 8, 7], np.uint8)),
                             ("intensity", np.zeros(4, np.float64))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                writer.write_sample(self.path, iter([example(), {**example(), field: value}]), pts=True)
            self.assertEqual(list(self.root.iterdir()), [])
        with self.assertRaises(ValueError):
            writer.write_sample(self.path, [subset(example(), slice(0, 0))], pts=True)
        with self.assertRaisesRegex(RuntimeError, "生成失败"):
            writer.write_sample(self.path, fail(), pts=True)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cancellation_before_during_and_after_writing(self):
        for stage in ("start", "input", ".pts", ".npz", "digest"):
            stopped = False

            def blocks():
                nonlocal stopped
                yield example()
                if stage == "input":
                    stopped = True
                yield example()

            def cancel():
                return (stage == "start" or stopped or
                        (stage.startswith(".") and self.path.with_suffix(stage).exists()))

            original = writer._digest
            def digest(path, check):
                nonlocal stopped
                stopped = stage == "digest"
                return original(path, check)

            with self.subTest(stage=stage), patch.object(writer, "_digest", digest), \
                    self.assertRaises(InterruptedError):
                writer.write_sample(self.path, blocks(), pts=True, cancelled=cancel)
            self.assertEqual(list(self.root.iterdir()), [])

    def test_existing_and_concurrent_destinations_are_not_replaced(self):
        for suffix in (".pts", ".csv", ".npz"):
            target = self.path.with_suffix(suffix)
            def race():
                yield example()
                target.write_bytes(b"existing")

            for blocks in (race(), [example()]):
                with self.subTest(suffix=suffix), self.assertRaises(FileExistsError):
                    writer.write_sample(self.path, blocks, pts=True)
                self.assertEqual(list(self.root.iterdir()), [target])
                self.assertEqual(target.read_bytes(), b"existing")
            target.unlink()

    def test_write_failure_rolls_back_all_generated_siblings(self):
        with patch.object(writer, "_archive", side_effect=OSError("写盘失败")), \
                self.assertRaisesRegex(OSError, "写盘失败"):
            writer.write_sample(self.path, [example()], pts=True)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
