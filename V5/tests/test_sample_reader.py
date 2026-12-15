"""Synthetic samples only. The standalone example is run outside the application."""
import importlib.util
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from src.augment_writer import write_sample


SCRIPT = Path(__file__).resolve().parents[1]/"训练示例"/"读取样本.py"
spec = importlib.util.spec_from_file_location("sample_reader", SCRIPT)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


class SampleReader(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"隧道训练 样本"
        self.root.mkdir()
        self.manifest = self.root/"样本清单.json"
        self.center = np.array([40000000., -3100000., 546.])
        self.data = {
            "xyz": self.center + np.arange(24).reshape(8, 3)*.001,
            "class_id": np.arange(8, dtype=np.uint8),
            "point_id": np.arange(20, 12, -1, dtype=np.uint32),
            "intensity": np.array([-(2**31), -24, 0, 1, 122, 1024, 8192, 2**31-1], np.int32),
        }
        self.doc = dict(schema=1, source_sha256="a"*64, source_count=20, samples=[])
        for i in range(2):
            path = self.root/f"样本_{i}.npz"
            info = write_sample(path, [self.data], pts=i == 1)
            self.doc["samples"].append(dict(name=path.name, group=f"区段{i}", index=i,
                                            center=self.center.tolist(), **info))
        self.save()

    def save(self):
        self.manifest.write_text(json.dumps(self.doc, ensure_ascii=False), "utf-8")

    def test_files_batches_and_train_group(self):
        rows = list(reader.iter_samples(self.root))
        self.assertEqual([s["index"] for s in rows], [0, 1])
        self.assertEqual({s["source_sha256"] for s in rows}, {"a"*64})
        self.assertNotEqual(rows[0]["group"], rows[1]["group"])
        selected, = reader.iter_samples(self.root/"样本_1.npz")
        np.testing.assert_array_equal(selected["center"], self.center)
        for sample in (selected, *rows):
            self.assertEqual(sample["xyz"].dtype, np.float32)
            self.assertEqual(sample["target"].dtype, np.int64)
            np.testing.assert_array_equal(sample["xyz"], (self.data["xyz"]-self.center).astype("f4"))
            np.testing.assert_array_equal(sample["target"], [-100, 0, 1, 2, 3, 4, 5, 6])
            for name in ("point_id", "intensity"):
                self.assertEqual(sample[name].dtype, self.data[name].dtype)
                np.testing.assert_array_equal(sample[name], self.data[name])
            batches = list(reader.iter_batches(sample, 3))
            self.assertEqual([len(batch[0]) for batch in batches], [3, 3, 2])
            for i, key in enumerate(("xyz", "target", "point_id", "intensity")):
                np.testing.assert_array_equal(np.concatenate([b[i] for b in batches]), sample[key])

    def test_command_line_and_chinese_paths(self):
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(SCRIPT),
                                 str(self.manifest), "--batch-size", "3"], cwd=self.root,
                                capture_output=True, encoding="utf-8", check=True)
        self.assertIn("原图", result.stdout)
        self.assertIn("增强", result.stdout)
        self.assertIn("忽略 2", result.stdout)
        self.assertIn("道床 2", result.stdout)
        self.assertEqual(result.stdout.count("训练组"), 1)

    def test_standalone_npz_uses_mean_without_claiming_source(self):
        self.manifest.unlink()
        sample, = reader.iter_samples(self.root/"样本_0.npz")
        self.assertIsNone(sample["source_sha256"])
        np.testing.assert_array_equal(sample["center"], self.data["xyz"].mean(axis=0))

    def test_tampered_main_or_sibling_rejected_before_reading(self):
        for suffix in (".npz", ".csv", ".pts"):
            path = self.root/("样本_1"+suffix)
            original = path.read_bytes()
            path.write_bytes(original + b"changed")
            with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, "SHA-256"):
                list(reader.iter_samples(self.root/"样本_1.npz"))
            path.write_bytes(original)

    def test_paths_cannot_leave_sample_directory(self):
        other = self.root.parent/"other.csv"
        other.write_bytes(b"private")
        files = self.doc["samples"][0]["files"]
        for name in ("../other.csv", "..\\other.csv", str(other), "C:\\other.csv"):
            files[name] = hashlib.sha256(other.read_bytes()).hexdigest()
            self.save()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "越界"):
                list(reader.iter_samples(self.manifest))
            del files[name]

    def test_wrong_counts_center_source_and_classes(self):
        for dest, field, value in ((self.doc, "source_count", 18), (self.doc, "source_sha256", "bad"),
                                   (self.doc["samples"][0], "center", [1, 2]),
                                   (self.doc["samples"][0], "count", 7),
                                   (self.doc["samples"][0], "counts", [2]*8)):
            old, dest[field] = dest[field], value
            self.save()
            with self.subTest(field=field), self.assertRaises(ValueError):
                list(reader.iter_samples(self.manifest))
            dest[field] = old
        self.manifest.unlink()
        self.data["class_id"][1] = 8
        np.savez(self.root/"样本_0.npz", **self.data)
        with self.assertRaisesRegex(ValueError, "类别"):
            list(reader.iter_samples(self.root/"样本_0.npz"))
