"""Read-only PTS cleanup with byte-preserving row selection and independent digests."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.clean_export import EXCLUDED_NAME, MANIFEST_NAME, PTS_NAME, export_clean


class CleanExportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.path = self.home/"原始.pts"
        self.out = self.home/"副本"
        self.lines = [b"01 2 +3 0\r\n", b"0.125 -1.2345000 2e+00 -0012\n",
                      b"0 0 0 4\n", b"0 0 0 4\n", b"0 -1.0\t 2  08"]
        self.original = b"  5 \r\n" + b"".join(self.lines)
        self.path.write_bytes(self.original)

    def run_export(self, remove, **kwargs):
        return export_clean(self.path, hashlib.sha256(self.original).hexdigest(),
                            len(self.lines), remove, self.out, **kwargs)

    def check(self, dest, remove):
        expected = b"".join(v for i,v in enumerate(self.lines,1) if i not in set(remove))
        body = (dest/PTS_NAME).read_bytes()
        self.assertEqual(body, f"{len(self.lines)-len(remove)}\r\n".encode()+expected)
        with (dest/EXCLUDED_NAME).open(encoding="utf-8-sig", newline="") as f:
            self.assertEqual([int(row["point_id"]) for row in csv.DictReader(f)], list(remove))
        manifest = json.loads((dest/MANIFEST_NAME).read_text("utf8"))
        self.assertEqual(manifest["source_sha256"], hashlib.sha256(self.original).hexdigest())
        self.assertEqual(manifest["source_points"], len(self.lines))
        self.assertEqual(manifest["excluded_points"], len(remove))
        self.assertEqual(manifest["clean_points"], len(self.lines)-len(remove))
        self.assertIn("原点号", manifest["point_id_mapping"])
        for name in (PTS_NAME, EXCLUDED_NAME):
            self.assertEqual(manifest["files"][name], hashlib.sha256((dest/name).read_bytes()).hexdigest())
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_mixed_delimiters_first_last_and_unterminated_final_line(self):
        for limit, remove in ((1,[1,3]),(9,[1,4,5]),(11,[1,2,3,4]),(27,[5]),(32,[2,3,4])):
            events = []
            with self.subTest(limit=limit), patch("src.clean_export._CHUNK", limit):
                dest = self.run_export(np.array(remove, np.uint32),progress=lambda f,msg:events.append(f))
                self.assertEqual(events, sorted(events))
                self.assertEqual((events[0], events[-1]), (0., 1.))
                self.check(dest, remove)
        self.assertEqual(len(list(self.out.iterdir())),5)

    def test_dense_exclusion_preserves_rows_and_freezes_input_at_start(self):
        self.lines = [(f"{i} 0 1 -0004".encode() + (b"\r\n" if i%2 else b"\n")) for i in range(3000)]
        self.lines[-1] = self.lines[-1].strip()
        self.original = b"3000\r\n"+b"".join(self.lines)
        self.path.write_bytes(self.original)
        ids = np.arange(1, 3001, 2, dtype=np.uint32)
        before = ids.copy()
        dest = self.run_export(ids, progress=lambda f,msg:ids.fill(1))
        self.check(dest, before)

    def test_invalid_or_total_exclusion_does_not_write(self):
        for bad in ([], [0], [-1], [6], [2,1], [2,2], [1., 2.], [[1]], [True], [1,2,3,4,5]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.run_export(bad)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_rejects_mismatched_digest_even_if_only_an_excluded_row_changed(self):
        self.path.write_bytes(self.original.replace(b"01 2", b"02 2"))
        with self.assertRaisesRegex(ValueError,"指纹"):
            self.run_export([1])
        self.assertEqual(list(self.out.iterdir()), [])

    def test_bad_header_count_and_blank_row(self):
        for bad in (self.original.replace(b"  5 ",b"  4 "), self.original+b"\n0 1 2 3\n",
                    self.original.replace(self.lines[1], b""), self.original.replace(self.lines[1], b" \t\n")):
            self.path.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "表头|空行|点数"):
                self.run_export([2,5])
            self.assertEqual(list(self.out.iterdir()),[])

    def test_cancel_at_start_write_and_readback_preserves_existing_output(self):
        before = self.run_export([3])
        for threshold in (0.,.1,.81,.96,1.):
            stopped = []
            with self.subTest(threshold=threshold), self.assertRaises(InterruptedError):
                self.run_export([1], progress=lambda f,msg:stopped.append(f) if f >= threshold else None,
                                cancelled=lambda:bool(stopped))
            self.assertEqual(list(self.out.iterdir()), [before])
            self.check(before, [3])

    def test_output_tamper_during_readback_aborts_release(self):
        def alter(f, _):
            if f == .81:
                stage, = self.out.rglob(PTS_NAME)
                stage.write_bytes(stage.read_bytes().replace(b"0.125", b"0.121"))
        with self.assertRaisesRegex(ValueError, "复核"):
            self.run_export([1],progress=alter)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_source_replacement_at_end_aborts_release(self):
        def alter(f, _):
            if f == 1.:
                changed = self.home / "替换.pts"
                changed.write_bytes(self.original.replace(b"0.125", b"0.121"))
                changed.replace(self.path)
        with self.assertRaisesRegex(ValueError, "源 PTS"):
            self.run_export([1],progress=alter)
        self.assertEqual(list(self.out.iterdir()), [])
