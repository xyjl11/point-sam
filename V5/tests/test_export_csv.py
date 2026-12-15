import codecs
import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.annotations import AnnotationStore
from src.export_csv import ExportCancelled, export_labeled_points


class CsvExportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.source = self.home / "十号线 原始数据.pts"
        self.output = self.home / "导出"
        self.original = (b"  5  \r\n+01.2000\t-0.0000000000000000001 2.56E+02 -0012\r\n"
                         b"3 4 5 +80\n0 -1 2 0\n4 5 6 -8\r\n0.25   .50   1.  +0012.00")
        self.source.write_bytes(self.original)
        self.sha = hashlib.sha256(self.original).hexdigest()
        self.store = AnnotationStore(self.home / "project", self.sha, 5)

    def export(self, snapshot=None, **kw):
        return export_labeled_points(self.source, snapshot, self.sha, 5, self.output, **kw)

    def rows(self, path):
        self.assertTrue(path.read_bytes().startswith(codecs.BOM_UTF8))
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.reader(f))

    def test_original_text_including_precision_signed_scientific_and_final_unterminated_row(self):
        self.store.assign([5],2)
        self.store.assign([1],1)
        self.store.assign([4],3)
        snapshot = self.store.export_snapshot()
        self.assertFalse(snapshot.flags.writeable)
        self.store.assign([1],0)
        self.store.assign([3],2)
        events = []
        with patch("src.export_csv._CHUNK", 13):
            result = self.export(snapshot, progress=lambda f,m:events.append((f,m)))
        self.assertEqual([f for f,_ in events], sorted(f for f,_ in events))
        self.assertEqual((events[0][0], events[-1][0]), (0., 1.))
        self.assertEqual(result.count, 3)
        self.assertEqual(result.class_counts, {1:1,2:1,3:1,4:0,5:0,6:0,7:0})
        self.assertEqual(result.csv_path.parent, result.directory)
        self.assertEqual(result.dictionary_path.parent, result.directory)
        self.assertIn("仅已标点", result.csv_path.name)
        self.assertEqual(self.rows(result.csv_path),[
            ["point_id","x","y","z","source_value","class_id","class_name"],
            ["1","+01.2000","-0.0000000000000000001","2.56E+02","-0012","1","管线"],
            ["4","4","5","6","-8","3","箱柜"],
            ["5","0.25",".50","1.","+0012.00","2","支架"]])
        self.assertEqual(self.rows(result.dictionary_path),[
            ["class_id","class_name"],["0","未标"],["1","管线"],["2","支架"],["3","箱柜"],
            ["4","衬砌"],["5","轨道"],["6","轨枕"],["7","道床"]])
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_saved_then_reopened_and_repeated_exports_do_not_overwrite(self):
        self.store.assign([5,2],2)
        self.store.assign([3],1)
        self.store.assign([5],1)
        self.store.undo()
        self.store.save((1,1.25))
        first = self.export(self.store.export_snapshot())
        reopened = AnnotationStore(self.home/"project", self.sha, 5)
        second = self.export(reopened.export_snapshot())
        self.assertEqual([first.count, second.count],[3,3])
        self.assertNotEqual(first.directory, second.directory)
        self.assertEqual(first.csv_path.read_bytes(), second.csv_path.read_bytes())
        self.assertEqual(len(list(self.output.iterdir())),2)

    def test_no_confirmed_points(self):
        self.assertIsNone(self.store.export_snapshot())
        self.store.assign([1],3)
        self.store.assign([1],0)
        self.assertIsNone(self.store.export_snapshot())
        for labels in (None,np.zeros(5,np.uint8)):
            with self.assertRaisesRegex(ValueError, "没有已确认"):
                self.export(labels)
        self.assertFalse(self.output.exists())

    def test_wrong_identity_in_unselected_line_and_rollback(self):
        self.store.assign([1],1)
        self.source.write_bytes(self.original.replace(b"4 5 6 -8",b"4 5 6 -9"))
        with self.assertRaisesRegex(ValueError, "指纹"):
            self.export(self.store.export_snapshot())
        self.assertEqual(list(self.output.iterdir()),[])

    def test_bad_count_empty_row_and_unknown_class(self):
        self.store.assign([1],2)
        raw = self.original
        # Blank row replaces a real unselected row; even the physical line count matches.
        for malformed,reason in [(raw.replace(b"3 4 5 +80",b" \t"), "空行"),
                                 (raw.replace(b"3 4 5 +80\n",b""), "点数"),
                                 (raw.replace(b"5  \r\n",b"6  \r\n"), "点数"),
                                 (raw+b"\n0 0 0 0","点数"),
                                 (raw.replace(b"2.56E+02",b"nan"),"有效")]:
            self.source.write_bytes(malformed)
            self.sha = hashlib.sha256(malformed).hexdigest()
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.export(self.store.export_snapshot())
            self.assertEqual(list(self.output.iterdir()),[])
        with self.assertRaisesRegex(ValueError, "未知类别"):
            self.export(np.array([0,0,8,0,1],np.uint8))
        with self.assertRaisesRegex(ValueError, "类型或点数"):
            self.export(np.ones(4,np.uint8))

    def test_chunk_alignment_and_cancellation_keep_previous_outputs_unchanged(self):
        self.store.assign([2,3],1)
        self.store.assign([5],3)
        snap = self.store.export_snapshot()
        for size in (1,12,37,97):
            with patch("src.export_csv._CHUNK",size):
                old = self.export(snap)
            self.assertEqual([r[0] for r in self.rows(old.csv_path)[1:]],["2","3","5"])
        before = sorted(self.output.iterdir())
        old_data = old.csv_path.read_bytes()
        for threshold in (.001, 1.):
            stop = []
            with patch("src.export_csv._CHUNK",24), self.assertRaises(ExportCancelled):
                self.export(snap, progress=lambda fraction,_:stop.append(fraction),
                            cancelled=lambda:bool(stop and stop[-1]>=threshold))
            self.assertEqual(sorted(self.output.iterdir()),before)
            self.assertEqual(old.csv_path.read_bytes(),old_data)


if __name__=="__main__":
    unittest.main()
