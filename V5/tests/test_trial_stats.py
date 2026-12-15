"""Synthetic disjoint point sets for the offline, paired human trial evaluator."""
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest


tool = Path(__file__).resolve().parents[1] / "验收" / "试标统计.py"
spec = importlib.util.spec_from_file_location("trial_stats", tool)
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


class TrialStatsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sha = "a3" * 32
        self.task = self.root / "合成任务表.csv"
        self.row = dict(zip(stats.FIELDS, (
            "T1", self.sha, "A", "测试", "合成目标", "左侧第一段",
            self.points("ref",[1,2,3,4],"approved"), self.points("keep",[5]),
            self.points("ignore",[6]), self.points("init2",[1,2,5,6]),
            self.points("end2",[1,2,3,5],"pending"),self.points("init3",[2,3,4,6],"draft"),
            self.points("end3",[1,2,3,4],"approved"), "10","6","0.35", "30",
            self.points("scope",range(1,7)))))

    def points(self, name, ids, status="", sha=None, plain=False):
        path = self.root / (name + ".csv")
        with path.open("w",encoding="utf-8-sig",newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["point_id"] if plain else ["point_id","source_sha256","status"])
            for pid in ids:
                w.writerow([pid] if plain else [pid,sha or self.sha,status])
        return path.name

    def write(self, *rows):
        with self.task.open("w",encoding="utf-8-sig",newline="") as fp:
            w = csv.DictWriter(fp,fieldnames=stats.FIELDS)
            w.writeheader()
            w.writerows(rows)

    def test_paired_metrics_and_protected_points(self):
        self.write(self.row)
        report = stats.evaluate(self.task)
        item = report["逐任务"][0]
        self.assertEqual(item["V2初选"]["其中忽略"],1)
        self.assertAlmostEqual(item["V2初选"]["选准率"],2/3)
        self.assertEqual(item["V2初选"]["找回率"],.5)
        self.assertEqual(item["V2终选"]["IoU"],.6)
        self.assertEqual(item["V3初选"]["选准率"],1)
        self.assertEqual(item["V3初选"]["找回率"],.75)
        self.assertEqual(item["V3终选"]["IoU"],1)
        summary = report["按扫描仪及场景"][0]
        self.assertEqual(summary["V2"]["终选保护点入选合计"],1)
        self.assertEqual(summary["V3"]["终选保护点入选合计"],0)
        self.assertEqual(summary["配对节时率中位数"],.4)
        self.assertEqual(summary["V3首段等待秒中位数"],.35)

    def test_grouping_and_median_of_paired_times(self):
        other = dict(self.row,任务编号="T2",V2总秒数="100",V3总秒数="150",V3首段等待秒="")
        self.write(self.row,other,dict(self.row,任务编号="T3",场景="其他"),dict(self.row,任务编号="T4",扫描仪="B"))
        report = stats.evaluate(self.task)
        self.assertEqual(len(report["按扫描仪"]),2)
        self.assertEqual(len(report["按扫描仪及场景"]),3)
        paired = report["按扫描仪及场景"][0]
        self.assertAlmostEqual(paired["配对节时率中位数"],-.05)
        self.assertEqual(paired["首段计时任务"],1)
        self.assertEqual(report["按扫描仪"][0]["配对节时率中位数"],.4)

    def test_empty_target_and_empty_proposal(self):
        empty = self.points("empty",[])
        self.write(dict(self.row,V3初选CSV=empty,V3终选CSV=empty),
                   dict(self.row,任务编号="T2",已复核参考CSV=empty,V3首段等待秒=""))
        report = stats.evaluate(self.task)
        missed, blank = report["逐任务"]
        self.assertIsNone(missed["V3初选"]["选准率"])
        self.assertEqual(missed["V3初选"]["找回率"],0)
        self.assertEqual(missed["V3终选"]["IoU"],0)
        self.assertIsNone(blank["V3终选"]["IoU"])
        self.assertIsNone(blank["V3初选"]["找回率"])
        group = report["按扫描仪"][0]
        self.assertEqual(group["V3"]["无目标初选误选合计"],3)
        self.assertEqual(group["V3"]["无目标终选误选合计"],4)
        self.assertEqual(group["V3"]["正例无有效候选任务"],1)
        self.assertIsNone(group["V3"]["初选选准率中位数"])

    def test_invalid_measurements_fail_with_row_context(self):
        for field,bad,expected in [
                ("已复核参考CSV",self.row["V3初选CSV"],"approved"),
                ("V3终选CSV",self.row["V3初选CSV"],"草稿"),
                ("V2初选CSV",self.points("duplicate",[2,2]),"重复点号"),
                ("V2初选CSV",self.points("outside",[20]),"范围"),
                ("V2初选CSV",self.points("overflow",[31]),"超出"),
                ("V2初选CSV",self.points("zero",[0]),"point_id"),
                ("V2初选CSV",self.points("wrong",[3],sha="d"*64),"源指纹"),
                ("保护点CSV",self.points("overlap",[4]),"重叠"),
                ("忽略点CSV",self.points("ignore2",[5]),"重叠"),
                ("源SHA256","123","指纹"),
                ("V2总秒数","0","有限"),
                ("V3总秒数","NaN","有限"),
                ("V3首段等待秒","20","长于")]:
            with self.subTest(field=field,bad=bad):
                self.write({**self.row,field:bad})
                with self.assertRaisesRegex(ValueError, "第 2 行.*"+expected):
                    stats.evaluate(self.task)
        self.write(self.row,self.row)
        with self.assertRaisesRegex(ValueError,"重复任务编号"):
            stats.evaluate(self.task)

    def test_legacy_column_only_and_missing_files(self):
        row = dict(self.row,V2终选CSV=self.points("legacy",[1,2,3],plain=True),忽略点CSV="")
        row["范围点号CSV（选填）"] = ""
        row["源点数（选填）"] = ""
        self.write(row)
        item = stats.evaluate(self.task)["逐任务"][0]
        self.assertEqual(item["点表缺指纹"],["V2终选CSV"])
        self.assertIsNone(item["范围点数"])
        self.write(dict(self.row,V3初选CSV="missing.csv"))
        with self.assertRaisesRegex(ValueError,"missing.csv"):
            stats.evaluate(self.task)
        (self.root/"bad.csv").write_text("bad\n1\n",encoding="utf8")
        self.write(dict(self.row,V3初选CSV="bad.csv"))
        with self.assertRaisesRegex(ValueError,"缺列 point_id"):
            stats.evaluate(self.task)

    def test_cli_writes_only_new_files(self):
        out = self.root / "report.json"
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            stats.main(["--template",str(self.task)])
            self.assertTrue(self.task.read_bytes().startswith(b"\xef\xbb\xbf"))
            with self.assertRaisesRegex(ValueError,"尚无配对任务"):
                stats.evaluate(self.task)
            self.write(self.row)
            stats.main([str(self.task),"--output",str(out)])
            saved = out.read_bytes()
            self.assertEqual(json.loads(saved)["逐任务"][0]["任务编号"],"T1")
            with self.assertRaises(SystemExit):
                stats.main([str(self.task),"--output",str(out)])
            self.assertEqual(saved,out.read_bytes())
            with self.assertRaises(FileExistsError):
                stats.template(self.task)


if __name__ == "__main__":
    unittest.main()
