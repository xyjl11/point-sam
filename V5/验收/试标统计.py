"""十号线 V2 / V3 配对试标，用同一目标的人工参考和原始点号评价两版。

每行一项完整的配对任务。各点表使用 UTF-8 CSV，必须有 point_id 列，允许
source_sha256 和 status 列。点表路径相对于任务表。空点集用仅含表头的文件。
若使用 V3 状态列，参考必须为 approved，终选允许 pending 或 approved。
初选、终选、参考都只放本任务的同一目标，不要混入其他目标的点号。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path


FIELDS = (
    "任务编号", "源SHA256", "扫描仪", "场景", "目标", "范围说明",
    "已复核参考CSV", "保护点CSV", "忽略点CSV",
    "V2初选CSV", "V2终选CSV", "V3初选CSV", "V3终选CSV",
    "V2总秒数", "V3总秒数", "V3首段等待秒",
    "源点数（选填）", "范围点号CSV（选填）",
)
REQUIRED = FIELDS[:-2]


def template(path):
    """Create the empty header only. Never replace a user's measurements."""
    with Path(path).open("x", encoding="utf-8-sig", newline="") as fp:
        csv.writer(fp).writerow(FIELDS)


def _rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp, strict=True)
        headers = reader.fieldnames or []
        if len(set(headers)) != len(headers):
            raise ValueError(f"{path} 表头重名。")
        missing = [name for name in required if name not in headers]
        if missing:
            raise ValueError(f"{path} 缺列 {'、'.join(missing)}。")
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{path} 第 {reader.line_num} 行的列数与表头不符。")
            if any(v.strip() for v in row.values()):
                yield reader.line_num, {k:v.strip() for k,v in row.items()}


def _natural(value, label):
    if not re.fullmatch(r"[1-9][0-9]{0,9}", value) or int(value) > 2**32 - 1:
        raise ValueError(f"{label} 需为 1 至 4294967295 的十进制整数。")
    return int(value)


def _seconds(value, field, allow_zero=False):
    try:
        seconds = float(value)
        if math.isfinite(seconds) and (seconds > 0 or (allow_zero and seconds == 0)):
            return seconds
    except ValueError:
        pass
    sign = "非负" if allow_zero else "大于零的"
    raise ValueError(f"{field} 需为{sign}有限数值。")


def _points(path, role, sha, count):
    ids, verified = set(), True
    for line, row in _rows(path, ["point_id"]):
        where = f"{role} {path.name} 第 {line} 行"
        if "source_sha256" in row:
            if row["source_sha256"].lower() != sha:
                raise ValueError(f"{where} 源指纹与任务不符。")
        else:
            verified = False
        if "status" in row:
            status = row["status"].lower()
            if role == "已复核参考CSV" and status != "approved":
                raise ValueError(f"{where} 参考必须为已复核 approved。")
            if role.endswith("终选CSV") and status not in ("pending", "approved"):
                raise ValueError(f"{where} 终选不能使用草稿或模型候选。")
        pid = _natural(row["point_id"], f"{where} 的 point_id")
        if pid > count:
            raise ValueError(f"{where} 点号 {pid} 超出源点数。")
        if pid in ids:
            raise ValueError(f"{where} 重复点号 {pid}。")
        ids.add(pid)
    return ids, verified and bool(ids)


def _measure(selected, reference, protected, ignore):
    valid = selected - ignore
    correct = len(valid & reference)
    extra, missing = len(valid)-correct, len(reference)-correct
    return {
        "入选":len(selected), "其中忽略":len(selected)-len(valid), "计分入选":len(valid),
        "命中":correct, "多选":extra, "漏选":missing,
        "选准率":correct/len(valid) if reference and valid else None,
        "找回率":correct/len(reference) if reference else None,
        "IoU":correct/(len(reference)+extra) if reference else None,
        "保护点入选":len(selected & protected),
    }


def score_task(row, directory):
    missing = [f for f in REQUIRED if not row[f] and f not in ("忽略点CSV","V3首段等待秒")]
    if missing:
        raise ValueError(f"未填写 {'、'.join(missing)}。空集请提供仅含表头的点表。")
    sha = row["源SHA256"].lower()
    if not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("源SHA256 应为完整的 64 位十六进制指纹。")
    count_text = row.get("源点数（选填）")
    count = _natural(count_text,"源点数") if count_text else 2**32-1
    v2 = _seconds(row["V2总秒数"],"V2总秒数")
    v3 = _seconds(row["V3总秒数"],"V3总秒数")
    first = _seconds(row["V3首段等待秒"],"V3首段等待秒",True) if row["V3首段等待秒"] else None
    if first is not None and first > v3:
        raise ValueError("首段等待不能长于 V3 总秒数。")
    note = []
    scope = None

    def read(key):
        path = directory / row[key]
        values, verified = _points(path, key, sha, count)
        if values and not verified:
            note.append(key)
        if scope is not None and not values <= scope:
            raise ValueError(f"{key} 有 {len(values-scope)} 点不在声明的任务范围内。")
        return values

    if row.get("范围点号CSV（选填）"):
        scope = read("范围点号CSV（选填）")
        if not scope:
            raise ValueError("范围点号表为空，无法验证任务边界。")
    ref = read("已复核参考CSV")
    protection = read("保护点CSV")
    ignore = read("忽略点CSV") if row["忽略点CSV"] else set()
    if protection & (ref | ignore):
        raise ValueError("保护点不能和目标参考或忽略点重叠。")
    if ref & ignore:
        raise ValueError("已复核参考与忽略点重叠，请先裁决争议点。")
    result = {k:row[k] for k in FIELDS[:6]}
    result.update({"参考点数":len(ref), "保护点数":len(protection), "忽略点数":len(ignore),
                   "范围点数":len(scope) if scope is not None else None,
                   "点表缺指纹":note, "V2总秒数":v2,"V3总秒数":v3,
                   "配对节时率":1-v3/v2,"V3首段等待秒":first})
    for version in ("V2","V3"):
        for stage in ("初选","终选"):
            name = version + stage
            result[name] = _measure(read(name+"CSV"),ref,protection,ignore)
    return result


def _median(series):
    values = [v for v in series if v is not None]
    return statistics.median(values) if values else None


def summarize(rows):
    positive = [r for r in rows if r["参考点数"]]
    empty = [r for r in rows if not r["参考点数"]]
    out = {
        "任务数":len(rows), "有目标":len(positive), "无目标":len(empty),
        "含保护点任务":sum(bool(r["保护点数"]) for r in rows),
        "已核范围任务":sum(r["范围点数"] is not None for r in rows),
        "配对节时率中位数":_median(r["配对节时率"] for r in rows),
        "首段计时任务":sum(r["V3首段等待秒"] is not None for r in rows),
        "V3首段等待秒中位数":_median(r["V3首段等待秒"] for r in rows),
    }
    for v in ("V2","V3"):
        first, final = v+"初选", v+"终选"
        scored = [r for r in positive if r[final]["IoU"] is not None]
        worst = min(scored, key=lambda r:r[final]["IoU"]) if scored else None
        out[v] = {
            "人工总秒数":sum(r[v+"总秒数"] for r in rows),
            "正例无有效候选任务":sum(not r[first]["计分入选"] for r in positive),
            "初选选准率中位数":_median(r[first]["选准率"] for r in positive),
            "初选找回率中位数":_median(r[first]["找回率"] for r in positive),
            "终选IoU中位数":_median(r[final]["IoU"] for r in positive),
            "终选最差任务":worst["任务编号"] if worst else None,
            "终选最差IoU":worst[final]["IoU"] if worst else None,
            "初选保护点入选合计":sum(r[first]["保护点入选"] for r in rows),
            "终选保护点入选合计":sum(r[final]["保护点入选"] for r in rows),
            "终选波及保护点任务":sum(bool(r[final]["保护点入选"]) for r in rows),
            "无目标初选误选合计":sum(r[first]["多选"] for r in empty),
            "无目标终选误选合计":sum(r[final]["多选"] for r in empty),
        }
    return out


def evaluate(path):
    path = Path(path)
    tasks, seen = [], set()
    devices, scenes = defaultdict(list), defaultdict(list)
    for line, row in _rows(path,REQUIRED):
        try:
            key = row["任务编号"]
            if key in seen:
                raise ValueError(f"重复任务编号 {key}。同一配对任务只填写一行。")
            t = score_task(row,path.parent)
        except (ValueError, OSError, csv.Error) as exc:
            raise ValueError(f"任务表第 {line} 行 · {exc}") from exc
        seen.add(key)
        tasks.append(t)
        devices[t["扫描仪"]].append(t)
        scenes[(t["扫描仪"],t["场景"])].append(t)
    if not tasks:
        raise ValueError("尚无配对任务。请在空白模板里填写实际测量数据。")
    return {
        "口径":[
            "各率以 0 至 1 的比例表示。节时率按 1 − V3总秒数 / V2总秒数 逐任务计算，负值表示变慢。",
            "无目标任务单列误选。正例无有效候选时找回率为零，选准率为空。null 表示无定义或未测，计算中位数时略过。",
            "保护点统计各任务点集交集大小，跨任务相加，不能据此推断工程旧类别是否发生变化。",
            "未提供范围点号表时只采用声明范围。点表缺指纹时需人工核对源文件。无状态列的参考由填表人确认已复核。",
        ],
        "按扫描仪":[dict(扫描仪=k, **summarize(v)) for k,v in devices.items()],
        "按扫描仪及场景":[dict(扫描仪=k, 场景=s, **summarize(v)) for (k,s),v in scenes.items()],
        "逐任务":tasks,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task_csv",nargs="?",type=Path,help="实测任务表 CSV")
    p.add_argument("--template",type=Path,metavar="CSV",help="新建空白试标任务模板")
    p.add_argument("--output",type=Path,metavar="JSON",help="写入新文件，省略则打印 JSON")
    args = p.parse_args(argv)
    try:
        if args.template:
            if args.task_csv or args.output:
                p.error("--template 单独使用，请提供新模板的 CSV 路径。")
            template(args.template)
            print("已创建空白任务表",args.template)
            return
        if not args.task_csv:
            p.error("请指定任务表文件或使用 --template 创建空白模板。")
        raw = json.dumps(evaluate(args.task_csv),ensure_ascii=False,indent=2,allow_nan=False)
        if args.output:
            with args.output.open("x",encoding="utf-8") as f:
                f.write(raw+"\n")
            print("已写入试标统计",args.output)
        else:
            print(raw)
    except (OSError,ValueError,csv.Error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
