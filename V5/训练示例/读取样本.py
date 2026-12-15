"""只需 NumPy。执行 python 读取样本.py "样本目录" 或传入清单、单个 .npz。

逐个样本载入内存，再按行分批。训练与验证如需分开，应在增强前按源文件
source_sha256 整组划分。本例将清单内的原图和增强副本全部用作训练样本。
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np


MANIFEST = "样本清单.json"
LABELS = ("忽略", "管线", "支架", "箱柜", "衬砌", "轨道", "轨枕", "道床")
IGNORE = -100


def _local(folder, name):
    if not isinstance(name, str) or not name or any(c in name for c in "/\\:") or name in (".", ".."):
        raise ValueError(f"清单文件名越界或无效，{name!r}")
    path = (folder / name).resolve()
    if path.parent != folder or not path.is_file():
        raise ValueError(f"文件缺失或越界，{name}")
    return path


def _verify(folder, sample):
    files = sample["files"]
    if not isinstance(files, dict) or sample["name"] not in files:
        raise ValueError("清单缺少样本校验值")
    for name, expected in files.items():
        digest = hashlib.sha256()
        with _local(folder, name).open("rb") as f:
            while data := f.read(1 << 20):
                digest.update(data)
        if digest.hexdigest() != str(expected).lower():
            raise ValueError(f"{name} 的 SHA-256 校验失败")


def _read(path, entry=None, source=None, limit=2**32-1):
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != ["class_id", "intensity", "point_id", "xyz"]:
            raise ValueError(f"{path.name} 的字段不符合样本格式")
        xyz, labels = data["xyz"], data["class_id"]
        ids, intensity = data["point_id"], data["intensity"]
    n = ids.size
    if (not n or xyz.shape != (n, 3) or xyz.dtype != np.float64 or not np.isfinite(xyz).all()
            or labels.shape != (n,) or labels.dtype != np.uint8 or labels.max() > 7
            or ids.shape != (n,) or ids.dtype != np.uint32 or ids.min() < 1 or int(ids.max()) > limit
            or intensity.shape != (n,) or intensity.dtype != np.int32):
        raise ValueError(f"{path.name} 的形状、类型、坐标、类别或点号无效")
    if entry is None:
        center = xyz.mean(axis=0)
        group = index = None
    else:
        if entry["count"] != n or entry["counts"] != np.bincount(labels, minlength=8).tolist():
            raise ValueError(f"{path.name} 的点数或类别统计与清单不符")
        center = np.asarray(entry["center"], dtype=np.float64)
        group, index = entry["group"], entry["index"]
        if (center.shape != (3,) or not np.isfinite(center).all() or not isinstance(group, str)
                or not group or type(index) is not int or index < 0):
            raise ValueError(f"{path.name} 的中心、分组或序号无效")

    # 大地坐标先用双精度相减，再转为模型输入。原点号和强度保持整数。
    xyz -= center
    xyz = xyz.astype(np.float32)
    if not np.isfinite(xyz).all():
        raise ValueError(f"{path.name} 的相对坐标超出 float32 范围")
    target = labels.astype(np.int64) - 1
    target[labels == 0] = IGNORE
    return dict(name=path.name, source_sha256=source, group=group, index=index, center=center,
                xyz=xyz, target=target, point_id=ids, intensity=intensity)


def iter_samples(path):
    """单独传入 NPZ 时优先查同目录清单。无清单时只能检查数组并按均值居中。"""
    path = Path(path)
    single = path.name if path.is_file() and path.suffix.lower() == ".npz" else None
    if not (single or path.is_dir() or path.name == MANIFEST):
        raise ValueError("请传入样本目录、样本清单.json 或 .npz 文件")
    folder = (path if path.is_dir() else path.parent).resolve()
    if single and not (folder / MANIFEST).exists():
        yield _read(_local(folder, single))
        return

    doc = json.loads(_local(folder, MANIFEST).read_text("utf-8-sig"))
    source, limit, entries = doc["source_sha256"], doc["source_count"], doc["samples"]
    if (doc["schema"] != 1 or not re.fullmatch(r"[a-fA-F0-9]{64}", source)
            or type(limit) is not int or not 0 < limit < 2**32 or not isinstance(entries, list) or not entries):
        raise ValueError("样本清单版本、源文件信息或样本列表无效")
    names = [entry["name"] for entry in entries]
    if len(set(names)) != len(names) or (single and single not in names):
        raise ValueError("清单存在重名或未收录指定样本")
    for entry in entries:
        if single and entry["name"] != single:
            continue
        file = _local(folder, entry["name"])
        if file.suffix.lower() != ".npz":
            raise ValueError("清单中的样本必须是 NPZ 文件")
        _verify(folder, entry)
        yield _read(file, entry, source.lower(), limit)


def iter_batches(sample, size=65536):
    """切片与原数组共享内存。每批依次返回坐标、训练标签、源点号、强度。"""
    if size <= 0:
        raise ValueError("批次点数须为正整数")
    for start in range(0, len(sample["target"]), size):
        yield tuple(sample[k][start:start+size] for k in ("xyz", "target", "point_id", "intensity"))


def _accumulate(sample, counts, size):
    for xyz, target, point_id, intensity in iter_batches(sample, size):
        # 可在这里接入训练代码，损失函数设置 ignore_index=-100。
        counts[0] += np.count_nonzero(target == IGNORE)
        counts[1:] += np.bincount(target[target != IGNORE], minlength=7)


def main():
    parser = argparse.ArgumentParser(description="校验点云训练样本，按源文件统计类别点数。")
    parser.add_argument("paths", nargs="+", help="目录、样本清单.json 或 .npz 文件")
    parser.add_argument("--batch-size", type=int, default=65536, help="每批点数，默认 65536")
    args = parser.parse_args()
    groups = {}
    try:
        for path in args.paths:
            for sample in iter_samples(path):
                key = sample["source_sha256"]  # 同一源的所有原图、切片和增强副本属于同一组。
                counts = groups.setdefault(key, np.zeros(8, np.int64))
                _accumulate(sample, counts, args.batch_size)
                kind = "原图" if sample["index"] == 0 else "增强" if key else "独立文件"
                print(f"训练样本  {sample['name']}  {kind}  {len(sample['target']):,} 点")
                del sample  # 读下一个 NPZ 前释放本样本与所有批次切片。
        for key, counts in groups.items():
            print("训练组", key or "无清单，按均值居中，无法核对摘要与来源。请勿用于验证集划分。")
            print("  ".join(f"{name} {n:,}" for name, n in zip(LABELS, counts)))
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as exc:
        parser.error(f"样本读取失败，{exc}")


if __name__ == "__main__":
    main()
