"""按独立受试者汇总已完成的影像提取结果，仅作分布与预设界值覆盖描述。"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from configure import batch_key

# 顺序与输出表一致。单指标运行只汇总第一项。
labels = {
    "total_wll_ml": "Total-WLL（mL）",
    "max_wll": "Max-WLL（1 mm 网格加权体素数）",
    "grid_ps": "Grid-PS（%）",
    "radial_ps": "Radial-PS（%）",
    "max_ps": "Max-PS（%）",
    "weighted_max_ps": "Weighted Max-PS（%）",
}
quantiles = ("min", "q25", "median", "q75", "max")
tolerance_ml = 1e-12


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def distribution(data: list[float]) -> dict:
    points = [None] * 5
    if data:
        points = np.percentile(data, [0, 25, 50, 75, 100], method="linear").tolist()
    return {"n": len(data), "zero": data.count(0.), **dict(zip(quantiles, points))}


def reached(total, point):
    # 只容忍浮点积分尾差，零负荷不会落入任何正界值组。
    return (total >= point) | ((total > 0) & np.isclose(total, point, rtol=0, atol=tolerance_ml))


def summarize(file: Path, cohort: str, metadata: dict, mode: str, thresholds: list,
              mm=None, pair_data=None) -> dict:
    # 解析与校验使用同一份字节快照，避免先核对后重新打开已变化的文件。
    raw = file.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    require(sha == metadata.get("table_sha256"), f"{cohort} 影像表 SHA-256 校验失败")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    columns = reader.fieldnames or []
    required = {"cohort", "subject_id", "status", *labels}
    if pair_data is not None:
        required.update(["flipped", "resolution_mm"])
    require(len(columns) == len(set(columns)) and required <= set(columns),
            f"{cohort} 影像表缺列或表头重复")
    values = {k: [] for k in labels if mode == "six" or k == "total_wll_ml"}
    states = Counter()
    resolution_counts = Counter()
    seen = set()
    for row in reader:
        prefix = f"{cohort} 影像表第 {reader.line_num} 行"
        require(None not in row and None not in row.values(), prefix + "列数不符")
        require(row["cohort"] == cohort, prefix + "队列不一致")
        sid, state = row["subject_id"], row["status"]
        require(sid and sid.strip() == sid and sid not in seen, prefix + "编号为空、含首尾空格或重复")
        require(state and state.strip() == state and state.isprintable(), prefix + "状态无效")
        seen.add(sid)
        states[state] += 1
        if state != "ok":
            continue
        resolution = row.get("resolution_mm", "")
        resolution_counts[resolution or "unknown"] += 1
        if mm is not None:
            xyz = [float(v) for v in resolution.split("x")]
            require(len(xyz) == 3 and all(abs(v-mm) <= .01 + 1e-12 for v in xyz),
                    prefix + "分辨率与批次不符")
        for name, vector in values.items():
            try:
                x = float(row[name])
            except (TypeError, ValueError, OverflowError):
                raise ValueError(prefix + f" 的 {name} 缺失或非数值") from None
            require(math.isfinite(x) and x >= 0, prefix + f" 的 {name} 无效")
            if name.endswith("_ps"):
                require(x <= 100 + 1e-10, prefix + f" 的 {name} 不在百分比范围内")
            vector.append(x)
        if pair_data is not None:
            flipped = row["flipped"].lower()
            require(flipped in ("true", "false"), prefix + "翻转标志无效")
            pair_data[sid] = (values["total_wll_ml"][-1], flipped)
    total = np.asarray(values["total_wll_ml"], dtype=float)
    n = len(total)
    require(metadata.get("n", n) == n and metadata.get("unique_ids", len(seen)) == len(seen),
            f"{cohort} 表中人数与 run.json 不符")
    require(metadata.get("status", dict(states)) == dict(states),
            f"{cohort} 表中状态计数与 run.json 不符")
    coverage = []
    for point in thresholds:
        count = int(np.count_nonzero(reached(total, point)))
        coverage.append({"cohort": cohort, "threshold_ml": point, "at_or_above": count,
                         "denominator": n, "proportion": count/n if n else None})
    return {"table_sha256": sha, "unique_ids": len(seen), "n": n,
            "source_resolution_mm": dict(sorted(resolution_counts.items())), "batch_mm": mm,
            "status": dict(sorted(states.items())),
            "unmatched_files": metadata.get("unmatched_files"),
            "metrics": {k: distribution(v) for k, v in values.items()}, "coverage": coverage}


def markdown(report: dict) -> str:
    lines = ["# 全束影像负荷分布与预设界值覆盖", "",
             "各队列单独统计。每位受试者仅计一次，分母为状态 ok 的人数，保留有效零值。"
             "未匹配文件不计入受试者人数。无有效受试者时比例与分位数留空。"]
    for cohort, result in report["cohorts"].items():
        counts = "，".join(f"{k} {v} 人" for k, v in result["status"].items())
        lines.extend(["", f"## {cohort.upper()}", "",
                      f"共 {result['unique_ids']} 个唯一编号，纳入 {result['n']} 人。"
                      + (counts + "。" if counts else "")])
        if result["unmatched_files"] is not None:
            lines.append(f"另有 {result['unmatched_files']} 个文件未匹配编号。")
        if result["batch_mm"] is not None:
            lines.append(f"{cohort.upper()} 来源批次为 {result['batch_mm']} mm。")
        if result["source_resolution_mm"]:
            lines.append("有效影像原始分辨率（mm） " + "，".join(
                f"{key} 共 {n} 人" for key, n in result["source_resolution_mm"].items()) + "。")
        lines.extend(["", "| 指标 | 人数 | 零值人数 | 最小值 | P25 | 中位数 | P75 | 最大值 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for key, metric in result["metrics"].items():
            qs = [f"{metric[q]:.6g}" if metric[q] is not None else "" for q in quantiles]
            lines.append(f"| {labels[key]} | {metric['n']} | {metric['zero']} | " + " | ".join(qs) + " |")
        lines.extend(["", "| Total-WLL 预设界值 | 达到界值人数 | 分母 | 比例 |",
                      "|---|---:|---:|---:|"])
        for entry in result["coverage"]:
            prop = entry["proportion"]
            ratio = f"{prop:.2%}" if prop is not None else ""
            lines.append(f"| ≥ {entry['threshold_ml']} mL | {entry['at_or_above']} "
                         f"| {entry['denominator']} | {ratio} |")
    lines.extend(["", "## 解释范围", "",
                  "界值来自运行前配置。仅衡量本次有效影像覆盖各界值的程度，不使用临床结局，"
                  "不能据此评价预后、推荐治疗或判定界值适用于本地患者。"
                  "队列构成、模板、配准质量和排除情况都可能影响分布。", ""])
    return "\n".join(lines)


def read_meta(inputs: Path) -> dict:
    meta = json.loads((inputs/"run.json").read_text(encoding="utf-8-sig"))
    require(meta.get("mode") == "extract" and meta.get("status") == "complete",
            "只接受已经完成的正式影像提取")
    mode, tables = meta.get("metric_mode"), meta.get("cohorts")
    require(mode in ("six", "total"), "缺少有效的 metric_mode")
    require(isinstance(tables, dict) and 1 <= len(tables) <= 2 and
            all(re.fullmatch(r"[a-z][a-z0-9_]{0,47}", key) for key in tables),
            "run.json 中缺少有效的队列记录")
    second = batch_key(meta)
    mm = meta[second + "_mm"]
    require((second in tables and mm in (2, 3)) or
            (second not in tables and mm is None and len(tables) == 1), "分辨率字段与分组不符")
    thresholds = meta.get("thresholds_ml")
    require(isinstance(thresholds, list) and thresholds and
            all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in thresholds)
            and len(set(thresholds)) == len(thresholds), "预设界值应为不重复的正数列表")
    return meta


def run(inputs: Path, out: Path) -> dict:
    """校验所有启用的队列表后才创建输出，现有目录一律保留。"""
    meta = read_meta(inputs)
    mode, tables, thresholds = meta["metric_mode"], meta["cohorts"], meta["thresholds_ml"]
    report = {"metric_mode": mode, "thresholds_ml": thresholds,
              "comparison_atol_ml": tolerance_ml, "cohorts": {}}
    for cohort, info in sorted(tables.items()):
        require(isinstance(info, dict), "队列元数据无效")
        mm = meta.get(cohort + "_mm")
        report["cohorts"][cohort] = summarize(inputs/cohort/"metrics.csv", cohort, info, mode, thresholds, mm)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (out/"coverage.csv").open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["cohort", "threshold_ml", "at_or_above",
                                             "denominator", "proportion"])
        writer.writeheader()
        for result in report["cohorts"].values():
            writer.writerows(result["coverage"])
    (out/"summary.md").write_text(markdown(report), encoding="utf-8")
    (out/"summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                              allow_nan=False)+"\n", encoding="utf-8")
    return report


def compare_batches(primary: Path, alternative: Path, out: Path) -> dict:
    """先确认两次运行可比，再仅从 组 B 提取同人、同翻转状态的成对结果。"""
    a, b = read_meta(primary), read_meta(alternative)
    second = batch_key(a)
    key_mm = second + "_mm"
    require(second == batch_key(b) and a[key_mm] == 2 and b[key_mm] == 3,
            "依次指定同一组的 2 mm 和 3 mm 批次")
    for key in ("reference", "metric_mode", "thresholds_ml"):
        require(a.get(key) and a[key] == b.get(key), f"两批 {key} 不一致或缺失")
    two, three = {}, {}
    for path, meta, dest in ((primary, a, two), (alternative, b, three)):
        info = meta["cohorts"].get(second)
        require(isinstance(info, dict), "运行缺少 组 B 结果")
        summarize(path/second/"metrics.csv", second, info, meta["metric_mode"],
                  meta["thresholds_ml"], meta[key_mm], dest)
    common = two.keys() & three.keys()
    ids = sorted(k for k in common if two[k][1] == three[k][1])
    x, y = (np.array([table[k][0] for k in ids], dtype=float) for table in (two, three))
    n = len(ids)
    stats = dict(valid_2mm=len(two), valid_3mm=len(three), only_2mm=len(two)-len(common),
                 only_3mm=len(three)-len(common), flip_mismatch=len(common)-n, paired=n,
                 mean_delta_ml=float(np.mean(y-x)) if n else None,
                 median_delta_ml=float(np.median(y-x)) if n else None)
    lines = [f"# {second.upper()} 影像负荷的分辨率比较", "",
             f"2 mm 有效 {len(two)} 人，3 mm 有效 {len(three)} 人。仅 2 mm 有效 {stats['only_2mm']} 人，"
             f"仅 3 mm 有效 {stats['only_3mm']} 人。两批均有效但翻转不一致 {stats['flip_mismatch']} 人。",
             "", f"共同有效且翻转一致 {n} 人。以下只比较这些受试者的 Total-WLL。"]
    if n:
        lines += [f"配对差值（3 mm 减 2 mm）均值 {stats['mean_delta_ml']:.6g} mL，"
                  f"中位数 {stats['median_delta_ml']:.6g} mL。", "",
                  "| 预设界值（mL） | 配对人数 | 2 mm 达标 | 3 mm 达标 | 从低于到达标 | 从达标到低于 |",
                  "|---|---:|---:|---:|---:|---:|"]
    else:
        lines += ["", "没有可配对的受试者，无法估计差值或跨界人数。"]
    rows = []
    for point in a["thresholds_ml"]:
        p, q = reached(x, point), reached(y, point)
        counts = [int(v.sum()) if n else None for v in (p, q, ~p & q, p & ~q)]
        rows.append(dict(**stats, threshold_ml=point, at_or_above_2mm=counts[0],
                         at_or_above_3mm=counts[1], upward=counts[2], downward=counts[3]))
        if n:
            lines.append(f"| {point} | {n} | " + " | ".join(map(str, counts)) + " |")
    lines += ["", "达标仅指负荷达到或超过预设界值。跨界方向由 2 mm 指向 3 mm。"
              "配对分析可能存在选择偏倚，不能将差异全部归因于分辨率。", ""]
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (out/"comparison.csv").open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/"comparison.md").write_text("\n".join(lines), encoding="utf8")
    return {**stats, "thresholds": rows}


def main() -> int:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--alternative", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.alternative is not None:
            result = compare_batches(args.inputs, args.alternative, args.out)
            print("组 B 可配对人数", result["paired"])
            return 0
        report = run(args.inputs, args.out)
    except (ValueError, OSError, csv.Error, OverflowError) as exc:
        print("影像汇总未完成。", exc, file=sys.stderr)
        return 1
    for name, stats in report["cohorts"].items():
        print(name, "有效人数", stats["n"], "总人数", stats["unique_ids"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
