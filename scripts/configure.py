"""按配置区分主批和可选批，核验最新的运行记录。"""
import json
import os
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
spaces = ("MNI152NLin6Asym", "MNI152NLin2009cAsym")


def batch_key(values):
    """批次的分辨率字段沿用本地配置中的组名。"""
    names = [key[:-3] for key in values if key.endswith("_mm")]
    if len(names) != 1 or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", names[0]):
        raise ValueError("需要唯一的分辨率字段 <组名>_mm")
    return names[0]


def cohort_keys(values):
    second = batch_key(values)
    groups = [k for k, v in values.items() if isinstance(v, dict) and "enabled" in v]
    if len(groups) != 2 or second not in groups or not all(
            re.fullmatch(r"[a-z][a-z0-9_]{0,47}", k) and type(values[k]["enabled"]) is bool
            for k in groups):
        raise ValueError("请核对两个输入组和 enabled 布尔值")
    first = next(k for k in groups if k != second)
    for key, layout in ((first, "flat"), (second, "subject_dirs")):
        if values[key]["enabled"] and values[key].get("layout") != layout:
            raise ValueError(f"{key} 的目录类型应为 {layout}")
    return first, second


def alternate_name():
    """兼容已有的本地配置文件名，遇到多个候选时不自动选用。"""
    files = list((root / "config").glob("*_3mm.json"))
    if not files:
        return "group_b_3mm"
    if len(files) != 1 or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}_3mm", files[0].stem):
        raise ValueError("请仅保留一个有效的 config/*_3mm.json")
    return files[0].stem


def latest_extract(mm: int) -> Path:
    """只核对同一批次的最后一次全量提交，任何一项失败都不向前搜索。"""
    task = "13" if mm == 3 else "05"
    runs = root / "runs"
    source = runs / (alternate_name().removesuffix("_3mm") + "-3mm") if mm == 3 else runs
    marker = "latest-extract-3mm" if mm == 3 else "latest-extract"
    state = runs / "state" / "pipeline"
    candidates = [p for p in source.glob("extract-*")
                  if re.fullmatch(r"extract-\d{8}-\d{6}-\d{9}", p.name)]
    if not candidates:
        sys.exit(f"没有本批次全量提取记录，请先完成任务 {task}。")
    run = max(candidates)
    if not run.is_dir() or run.is_symlink():
        sys.exit(f"任务 {task} 的最新目录异常。")
    last = state / (marker + ".txt")
    if last.exists() and last.read_text("utf8").strip() != str(run):
        sys.exit(f"任务 {task} 最新提交尚未生成完整输出，禁止回退到旧目录。")
    # 另一批次或试跑会更新公共的 status.json，因此优先使用该批次专属状态。
    record = state / (marker + ".json")
    if not record.exists():
        record = state / "status.json"
    if record.is_file():
        rec = json.loads(record.read_text(encoding="utf8"))
        cmd = rec["command"]
        if "extract" in cmd and (any(x.startswith("--") and x.endswith("-3mm") for x in cmd)) == (mm == 3):
            if rec["status"] != "success" or "--out" not in cmd or cmd[cmd.index("--out")+1] != str(run):
                sys.exit(f"任务 {task} 最近一次全量任务未成功或与输出不符，请先用 07 核对。")
    if not (run / "run.json").is_file():
        sys.exit(f"任务 {task} 的最近一次全量提取缺少运行记录。")
    meta = json.loads((run / "run.json").read_text(encoding="utf8"))
    if meta.get("mode") != "extract" or meta.get("status") != "complete":
        sys.exit(f"任务 {task} 的最近一次全量提取未完成，请核对 07 的状态和日志。")
    cohorts = set(meta.get("cohorts", {}))
    second = batch_key(meta)
    value = meta[second + "_mm"]
    single = mm == 2 and len(cohorts) == 1 and second not in cohorts and value is None
    if not single and (value != mm or second not in cohorts):
        sys.exit(f"任务 {task} 的批次记录与 组 B {mm} mm 设置不一致，请核对该次全量提取。")
    if mm == 3 and cohorts != {second}:
        sys.exit("3 mm 批次应仅包含 组 B。")
    return run


def main() -> None:
    action = sys.argv[1]
    if action == "alternate-name":
        print(alternate_name())
        return
    mode = action.removesuffix("3")
    mm = 3 if action.endswith("3") else 2
    if mode == "coverage-input":
        print(latest_extract(mm))
        return

    file = root / "config" / (alternate_name() + ".json" if mm == 3 else "imaging.json")
    values = json.loads(file.read_text(encoding="utf-8-sig"))
    first, second = cohort_keys(values)
    if values[second + "_mm"] != mm:
        sys.exit(f"请在 config/{file.name} 中核对 {second}_mm，应为 {mm}。")
    if mm == 3 and (values[first]["enabled"] is not False or values[second]["enabled"] is not True):
        sys.exit("3 mm 批次必须禁用 组 A 并启用 组 B。")
    cohorts = (second,) if mm == 3 else (first, second)
    if mode == "set-space":
        for key, space in zip(cohorts, sys.argv[2:], strict=True):
            if space not in spaces + ("unknown",):
                sys.exit("不支持的标准空间")
            values[key]["space"] = space
        tmp = file.with_suffix(".partial")
        tmp.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        os.replace(tmp, file)
        print(f"已更新 config/{file.name}", {k: values[k]["space"] for k in cohorts})
        return
    if mode not in {"scan", "trial", "extract"}:
        sys.exit("未知操作")
    if not values.get("thresholds_ml"):
        sys.exit(f"请先在 config/{file.name} 填写已确认的 thresholds_ml。")
    enabled = [k for k in cohorts if values[k]["enabled"] is True]
    if not enabled:
        sys.exit("至少启用一个队列。")
    for key in enabled:
        v = values[key]
        path = Path(v["root"]).expanduser()
        if not path.is_absolute() or not path.is_dir() or not os.access(path, os.R_OK | os.X_OK):
            sys.exit(f"{key} 数据目录不可读或不存在，请核对 config/{file.name}，作业未提交。")
        if mode != "scan" and v["space"] not in spaces:
            task = "11" if mm == 3 else "03"
            sys.exit(f"{key} 请先核对配准所用参考图，再选择任务 {task}。仅有 MNI 和体素大小不足以确定版本。")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, IndexError) as error:
        sys.exit(f"配置或运行记录核查失败，未提交任务。{error}")
