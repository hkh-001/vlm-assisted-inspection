"""机房巡检 v1：图像级评分。

只做三件事：
1. 首轮主表——按真值分两行，统计 判异常/判正常/弃权/失败 四列
2. 三条退化基线（全部报异常 / 全部报正常 / 全部弃权）
3. 两轮一致性（分母只计两轮都有效的样本）

不做类别命中、不做定位精度。
"""
import argparse
import csv
import json
from pathlib import Path

VERDICTS = ("abnormal", "normal", "null", "failed")
LABELS = {"abnormal": "判异常", "normal": "判正常", "null": "弃权", "failed": "失败"}


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {r["sample_id"]: r for r in csv.DictReader(stream)}


def read_predictions(path):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute(manifest, predictions, round_no=1):
    picks = [r for r in predictions if r["run"] == round_no]
    if not picks:
        raise ValueError(f"没有第 {round_no} 轮的记录")

    table = {t: {v: 0 for v in VERDICTS} for t in ("abnormal", "normal")}
    for r in picks:
        truth = manifest[r["sample_id"]]["truth"].strip()
        table[truth][r["verdict"]] += 1

    n_ab = sum(table["abnormal"].values())
    n_no = sum(table["normal"].values())

    tp = table["abnormal"]["abnormal"]
    fn = table["abnormal"]["normal"]
    tn = table["normal"]["normal"]
    fp = table["normal"]["abnormal"]

    def baseline(verdict):
        """退化策略下，两行真值各自的完整四态分布（不只是被判定的那一档）。"""
        return {"truth_abnormal": {v: (n_ab if v == verdict else 0) for v in VERDICTS},
                "truth_normal": {v: (n_no if v == verdict else 0) for v in VERDICTS}}

    baselines = {
        "all_abnormal": baseline("abnormal"),
        "all_normal": baseline("normal"),
        "all_null": baseline("null"),
    }

    per_sample = {}
    for r in predictions:
        per_sample.setdefault(r["sample_id"], {})[r["run"]] = r["verdict"]
    both_valid = same = 0
    for verdicts in per_sample.values():
        pair = [verdicts.get(1), verdicts.get(2)]
        if None in pair or "failed" in pair:
            continue
        both_valid += 1
        same += pair[0] == pair[1]

    return {
        "round": round_no,
        "sample_counts": {"abnormal": n_ab, "normal": n_no},
        "truth_abnormal": table["abnormal"],
        "truth_normal": table["normal"],
        "confusion": {"tp": tp, "fn": fn, "tn": tn, "fp": fp},
        "baselines": baselines,
        "both_valid": both_valid,
        "same_verdict": same,
        "rounds_recorded": max((r["run"] for r in predictions), default=0),
    }


def markdown(m):
    lines = ["# 机房巡检 v1 · 图像级结果", ""]
    lines.append(f"首轮记录：异常 {m['sample_counts']['abnormal']} 张、正常 {m['sample_counts']['normal']} 张。"
                 "类别、描述、位置不计分，见复核表。")
    lines += ["", "## 主表（首轮）", "",
              "| 真值 | 判异常 | 判正常 | 弃权 | 失败 | 合计 |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, name in (("truth_abnormal", "异常"), ("truth_normal", "正常")):
        row = m[key]
        total = sum(row.values())
        lines.append(f"| {name} | {row['abnormal']} | {row['normal']} | {row['null']} | {row['failed']} | {total} |")
    c = m["confusion"]
    lines += ["", "## 基线（同口径，用来判断模型是否只靠「全说有问题」拿分）", "",
              "| 策略 | 异常图·判异常 | 异常图·判正常 | 异常图·弃权 | 异常图·失败 | "
              "正常图·判异常 | 正常图·判正常 | 正常图·弃权 | 正常图·失败 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, name in (("all_abnormal", "全部报异常"), ("all_normal", "全部报正常"), ("all_null", "全部弃权")):
        b = m["baselines"][key]
        cells = [b["truth_abnormal"][v] for v in VERDICTS] + [b["truth_normal"][v] for v in VERDICTS]
        lines.append("| " + name + " | " + " | ".join(str(c) for c in cells) + " |")
    lines += ["", "## 一致性", "",
              f"两轮均有效：{m['both_valid']} 张；其中三态判断一致：{m['same_verdict']} 张。"
              "只统计两轮都有效的样本，不把两轮当独立样本。"]
    lines += ["", "## 四格计数", "",
              f"命中 TP={c['tp']}，漏报 FN={c['fn']}，判正常 TN={c['tn']}，误报 FP={c['fp']}。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--round", type=int, default=1)
    args = parser.parse_args()
    out = args.predictions.parent
    try:
        m = compute(read_manifest(args.manifest), read_predictions(args.predictions), args.round)
        (out / "score.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "score.md").write_text(markdown(m), encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({"counts": m["sample_counts"], "confusion": m["confusion"],
                      "both_valid": m["both_valid"], "same_verdict": m["same_verdict"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
