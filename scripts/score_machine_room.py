"""机房巡检 v1：图像级评分。

做四件事：
1. 先核对记录完整性——每个 (sample_id, run) 必须恰好出现一次；缺失或重复要报出来，
   并区分「完整批次」与「部分结果」
2. 首轮主表——按真值分两行，统计 判异常/判正常/弃权/失败 四列（pending 不计分）
3. 三条退化基线，与主表同构
4. 两轮一致性（分母只计两轮都有效的样本）

不做类别命中、不做定位精度。
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

VERDICTS = ("abnormal", "normal", "null", "failed")
SCORED_TRUTHS = ("abnormal", "normal")
PENDING = "pending"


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


def check_completeness(manifest, predictions, rounds):
    """返回 (是否完整, 缺失键, 重复键)。键为 (sample_id, run)。"""
    seen = Counter((r["sample_id"], r["run"]) for r in predictions)
    duplicates = sorted(k for k, v in seen.items() if v > 1)
    expected = {(sid, run) for sid in manifest for run in range(1, rounds + 1)}
    missing = sorted(expected - set(seen))
    unknown = sorted(set(seen) - expected)
    complete = not duplicates and not missing and not unknown
    return complete, missing, duplicates, unknown


def compute(manifest, predictions, round_no=1, rounds=None):
    if rounds is None:
        rounds = max((r["run"] for r in predictions), default=0)

    complete, missing, duplicates, unknown = check_completeness(manifest, predictions, rounds)

    picks = [r for r in predictions if r["run"] == round_no]
    if not picks:
        raise ValueError(f"没有第 {round_no} 轮的记录")

    table = {t: {v: 0 for v in VERDICTS} for t in SCORED_TRUTHS}
    pending = {v: 0 for v in VERDICTS}
    for r in picks:
        truth = manifest[r["sample_id"]]["truth"].strip()
        if truth == PENDING:
            pending[r["verdict"]] += 1
        else:
            table[truth][r["verdict"]] += 1

    n_ab = sum(table["abnormal"].values())
    n_no = sum(table["normal"].values())

    def baseline(verdict):
        return {"truth_abnormal": {v: (n_ab if v == verdict else 0) for v in VERDICTS},
                "truth_normal": {v: (n_no if v == verdict else 0) for v in VERDICTS}}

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
        "rounds_expected": rounds,
        "complete": complete,
        "missing": [f"{s}#r{r}" for s, r in missing],
        "duplicates": [f"{s}#r{r}" for s, r in duplicates],
        "unknown": [f"{s}#r{r}" for s, r in unknown],
        "sample_counts": {"abnormal": n_ab, "normal": n_no, "pending": sum(pending.values())},
        "pending_breakdown": pending,
        "truth_abnormal": table["abnormal"],
        "truth_normal": table["normal"],
        "confusion": {"tp": table["abnormal"]["abnormal"], "fn": table["abnormal"]["normal"],
                      "tn": table["normal"]["normal"], "fp": table["normal"]["abnormal"]},
        "baselines": {"all_abnormal": baseline("abnormal"),
                      "all_normal": baseline("normal"),
                      "all_null": baseline("null")},
        "both_valid": both_valid,
        "same_verdict": same,
    }


def markdown(m):
    lines = ["# 机房巡检 v1 · 图像级结果", "",
             "真值来源：目录分组（`异常/` 为 abnormal，顶层为 normal），"
             "已排除 1 张与 `...165000_880` 完全重复的图；评分依据仅为图像级三态。", ""]

    if m["complete"]:
        lines.append(f"**记录完整性：完整**（应到 {sum(m['sample_counts'].values())} 条/轮 × {m['rounds_expected']} 轮，全部到齐、无重复）")
    else:
        lines.append("**⚠️ 部分结果：记录不完整，下表分母仅按已落盘的样本计算，不能当作正式评测。**")
        if m["missing"]:
            lines.append(f"- 缺失 {len(m['missing'])} 条：{', '.join(m['missing'][:10])}")
        if m["duplicates"]:
            lines.append(f"- 重复 {len(m['duplicates'])} 条：{', '.join(m['duplicates'][:10])}")
        if m["unknown"]:
            lines.append(f"- 清单外记录 {len(m['unknown'])} 条：{', '.join(m['unknown'][:10])}")

    lines += ["", f"首轮记录：异常 {m['sample_counts']['abnormal']} 张、正常 {m['sample_counts']['normal']} 张"
                  + (f"、待定 {m['sample_counts']['pending']} 张（不计分）" if m["sample_counts"]["pending"] else "")
                  + "。类别、描述、位置不计分，见复核表。"]

    lines += ["", "## 主表（首轮）", "",
              "| 真值 | 判异常 | 判正常 | 弃权 | 失败 | 合计 |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, name in (("truth_abnormal", "异常"), ("truth_normal", "正常")):
        row = m[key]
        lines.append(f"| {name} | {row['abnormal']} | {row['normal']} | {row['null']} | {row['failed']} | {sum(row.values())} |")
    if m["sample_counts"]["pending"]:
        p = m["pending_breakdown"]
        lines.append(f"| 待定（不计分） | {p['abnormal']} | {p['normal']} | {p['null']} | {p['failed']} | {sum(p.values())} |")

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
    c = m["confusion"]
    lines += ["", "## 四格计数", "",
              f"命中 TP={c['tp']}，漏报 FN={c['fn']}，判正常 TN={c['tn']}，误报 FP={c['fp']}。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=None, help="预期轮数；默认取记录里的最大轮次")
    args = parser.parse_args()
    out = args.predictions.parent
    try:
        m = compute(read_manifest(args.manifest), read_predictions(args.predictions), args.round, args.rounds)
        (out / "score.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "score.md").write_text(markdown(m), encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({"complete": m["complete"], "missing": len(m["missing"]),
                      "duplicates": len(m["duplicates"]), "counts": m["sample_counts"],
                      "confusion": m["confusion"]}, ensure_ascii=False))
    return 0 if m["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
