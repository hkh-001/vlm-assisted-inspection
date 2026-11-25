"""Compute frozen evaluation metrics offline from predictions.csv."""
import argparse
import csv
import json
import hashlib
from collections import Counter
from pathlib import Path

STATES = ("normal", "anomaly", "unknown", "failed")


def read_csv(data):
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines(keepends=True)))


CATEGORIES = {"burnt", "scratch", "damage", "dirt", "missing", "extra", "wrong place"}
REVIEW_DECISIONS = ("adopt", "modify", "reject")


def predicted_categories(row):
    items = json.loads(row.get("anomaly_types") or "[]")
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        raise ValueError("anomaly_types 必须是 JSON 字符串数组")
    return {item.strip().casefold() for item in items if item.strip()}


def review_metrics(reviews, predictions):
    candidates = {(r["sample_id"], r["condition"]) for r in predictions
                  if r["run"] == "1" and r["status"] == "ok"
                  and r["judgment"] in ("normal", "anomaly")}
    first = {(r["sample_id"], r["condition"]) for r in predictions if r["run"] == "1"}
    seen = set()
    noncandidate = {"A": 0, "B": 0}
    counts = {"A": Counter(), "B": Counter()}
    labels = {"直接采用": "adopt", "修改": "modify", "拒绝": "reject"}
    for row in reviews:
        key = row["sample_id"], row["condition"]
        decision = row["decision"].strip()
        if key not in first or key in seen:
            raise ValueError(f"复核记录重复或不对应首轮样本：{key}")
        seen.add(key)
        if not decision:  # A blank decision is a pending review.
            continue
        decision = labels.get(decision, decision)
        if decision not in REVIEW_DECISIONS:
            raise ValueError(f"无效复核决定：{decision}")
        if key in candidates:
            counts[key[1]][decision] += 1
        else:
            noncandidate[key[1]] += 1
    counts["overall"] = counts["A"] + counts["B"]
    noncandidate["overall"] = sum(noncandidate.values())
    result = {}
    for condition, counter in counts.items():
        completed = sum(counter.values())
        total = sum(condition in (key[1], "overall") for key in candidates)
        result[condition] = {
            **{decision: rate(counter[decision], completed) for decision in REVIEW_DECISIONS},
            "coverage": rate(completed, total),
            "pending": total - completed,
            "noncandidate_reviewed": noncandidate[condition],
        }
    return result


def rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def compute(manifest, predictions):
    truth = {}
    for row in manifest:
        if row["role"] != "evaluation":
            continue
        key = row["sample_id"]
        if not key or key in truth or row["label"] not in ("normal", "anomaly") or not row["group"]:
            raise ValueError("评测清单含重复或无效样本")
        truth[key] = row
    if not truth:
        raise ValueError("清单没有评测样本")
    expected = {(key, condition, run) for key in truth
                for condition in ("A", "B") for run in ("1", "2")}
    states = {}
    categories = {}
    for row in predictions:
        key = (row["sample_id"], row["condition"], row["run"])
        if row["role"] != "evaluation" or key not in expected or key in states:
            raise ValueError(f"多余或重复的评测记录：{key}")
        if row["status"] == "failed" and not row["judgment"]:
            states[key] = "failed"
        elif row["status"] == "ok" and row["judgment"] in STATES[:3]:
            states[key] = row["judgment"]
        else:
            raise ValueError(f"无效的预测终态：{key}")
        if key[2] == "1" and states[key] == "anomaly":
            categories[key] = predicted_categories(row)
    if expected - states.keys():
        raise ValueError(f"缺少 {len(expected - states.keys())} 条预测终态，不能计算完整评测")

    buckets = {group: [key for key, row in truth.items() if row["group"] == group]
               for group in sorted({row["group"] for row in truth.values()})}
    result = {}
    for condition in ("A", "B"):
        result[condition] = {}
        for group, keys in [("overall", list(truth)), *buckets.items()]:
            first = {key: states[key, condition, "1"] for key in keys}
            counts = Counter(first.values())
            positives = [key for key in keys if truth[key]["label"] == "anomaly"]
            negatives = [key for key in keys if truth[key]["label"] == "normal"]
            tp = sum(first[key] == "anomaly" for key in positives)
            fp = sum(first[key] == "anomaly" for key in negatives)
            paired = [key for key in keys if first[key] != "failed"
                      and states[key, condition, "2"] != "failed"]
            typed = [key for key in positives if categories.get((key, condition, "1"))]
            hits = 0
            for key in typed:
                expected_types = {item.strip().casefold()
                                  for item in truth[key].get("category", "").split(",")}
                if not expected_types or not expected_types <= CATEGORIES:
                    raise ValueError(f"异常样本缺少有效的真值类别：{key}")
                hits += bool(expected_types & categories[key, condition, "1"])
            result[condition][group] = {
                "category_hit_rate": rate(hits, len(typed)),
                "first_run_counts": {state: counts[state] for state in STATES},
                "recall": rate(tp, len(positives)),
                "precision": rate(tp, counts["anomaly"]),
                "false_positive_rate": rate(fp, len(negatives)),
                "coverage": rate(counts["normal"] + counts["anomaly"], len(keys)),
                "both_parsed": rate(len(paired), len(keys)),
                "agreement": rate(sum(first[key] == states[key, condition, "2"]
                                      for key in paired), len(paired)),
            }
    return result


def markdown(metrics):
    lines = [
        "# PCB4 评测结果", "",
        "识别指标使用首轮。uncertain=true 或 is_anomaly=null 归为未知。"
        "未知和失败计入全部异常图的召回分母；覆盖率只计明确正常或异常。"
        "一致率只比较两轮均解析成功的三态（含未知）。"
        "类别命中分母为首轮明确判为异常且报出类别的真值异常图，至少命中一个真值类别计命中。", "",
        "| 条件 | 分桶 | 正常 | 异常 | 未知 | 失败 | 召回 | 精确率 | 正常图误报 | 覆盖 | 双轮可解析 | 一致 | 类别命中 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, groups in metrics.items():
        for group, row in groups.items():
            cells = [condition, group, *(str(row["first_run_counts"][state]) for state in STATES)]
            for key in ("recall", "precision", "false_positive_rate", "coverage",
                        "both_parsed", "agreement", "category_hit_rate"):
                item = row[key]
                value = "不可计算" if item["value"] is None else f'{item["value"]:.1%}'
                cells.append(f'{item["numerator"]}/{item["denominator"]} ({value})')
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--review", type=Path, help="可选复核表，列为 sample_id,condition,decision")
    args = parser.parse_args()
    out = args.predictions.parent
    try:
        manifest = args.manifest.read_bytes()
        predictions = args.predictions.read_bytes()
        rows = read_csv(predictions)
        result = compute(read_csv(manifest), rows)
        meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
        if meta.get("role") != "evaluation" or not meta.get("model_id") or not meta.get("prompt_sha256"):
            raise ValueError("缺少有效的评测 run_meta.json")
        provenance = {
            "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            "predictions_sha256": hashlib.sha256(predictions).hexdigest(),
            "model_id": meta["model_id"], "prompt_sha256": meta["prompt_sha256"],
            "source_run_dir": out.resolve().name,
        }
        report = {"provenance": provenance, **result}
        table = markdown(result)
        review_path = args.review or out / "review.csv"
        reviews = []
        if args.review or review_path.exists():
            review = review_path.read_bytes()
            reviews = read_csv(review)
            provenance["review_sha256"] = hashlib.sha256(review).hexdigest()
        else:
            table += "\n人工复核数据尚未提供。\n"
        report["review"] = review_metrics(reviews, rows)
        table += "\n## 首轮候选人工复核\n\n"
        table += ("采用、修改与拒绝的分母为已完成复核的明确候选数。"
                  "待复核包含缺行和空白决定。未知或失败的已登记样例另计。\n\n")
        table += "| 条件 | 直接采用 | 修改 | 拒绝 | 复核覆盖 | 待复核 | 未产出候选的已复核样例 |\n"
        table += "|---|---:|---:|---:|---:|---:|---:|\n"
        for condition, metrics in report["review"].items():
            cells = [condition]
            for key in (*REVIEW_DECISIONS, "coverage"):
                item = metrics[key]
                value = "不可计算" if item["value"] is None else f'{item["value"]:.1%}'
                cells.append(f'{item["numerator"]}/{item["denominator"]} ({value})')
            cells.extend(str(metrics[key]) for key in ("pending", "noncandidate_reviewed"))
            table += "| " + " | ".join(cells) + " |\n"
        (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
        (out / "metrics.md").write_text(table, encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
