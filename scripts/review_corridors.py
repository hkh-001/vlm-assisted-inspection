"""Create a review template or score decisions for Corridors first-round predictions."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


DECISIONS = ("accept", "modify", "reject")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--template", type=Path)
    action.add_argument("--review", type=Path)
    args = parser.parse_args()
    predictions = {}
    with args.predictions.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["role"] != "evaluation" or row["run"] != 1:
                continue
            key = (row["sample_id"], row["condition"])
            if key in predictions:
                parser.error(f"重复预测：{key}")
            predictions[key] = row
    if len(predictions) != 30 or {key[1] for key in predictions} != {"A"}:
        parser.error("需要完整的 Corridors 单图主评测首轮 30 条记录")
    if args.template:
        with args.template.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sample_id", "condition", "decision"))
            writer.writerows((*key, "") for key in predictions)
        return

    candidates = {key for key, row in predictions.items()
                  if row["judgment"] in ("normal", "anomaly") and not row["error_kind"]}
    seen, counts = set(), Counter()
    with args.review.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["sample_id"], row["condition"])
            decision = row["decision"].strip()
            if key not in predictions or key in seen or (decision and decision not in DECISIONS):
                parser.error(f"复核行无效：{key}")
            seen.add(key)
            if decision:
                if key not in candidates:
                    parser.error(f"没有明确候选可供复核：{key}")
                counts[decision] += 1
    reviewed = sum(counts.values())
    output = {
        "candidate_coverage": {"count": len(candidates), "denominator": len(predictions)},
        "review_coverage": {"count": reviewed, "denominator": len(candidates)},
        "pending": len(candidates) - reviewed,
        "decisions": {key: {"count": counts[key], "denominator": reviewed} for key in DECISIONS},
        "accepted_over_all": {"count": counts["accept"], "denominator": len(predictions)},
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
