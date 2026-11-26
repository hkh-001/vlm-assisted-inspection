"""Compare two Corridors prompt versions over the same manifest.

Reads two predictions.jsonl files (same sample set, same protocol), joins on
(sample_id, run), and reports per-label transitions: wrong->right,
right->wrong, false alarms, abstentions and format failures.  Expected
judgments come from a manifest column `expected` (anomaly/normal/unknown)
when present; otherwise they are derived from the label.

Usage:
    python3 scripts/compare_corridors_versions.py \
        --before runs/...v1/predictions.jsonl --after runs/...v2/predictions.jsonl \
        --manifest path/to/manifest.csv
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ANOMALY_LABELS = {"box", "cable", "door"}


def load_predictions(path):
    rows = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["sample_id"], row["run"])
            if key in rows:
                raise SystemExit(f"重复预测：{key}")
            rows[key] = row
    return rows


def expected_for(row):
    if (row.get("expected") or "").strip():
        return row["expected"].strip()
    return "anomaly" if row["label"] in ANOMALY_LABELS else "normal"


def is_right(row, expected):
    if expected == "anomaly_uncertain":
        # Acceptance: an anomaly is reported without claiming box/cable,
        # i.e. is_anomaly=true and (empty types or uncertain=true).
        parsed = row.get("parsed") or {}
        return (parsed.get("is_anomaly") is True
                and (not parsed.get("anomaly_types") or parsed.get("uncertain") is True))
    return row["judgment"] == expected


def classify(row):
    """Return one of right/wrong/abstain/format for a prediction row."""
    expected = expected_for(row)
    if row["judgment"] == "failed":
        return "format"
    if expected == "anomaly_uncertain":
        return "right" if is_right(row, expected) else "wrong"
    if row["judgment"] == "unknown":
        return "abstain"
    return "right" if is_right(row, expected) else "wrong"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        manifest = {row["sample_id"]: row for row in csv.DictReader(stream)}
    before = load_predictions(args.before)
    after = load_predictions(args.after)
    keys = set(before) & set(after)
    missing = (set(before) | set(after)) - keys
    if missing:
        raise SystemExit(f"两侧记录不一致，缺少 {sorted(missing)}")
    if not keys:
        raise SystemExit("没有可对比的记录")

    groups = defaultdict(lambda: Counter())
    transitions = []
    for sample_id, run in sorted(keys):
        first, second = classify(before[sample_id, run]), classify(after[sample_id, run])
        label = manifest[sample_id]["label"]
        groups[label][first, second] += 1
        transitions.append((sample_id, run, label, first, second,
                            before[sample_id, run]["judgment"], after[sample_id, run]["judgment"]))

    print("=== 按类别汇总（v1 -> v2 分类转移）===")
    print(f"{'label':12s} {'right':>6s} {'wrong':>6s} {'abstain':>8s} {'format':>6s} "
          f"{'wrong->right':>13s} {'right->wrong':>13s} {'样本x轮':>8s}")
    for label, counts in sorted(groups.items()):
        right = sum(counts[a, b] for a, b in counts if b == "right")
        wrong = sum(counts[a, b] for a, b in counts if b == "wrong")
        abstain = sum(counts[a, b] for a, b in counts if b == "abstain")
        fmt = sum(counts[a, b] for a, b in counts if b == "format")
        fixed = counts["wrong", "right"]
        broken = counts["right", "wrong"]
        total = sum(counts.values())
        print(f"{label:12s} {right:6d} {wrong:6d} {abstain:8d} {fmt:6d} "
              f"{fixed:13d} {broken:13d} {total:8d}")

    print()
    print("=== 转移明细（v1 -> v2）===")
    for sample_id, run, label, first, second, j1, j2 in transitions:
        if first != second:
            print(f"{sample_id:16s} run{run} {label:10s} {first:7s}->{second:7s} "
                  f"({j1} -> {j2})")
    changed = sum(1 for t in transitions if t[3] != t[4])
    print(f"共 {len(transitions)} 条记录，{changed} 条分类变化")


if __name__ == "__main__":
    sys.exit(main())
