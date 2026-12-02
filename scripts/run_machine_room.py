"""机房巡检 v1：图像级异常识别的批量入口。

与 run_corridors 的差别：
- 不做类别白名单校验（类别开放，允许任意字符串数组）
- 不做类别命中统计（本轮只按图像级三态计分）
- 清单需要 width/height 与 sent_width/sent_height 成对出现（复用 load_images 的前置要求）
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_probe.config import ConfigError, api_base_public, build_config
from qwen_probe.parsing import parse_image_content
from qwen_probe.redaction import redact_value
from qwen_probe.safety import assert_output_ignored
from qwen_probe.transport import OpenAITransport
from scripts.run_eval import call, image_path, load_images, write_line

TRUTHS = {"abnormal", "normal", "pending"}
FIELDS = ("sample_id", "truth", "run", "verdict", "is_anomaly", "uncertain",
          "anomaly_types", "error_kind", "retries", "model_seconds")


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ConfigError("清单为空")
    ids = set()
    for row in rows:
        sid = (row.get("sample_id") or "").strip()
        if not sid or sid in ids:
            raise ConfigError("sample_id 缺失或重复")
        ids.add(sid)
        if (row.get("truth") or "").strip() not in TRUTHS:
            raise ConfigError(f"{sid}: truth 必须是 abnormal、normal 或 pending")
        if not (row.get("image") or "").strip():
            raise ConfigError(f"{sid}: image 为空")
    return rows


def evaluate(rows, images, config, transport, rounds, manifest_bytes):
    out = config.out_dir
    # 与 run_corridors / run_eval 一致：只对含原始响应的文件设防；
    # metrics.json 属于 .gitignore 白名单（设计上允许入库），不在此列。
    for name in ("predictions.jsonl", "run_meta.json"):
        assert_output_ignored(out / name, Path.cwd())

    meta = {
        "dataset": "machine_room_v1",
        "model_id": config.model_id,
        "api_base": api_base_public(config.api_base),
        "temperature": 0,
        "timeout_seconds": config.timeout_s,
        "max_attempts": config.max_attempts,
        "rounds": rounds,
        "prompt_sha256": hashlib.sha256(config.prompt_text.encode()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "sample_count": len(rows),
        "truth_counts": {t: sum(r["truth"].strip() == t for r in rows)
                         for t in ("abnormal", "normal", "pending")},
        "image_sha256": {r["sample_id"]: images[r["sample_id"]][1] for r in rows},
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    counts = {"requests": 0, "received": 0, "parsed": 0, "failed": 0}
    zero = {"abnormal": 0, "normal": 0, "null": 0, "failed": 0}
    by_truth = {"abnormal": dict(zero), "normal": dict(zero), "pending": dict(zero)}

    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for run in range(1, rounds + 1):
            for row in rows:
                sid, truth = row["sample_id"], row["truth"].strip()
                url, _ = images[sid]
                counts["requests"] += 1
                response, attempts = call(transport, config, config.prompt_text, [url], time.sleep)
                parsed = parse_image_content(response.content or "") if response is not None else None
                data = parsed.data if parsed is not None and parsed.parse_ok else None

                error = None
                if response is None:
                    error = attempts[-1]["kind"]
                elif data is None:
                    error = "schema"
                counts["received"] += response is not None
                counts["parsed"] += data is not None
                counts["failed"] += error is not None

                if data is None:
                    verdict = "failed"
                elif data["is_anomaly"] is True:
                    verdict = "abnormal"
                elif data["is_anomaly"] is False:
                    verdict = "normal"
                else:
                    verdict = "null"

                by_truth[truth][verdict] += 1

                evidence = {"parsed": data,
                            "violation": response.content if error == "schema" else None}
                payloads = [url.split(",", 1)[1]]
                clean, _ = redact_value(evidence, [config.api_key], payloads)
                record = {
                    "sample_id": sid, "truth": truth, "run": run, "verdict": verdict,
                    "is_anomaly": data["is_anomaly"] if data else None,
                    "uncertain": data["uncertain"] if data else None,
                    "anomaly_types": data["anomaly_types"] if data else [],
                    "error_kind": error, "retries": len(attempts) - 1,
                    "model_seconds": round(sum(a["seconds"] for a in attempts), 6),
                    **clean,
                }
                write_line(stream, record)

    # 两轮一致性与有效分母（只统计两轮都有效的样本）
    both_ok = 0
    same = 0
    per_sample = {}
    with (out / "predictions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            per_sample.setdefault(r["sample_id"], []).append(r["verdict"])
    for sid, verdicts in per_sample.items():
        if len(verdicts) >= 2 and "failed" not in verdicts[:2]:
            both_ok += 1
            same += verdicts[0] == verdicts[1]

    metrics = {"provenance": meta, "counts": counts, "by_truth": by_truth,
               "rounds": rounds, "both_valid": both_ok, "same_verdict": same}
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 张（冒烟用），0 表示全部")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-attempts", type=int, default=2)
    args = parser.parse_args()
    try:
        rows = read_manifest(args.manifest)
        if args.limit:
            rows = rows[: args.limit]
        args.image = str(image_path(args.data_root, rows[0]))
        config = build_config(args, os.environ)
        if not config.out_dir.name.startswith("machine_room_"):
            raise ConfigError("输出目录必须以 machine_room_ 开头")
        images = load_images(rows, args.data_root, config.max_image_mb)
        transport = OpenAITransport(config.api_base, config.api_key, config.timeout_s)
        metrics = evaluate(rows, images, config, transport, args.rounds, args.manifest.read_bytes())
    except (ConfigError, OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({"counts": metrics["counts"], "by_truth": metrics["by_truth"],
                      "same_verdict": metrics["same_verdict"],
                      "both_valid": metrics["both_valid"]}, ensure_ascii=False))
    return 1 if metrics["counts"]["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
