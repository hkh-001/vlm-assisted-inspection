"""Run the frozen VisA PCB4 A/B evaluation from the project root."""
import argparse
import base64
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_probe.config import ConfigError, _load_image, api_base_public, build_config
from qwen_probe.parsing import parse_image_content
from qwen_probe.redaction import redact_value
from qwen_probe.runner import _backoff_delay
from qwen_probe.safety import assert_output_ignored
from qwen_probe.transport import OpenAITransport, TransportError

CONDITIONS = {
    "A": "图1＝待检件。只判断图1。",
    "B": "图1＝正常参考件，图2＝待检件。只判断图2；参考图仅提供正常外观的参照。",
}
COUNTS = {"development": 8, "evaluation": 30, "reference": 1}
FIELDS = (
    "sample_id", "role", "condition", "run", "status", "judgment",
    "anomaly_types", "error_kind", "retries", "model_seconds",
    "is_anomaly_raw", "uncertain_raw",
)


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {role: [] for role in COUNTS}
    ids, images = set(), set()
    for row in rows:
        role, sample_id, image = (row.get(key, "") for key in ("role", "sample_id", "image"))
        if (role not in groups or not re.fullmatch(r"[A-Za-z0-9_-]+", sample_id or "")
                or not image or sample_id in ids or image in images):
            raise ConfigError("清单包含无效角色、样本 ID、图片路径或重复记录")
        ids.add(sample_id)
        images.add(image)
        groups[role].append(row)
    if {role: len(group) for role, group in groups.items()} != COUNTS:
        raise ConfigError(f"冻结清单应包含 {COUNTS}")
    if groups["reference"][0].get("label") != "normal":
        raise ConfigError("参考件必须是正常样本")
    return groups


def image_path(root, row):
    root = root.resolve()
    path = (root / row["image"]).resolve()
    if not path.is_relative_to(root):
        raise ConfigError("图片路径越出数据目录")
    return path


def load_images(rows, root, limit):
    images = {}
    for row in rows:
        path = image_path(root, row)
        if any(row.get(f"sent_{axis}") != row.get(axis) for axis in ("width", "height")):
            raise ConfigError("清单要求缩放。本批次入口仅接受原尺寸已冻结样本")
        image = _load_image(str(path), limit, root)
        body = base64.b64encode(image.data).decode("ascii")
        images[row["sample_id"]] = (f"data:{image.mime};base64,{body}", image.sha256)
    if len({digest for _, digest in images.values()}) != len(images):
        raise ConfigError("本次运行的图片内容存在重复")
    return images


def call(transport, config, prompt, urls, sleep):
    attempts = []
    for index in range(config.max_attempts):
        start = time.monotonic()
        try:
            response = transport.create_image(
                config.model_id, prompt, urls, 0.0, config.max_tokens,
            )
        except TransportError as exc:
            attempts.append({"seconds": time.monotonic() - start, "kind": exc.kind,
                             "http_status": exc.status_code})
            if not exc.retryable or index + 1 == config.max_attempts:
                return None, attempts
            sleep(_backoff_delay(index + 1, exc.retry_after_s))
        else:
            attempts.append({"seconds": time.monotonic() - start, "kind": None})
            return response, attempts


def write_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()


def validate_prompt(prompt):
    if not prompt.strip() or "仅做接口测试" in prompt:
        raise ConfigError("批量评测需要正式巡检提示词，不能使用空提示词或接口测试提示词")


def run_batch(groups, images, config, role, transport, sleep=time.sleep, expect_meta=None):
    """Run one stage in a new output directory. Preserve terminal failures."""
    validate_prompt(config.prompt_text)
    out = config.out_dir
    for name in ("predictions.jsonl", "errors.jsonl", "predictions.csv", "timing.csv", "run_meta.json"):
        assert_output_ignored(out / name, Path.cwd())
    reference = groups["reference"][0]["sample_id"]
    prompts = {condition: f"{prefix}\n\n{config.prompt_text}"
               for condition, prefix in CONDITIONS.items()}
    metadata = {
        "role": role, "model_id": config.model_id, "temperature": 0,
        "api_base": api_base_public(config.api_base),
        "timeout_seconds": config.timeout_s, "max_attempts": config.max_attempts,
        "max_tokens": config.max_tokens, "reference_id": reference,
        "prompt_sha256": {key: hashlib.sha256(value.encode()).hexdigest()
                          for key, value in prompts.items()},
        "image_sha256": {key: item[1] for key, item in images.items()},
    }
    if expect_meta is not None:
        previous = json.loads(expect_meta.read_text(encoding="utf-8"))
        if not isinstance(previous, dict) or previous.get("role") != "development":
            raise ConfigError("冻结配置必须来自开发集 run_meta.json")
        fields = ("model_id", "temperature", "timeout_seconds", "max_attempts",
                  "max_tokens", "reference_id", "prompt_sha256", "api_base")
        differences = [key for key in fields if key not in previous or previous[key] != metadata[key]]
        hashes = previous.get("image_sha256")
        if not isinstance(hashes, dict) or hashes.get(reference) != images[reference][1]:
            differences.append("reference_sha256")
        if differences:
            raise ConfigError("评测配置与开发集不一致：" + ", ".join(differences))
    out.mkdir(parents=True, exist_ok=False)
    (out / "run_meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    totals = {key: {"requests": 0, "received": 0, "parsed": 0} for key in prompts}
    judgments = {}
    early_timeouts = 0
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as predictions, \
         (out / "errors.jsonl").open("w", encoding="utf-8") as errors, \
         (out / "predictions.csv").open("w", encoding="utf-8", newline="") as summary, \
         (out / "timing.csv").open("w", encoding="utf-8", newline="") as timings:
        slim = csv.DictWriter(summary, fieldnames=FIELDS)
        slim.writeheader()
        timing = csv.writer(timings)
        timing.writerow(("sample_id", "condition", "run", "model_seconds",
                         "manual_label_seconds", "manual_review_seconds"))
        for run in range(1, (2 if role == "evaluation" else 1) + 1):
            for row in groups[role]:
                target = row["sample_id"]
                for condition, prompt in prompts.items():
                    ids = [target] if condition == "A" else [reference, target]
                    urls = [images[key][0] for key in ids]
                    response, attempts = call(transport, config, prompt, urls, sleep)
                    parsed = parse_image_content(response.content) if response is not None else None
                    data = parsed.data if parsed and parsed.parse_ok else None
                    error = (attempts[-1]["kind"] if parsed is None else
                             None if data is not None else
                             "schema" if parsed.json_parse_ok else "json")
                    judgment = None
                    if data is not None:
                        value = data["is_anomaly"]
                        judgment = "unknown" if value is None or data["uncertain"] else (
                            "anomaly" if value else "normal"
                        )
                    record = {
                        "sample_id": target, "role": role, "condition": condition, "run": run,
                        "status": "failed" if error else "ok", "judgment": judgment,
                        "anomaly_types": data["anomaly_types"] if data is not None else [],
                        "is_anomaly_raw": data["is_anomaly"] if data is not None else None,
                        "uncertain_raw": data["uncertain"] if data is not None else None,
                        "error_kind": error, "retries": len(attempts) - 1,
                        "model_seconds": round(sum(a["seconds"] for a in attempts), 6),
                    }
                    details = {"parse_errors": parsed.errors if parsed else [],
                               "anomaly_types": record["anomaly_types"],
                               "parsed": data, "raw": response.raw if response else None}
                    payloads = urls + [url.split(",", 1)[1] for url in urls]
                    clean = {key: redact_value(value, [config.api_key], payloads)[0]
                             for key, value in details.items()}
                    clean = {**record, **clean, "input_ids": ids, "attempts": attempts}
                    write_line(predictions, clean)

                    if error or len(attempts) > 1:
                        write_line(errors, {k: clean[k] for k in (
                            "sample_id", "condition", "run", "error_kind", "attempts", "parse_errors"
                        )})
                    slim.writerow({**{k: clean[k] for k in FIELDS},
                                   "anomaly_types": json.dumps(clean["anomaly_types"], ensure_ascii=False),
                                   **{key: json.dumps(clean[key]) if data is not None else ""
                                      for key in ("is_anomaly_raw", "uncertain_raw")}})
                    timing.writerow((target, condition, run, record["model_seconds"], "", ""))
                    summary.flush()
                    timings.flush()
                    judgments[target, condition, run] = judgment
                    totals[condition]["requests"] += 1
                    totals[condition]["received"] += response is not None
                    totals[condition]["parsed"] += data is not None
                    if role == "evaluation" and len(judgments) <= 20:
                        early_timeouts += sum(attempt["kind"] == "timeout" for attempt in attempts)
                        if len(judgments) == 20 and early_timeouts >= 3:
                            raise ConfigError(
                                f"前 20 条记录出现 {early_timeouts} 次请求超时，批次已暂停；"
                                "保留现有结果，排查后重新验证开发集配置"
                            )
    if role == "evaluation":
        for condition, counts in totals.items():
            pairs = [(judgments[row["sample_id"], condition, 1],
                      judgments[row["sample_id"], condition, 2]) for row in groups[role]]
            paired = [(first, second) for first, second in pairs
                      if first is not None and second is not None]
            counts["both_parsed"] = len(paired)
            counts["same_judgment"] = sum(first == second for first, second in paired)
    return totals


def run_order_check(reference, target, images, config, transport):
    """Check the second-image judgment under the exact production B prompt."""
    prompt = f"{CONDITIONS['B']}\n\n{config.prompt_text}"
    out = config.out_dir
    evidence = out / "order_check.json"
    assert_output_ignored(evidence, Path.cwd())
    out.mkdir(parents=True, exist_ok=False)
    checks = []
    for ids, expected in (([reference, target], True), ([target, reference], False)):
        urls = [images[key][0] for key in ids]
        response, attempts = call(transport, config, prompt, urls, time.sleep)
        parsed = parse_image_content(response.content or "") if response is not None else None
        error = attempts[-1]["kind"] if parsed is None else (
            None if parsed.parse_ok else "schema"
        )
        observed = None
        if parsed is not None and parsed.parse_ok and not parsed.data["uncertain"]:
            observed = parsed.data["is_anomaly"]
        checks.append({
            "input_ids": ids, "expected": expected, "observed": observed,
            "error_kind": error, "attempts": attempts,
            "passed": error is None and observed is expected,
        })
    report = {"passed": all(check["passed"] for check in checks),
              "model_id": config.model_id, "api_base": api_base_public(config.api_base),
              "timeout_seconds": config.timeout_s, "max_attempts": config.max_attempts,
              "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
              "checks": checks}
    evidence.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--role", choices=("development", "evaluation", "preflight"), required=True)
    parser.add_argument("--prompt", required=True, help="两组共用的巡检规则及 JSON 输出提示词")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--expect-meta", type=Path, help="已验证开发批次的 run_meta.json")
    args = parser.parse_args()
    if args.expect_meta and args.role != "evaluation":
        parser.error("--expect-meta 仅用于 evaluation")
    try:
        groups = read_manifest(args.manifest)
        args.image = str(image_path(args.data_root, groups["reference"][0]))
        args.text = False
        args.temperature = 0
        config = build_config(args, os.environ)
        validate_prompt(config.prompt_text)
        if args.role == "preflight":
            targets = [row for row in groups["development"] if row["label"] == "anomaly"]
            if not targets:
                raise ConfigError("换序预检需要一张开发集异常图")
            selected = [max(targets, key=lambda row: float(row["mask_fraction"]))]
        else:
            selected = groups[args.role]
        images = load_images(groups["reference"] + selected, args.data_root,
                             config.max_image_mb)
        transport = OpenAITransport(config.api_base, config.api_key, config.timeout_s)
        if args.role == "preflight":
            report = run_order_check(groups["reference"][0]["sample_id"], selected[0]["sample_id"],
                                     images, config, transport)
            print(json.dumps(report, ensure_ascii=False))
            return int(not report["passed"])
        totals = run_batch(groups, images, config, args.role, transport, expect_meta=args.expect_meta)
    except (ConfigError, OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(totals))
    return int(any(counts[metric] * 10 < counts["requests"] * 9
                   for counts in totals.values() for metric in ("received", "parsed")))


if __name__ == "__main__":
    sys.exit(main())
