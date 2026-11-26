"""Run the independent Corridors single-image experiment."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_probe.config import ConfigError, api_base_public, build_config
from qwen_probe.parsing import parse_image_content
from qwen_probe.redaction import redact_value
from qwen_probe.safety import assert_output_ignored
from qwen_probe.transport import OpenAITransport
from scripts.run_eval import call, image_path, load_images, write_line


DEFAULT_PROTOCOL = {
    "roles": {
        "development": {"normal": 1, "box": 1, "cable": 1},
        "evaluation": {"normal": 10, "box": 10, "cable": 10},
        "case": {"door": 2},
    },
    "rounds": {"development": 1, "evaluation": 2, "case": 1},
}

# Legacy alias: the frozen v1 schedules are the default protocol.
EXPECTED = DEFAULT_PROTOCOL["roles"]


def load_protocol(path):
    if path is None:
        return DEFAULT_PROTOCOL
    raw = path if isinstance(path, dict) else json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("roles"), dict):
        raise ConfigError("协议必须是包含 roles 的 JSON 对象")
    roles = raw["roles"]
    rounds = raw.get("rounds", DEFAULT_PROTOCOL["rounds"])
    for role, labels in roles.items():
        if role not in DEFAULT_PROTOCOL["roles"]:
            raise ConfigError(f"未知角色：{role}")
        if not isinstance(labels, dict) or any(not str(label).strip() or count < 0
                                              for label, count in labels.items()):
            raise ConfigError(f"角色 {role} 的类别或数量无效")
        if not isinstance(rounds.get(role), int) or rounds[role] < 1:
            raise ConfigError(f"角色 {role} 的轮数无效")
    return {"roles": roles, "rounds": rounds}


def read_manifest(path, protocol=None):
    protocol = load_protocol(protocol)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for name in ("sample_id", "image", "frame_id"):
        values = [row.get(name) for row in rows]
        if not all(values) or len(set(values)) != len(rows):
            raise ConfigError(f"清单中 {name} 缺失或重复")
    if not all(row.get("segment_id") for row in rows):
        raise ConfigError("清单中 segment_id 缺失")
    expected = {(role, label): count
                for role, labels in protocol["roles"].items()
                for label, count in labels.items()}
    if Counter((row.get("role"), row.get("label")) for row in rows) != expected:
        raise ConfigError(f"清单的角色或类别数量不符合约定：{expected}")
    return rows, protocol


def evaluate(rows, images, config, door_prompt, mode, transport, manifest_sha256, protocol=None):
    protocol = load_protocol(protocol)
    out = config.out_dir
    assert_output_ignored(out / "predictions.jsonl", Path.cwd())
    out.mkdir(parents=True, exist_ok=False)
    selected = [row for row in rows if (row["role"] == "development") == (mode == "development")]
    labels = protocol["roles"].get(mode, {})
    provenance = {
        "dataset": "Hazards&Robots Corridors", "mode": mode, "condition": "A",
        "model_id": config.model_id, "api_base": api_base_public(config.api_base),
        "manifest_sha256": manifest_sha256,
        "temperature": 0, "timeout_seconds": config.timeout_s, "max_attempts": config.max_attempts,
        "protocol_roles": protocol["roles"], "rounds": protocol["rounds"],
        "prompt_sha256": {
            key: hashlib.sha256(prompt.encode()).hexdigest()
            for key, prompt in (("corridor", config.prompt_text), ("door_case", door_prompt))
        },
        "image_sha256": {row["sample_id"]: images[row["sample_id"]][1] for row in selected},
    }
    (out / "run_meta.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    outcomes = {}
    predicted_types = {}
    flags = {}
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in selected:
            sample_id, role = row["sample_id"], row["role"]
            url, _ = images[sample_id]
            is_door = role == "case" or row["label"] == "door"
            prompt = door_prompt if is_door else config.prompt_text
            allowed = {"door"} if is_door else {"box", "cable"}
            for repeat in range(1, protocol["rounds"][role] + 1):
                response, attempts = call(transport, config, prompt, [url], time.sleep)
                parsed = parse_image_content(response.content or "") if response is not None else None
                data = parsed.data if parsed is not None and parsed.parse_ok else None
                error = None
                if response is None:
                    error = attempts[-1]["kind"]
                elif data is None or not set(data["anomaly_types"]) <= allowed:
                    error = "schema"
                    data = None
                result = "failed"
                if data is not None:
                    result = "unknown"
                    if not data["uncertain"] and data["is_anomaly"] is not None:
                        result = "anomaly" if data["is_anomaly"] else "normal"
                payloads = [url, url.split(",", 1)[1]]
                evidence = {
                    "parsed": data,
                    "violation": response.content if error == "schema" else None,
                }
                clean, _ = redact_value(evidence, [config.api_key], payloads)
                predicted_types[sample_id, repeat] = set(data["anomaly_types"]) if data else set()
                outcomes[sample_id, repeat] = result
                flags[sample_id, repeat] = ((data["is_anomaly"], data["uncertain"])
                                            if data is not None else (None, None))
                write_line(stream, {"sample_id": sample_id, "role": role, "label": row["label"],
                                    "condition": "A", "run": repeat, "judgment": result,
                                    "error_kind": error, "attempts": attempts, **clean})
    metrics = {
        "provenance": provenance, "main": {}, "door_cases": {},
        "failed_requests": sum(result == "failed" for result in outcomes.values()),
    }
    anomaly_labels = {"box", "cable"}
    for label in labels:
        ids = [row["sample_id"] for row in selected if row["label"] == label]
        pairs = [(outcomes[key, 1], outcomes[key, 2]) for key in ids if (key, 2) in outcomes]
        paired = [(a, b) for a, b in pairs if "failed" not in (a, b)]
        anomaly_ids = [key for key in ids if outcomes[key, 1] == "anomaly"]
        first_round = Counter(outcomes[key, 1] for key in ids)
        if label == "ambiguous_object":
            accepted = [key for key in ids if flags[key, 1][0] is True
                        and (not predicted_types[key, 1] or flags[key, 1][1] is True)]
            metrics["main"][label] = {
                "sample_count": len(ids),
                "first_round": dict(first_round),
                "accepted": {"hits": len(accepted), "denominator": len(ids)},
                "uncertain_true": {"hits": sum(flags[key, 1][1] is True for key in ids),
                                   "denominator": len(ids)},
                "both_parsed": len(paired),
                "same_judgment": sum(a == b for a, b in paired),
            }
            continue
        metric_name = "detection" if label in anomaly_labels else "false_alarm"
        metrics["main"][label] = {
            "sample_count": len(ids),
            "first_round": dict(first_round),
            metric_name: {"hits": first_round["anomaly"], "denominator": len(ids)},
            "both_parsed": len(paired),
            "same_judgment": sum(a == b for a, b in paired),
        }
        if label in anomaly_labels:
            metrics["main"][label]["type_hit"] = {
                "hits": sum(label in predicted_types[key, 1] for key in anomaly_ids),
                "denominator": len(anomaly_ids),
            }
    metrics["door_cases"] = {row["sample_id"]: outcomes[row["sample_id"], 1]
                             for row in selected if row["role"] == "case"}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=("development", "evaluation"), required=True)
    parser.add_argument("--prompt", default="prompts/corridors_inspection_v1.txt")
    parser.add_argument("--door-prompt", type=Path, default=Path("prompts/corridors_door_v1.txt"))
    parser.add_argument("--protocol", type=Path,
                        help="JSON 协议覆盖默认角色/类别数量与轮数")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-attempts", type=int, default=2)
    args = parser.parse_args()
    try:
        manifest_sha256 = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        rows, protocol = read_manifest(args.manifest, args.protocol)
        args.image = str(image_path(args.data_root, rows[0]))
        config = build_config(args, os.environ)
        if not config.out_dir.name.startswith("corridors_"):
            raise ConfigError("走廊实验输出目录名必须以 corridors_ 开头")
        images = load_images(rows, args.data_root, config.max_image_mb)
        door_prompt = args.door_prompt.read_text(encoding="utf-8")
        transport = OpenAITransport(config.api_base, config.api_key, config.timeout_s)
        metrics = evaluate(rows, images, config, door_prompt, args.mode, transport,
                           manifest_sha256, protocol)
        print(json.dumps({key: metrics[key] for key in ("main", "door_cases", "failed_requests")}))
        return int(metrics["failed_requests"] > 0)
    except (ConfigError, OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
