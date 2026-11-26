import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from qwen_probe.transport import TransportResponse
from scripts.run_corridors import EXPECTED, evaluate


class CorridorsTests(unittest.TestCase):
    def test_schedule_prompt_routing_and_metrics(self):
        rows = [
            {"sample_id": f"{role}-{label}-{i}", "role": role, "label": label}
            for role, labels in EXPECTED.items()
            for label, count in labels.items()
            for i in range(count)
        ]
        image_ids = {f"data:image/jpeg;base64,{i:04d}": row for i, row in enumerate(rows)}
        images = {row["sample_id"]: (url, str(i))
                  for i, (url, row) in enumerate(image_ids.items())}
        calls = []

        def create_image(model, prompt, urls, temperature, max_tokens):
            self.assertEqual(len(urls), 1)
            row = image_ids[urls[0]]
            calls.append((row["sample_id"], prompt))
            label = row["label"]
            if row["sample_id"] == "evaluation-cable-0":
                label = "trolley"
            elif row["sample_id"] == "evaluation-cable-1":
                label = "box"
            content = json.dumps({
                "is_anomaly": label != "normal",
                "uncertain": False,
                "anomaly_types": [] if label == "normal" else [label],
                "description": "example-secret" if label == "trolley" else "visible evidence",
            })
            return TransportResponse({}, content, None, None, None)

        transport = SimpleNamespace(create_image=create_image)
        with tempfile.TemporaryDirectory() as tmp:
            results = {}
            for mode in ("development", "evaluation"):
                out = Path(tmp) / f"corridors_{mode}"
                config = SimpleNamespace(
                    out_dir=out, model_id="fake", api_base="https://example.invalid/v1",
                    temperature=0, timeout_s=120, max_attempts=2, max_tokens=None,
                    prompt_text="corridor rules", api_key="example-secret",
                )
                begin = len(calls)
                results[mode] = evaluate(rows, images, config, "door rules", mode, transport, "frozen-hash")
                expected = [
                    (row["sample_id"], "door rules" if row["role"] == "case" else "corridor rules")
                    for row in rows
                    if (row["role"] == "development") == (mode == "development")
                    for _ in range(2 if row["role"] == "evaluation" else 1)
                ]
                self.assertEqual(calls[begin:], expected)

            self.assertEqual(len(calls), 65)
            self.assertEqual(results["development"]["failed_requests"], 0)
            metrics = results["evaluation"]
            self.assertEqual({key: value["sample_count"] for key, value in metrics["main"].items()},
                             {"normal": 10, "box": 10, "cable": 10})
            self.assertEqual(len(metrics["door_cases"]), 2)
            self.assertEqual(metrics["failed_requests"], 2)
            self.assertEqual(metrics["provenance"]["manifest_sha256"], "frozen-hash")
            self.assertEqual(metrics["main"]["cable"]["detection"], {"hits": 9, "denominator": 10})
            self.assertEqual(metrics["main"]["cable"]["type_hit"], {"hits": 8, "denominator": 9})

            records = (Path(tmp) / "corridors_evaluation" / "predictions.jsonl").read_text()
            self.assertNotIn("example-secret", records)
            failures = [row for row in map(json.loads, records.splitlines())
                        if row["judgment"] == "failed"]
            self.assertEqual(len(failures), 2)
            for row in failures:
                self.assertEqual(row["error_kind"], "schema")
                self.assertIsNone(row["parsed"])
                self.assertEqual(json.loads(row["violation"])["anomaly_types"], ["trolley"])

    def test_custom_protocol_hard_negative_and_rounds(self):
        from scripts.run_corridors import load_protocol
        protocol = {
            "roles": {"development": {"normal": 1, "cable": 1, "debris": 1},
                      "evaluation": {"normal": 1, "box": 1}},
            "rounds": {"development": 2, "evaluation": 2, "case": 1},
        }
        rows = [
            {"sample_id": "dev-normal", "role": "development", "label": "normal"},
            {"sample_id": "dev-cable", "role": "development", "label": "cable"},
            {"sample_id": "dev-debris", "role": "development", "label": "debris"},
            {"sample_id": "eval-normal", "role": "evaluation", "label": "normal"},
            {"sample_id": "eval-box", "role": "evaluation", "label": "box"},
        ]
        image_ids = {f"data:image/jpeg;base64,{i:04d}": row for i, row in enumerate(rows)}
        images = {row["sample_id"]: (url, str(i))
                  for i, (url, row) in enumerate(image_ids.items())}
        calls = []

        def create_image(model, prompt, urls, temperature, max_tokens):
            row = image_ids[urls[0]]
            calls.append((row["sample_id"], prompt))
            if row["label"] == "debris":
                content = json.dumps({"is_anomaly": True, "uncertain": False,
                                      "anomaly_types": ["cable"], "description": "x"})
            else:
                content = json.dumps({"is_anomaly": row["label"] != "normal",
                                      "uncertain": False,
                                      "anomaly_types": [] if row["label"] == "normal"
                                      else [row["label"]], "description": "x"})
            return TransportResponse({}, content, None, None, None)

        transport = SimpleNamespace(create_image=create_image)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "corridors_development"
            config = SimpleNamespace(
                out_dir=out, model_id="fake", api_base="https://example.invalid/v1",
                temperature=0, timeout_s=120, max_attempts=2, max_tokens=None,
                prompt_text="corridor rules", api_key="example-secret",
            )
            metrics = evaluate(rows, images, config, "door rules", "development",
                               transport, "custom-hash", protocol)
            expected_calls = [(row["sample_id"], "corridor rules") for row in rows
                              if row["role"] == "development" for _ in range(2)]
            self.assertEqual(calls, expected_calls)
            debris = metrics["main"]["debris"]
            self.assertEqual(debris["false_alarm"], {"hits": 1, "denominator": 1})
            self.assertEqual(debris["sample_count"], 1)
            self.assertEqual(metrics["failed_requests"], 0)
            self.assertNotIn("type_hit", debris)
            self.assertEqual(metrics["provenance"]["rounds"]["development"], 2)
