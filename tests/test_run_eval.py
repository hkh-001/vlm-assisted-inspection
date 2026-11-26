"""Exercise all 136 scheduled requests using an injected offline transport."""
import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from qwen_probe.config import ConfigError
from qwen_probe.transport import TransportError, TransportResponse
from scripts.run_eval import read_manifest, run_batch

ROOT = Path(__file__).resolve().parents[1]


class BatchEvaluationTests(unittest.TestCase):
    def test_frozen_schedule_and_terminal_records(self):
        groups = read_manifest(ROOT / "runs/20261124_visa_pcb4/manifest.csv")
        reference = groups["reference"][0]["sample_id"]
        images = {
            row["sample_id"]: ("data:image/png;base64," + row["sample_id"], row["sample_id"])
            for rows in groups.values() for row in rows
        }
        calls = []

        def create_image(model, prompt, urls, temperature, max_tokens):
            calls.append((prompt, urls, temperature))
            if len(calls) == 1:
                raise TransportError("timeout")
            content = json.dumps(dict(is_anomaly=False, uncertain=False,
                                      anomaly_types=[], description="test"))
            if len(calls) == 3:
                content = "invalid JSON"
            return TransportResponse({"image": urls[0], "echo": "fake-secret"},
                                     content, None, None, None)

        transport = SimpleNamespace(create_image=create_image)
        with tempfile.TemporaryDirectory() as directory:
            records = []
            for role, count in (("development", 16), ("evaluation", 120)):
                out = Path(directory) / role
                config = SimpleNamespace(
                    out_dir=out, prompt_text="shared schema", api_key="fake-secret",
                    model_id="fake-model", api_base="https://example.invalid/v1", max_attempts=2, timeout_s=10, max_tokens=None,
                )
                if role == "development":
                    interface = (ROOT / "prompts/interface_v0.txt").read_text(encoding="utf-8")
                    with self.assertRaisesRegex(ConfigError, "正式巡检提示词"):
                        invalid = SimpleNamespace(**{**vars(config), "prompt_text": interface})
                        run_batch(groups, images, invalid, role, transport)
                    self.assertFalse(out.exists())
                    self.assertEqual(calls, [])
                expected_meta = None
                if role == "evaluation":
                    expected_meta = Path(directory) / "development" / "run_meta.json"
                    with self.assertRaisesRegex(ConfigError, "prompt_sha256"):
                        changed = SimpleNamespace(**{**vars(config), "prompt_text": "changed"})
                        run_batch(groups, images, changed, role, transport, expect_meta=expected_meta)
                    self.assertFalse(out.exists())
                    self.assertEqual(len(calls), 17)
                totals = run_batch(groups, images, config, role, transport,
                                   sleep=lambda _: None, expect_meta=expected_meta)
                self.assertEqual(sum(t["requests"] for t in totals.values()), count)
                batch = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
                records.extend(batch)
                self.assertEqual(len(batch), count)
                with (out / "predictions.csv").open(newline="") as stream:
                    slim = list(csv.DictReader(stream))
                    self.assertEqual(len(slim), count)
                    self.assertEqual(slim[0]["is_anomaly_raw"], "false")
                    self.assertEqual(slim[0]["uncertain_raw"], "false")
                self.assertNotIn("fake-secret", (out / "predictions.jsonl").read_text())
                self.assertNotIn("data:image", (out / "predictions.jsonl").read_text())
                if role == "evaluation":
                    for condition in ("A", "B"):
                        self.assertEqual(totals[condition]["both_parsed"], 30)
                        self.assertEqual(totals[condition]["same_judgment"], 30)
                if role == "development":
                    self.assertEqual(batch[0]["retries"], 1)
                    self.assertEqual(batch[1]["error_kind"], "json")
                    self.assertIsNone(batch[1]["judgment"])
                    self.assertEqual(len((out / "errors.jsonl").read_text().splitlines()), 2)

        identities = Counter((r["sample_id"], r["condition"], r["run"]) for r in records)
        self.assertEqual(len(identities), 136)
        self.assertTrue(all(value == 1 for value in identities.values()))
        self.assertEqual(Counter((r["role"], r["condition"], r["run"]) for r in records), {
            (role, condition, run): count
            for role, runs, count in (("development", [1], 8), ("evaluation", [1, 2], 30))
            for condition in ("A", "B") for run in runs
        })
        expected = [
            (["图1＝待检件", "图1＝正常参考件"][r["condition"] == "B"],
             [images[k][0] for k in ([reference, r["sample_id"]] if r["condition"] == "B"
                                     else [r["sample_id"]])])
            for r in records
        ]
        expected.insert(0, expected[0])  # First A request times out before it succeeds.
        self.assertEqual(len(calls), 137)
        for (prompt, urls, temperature), (prefix, expected_urls) in zip(calls, expected):
            self.assertTrue(prompt.startswith(prefix))
            self.assertEqual(urls, expected_urls)
            self.assertEqual(temperature, 0.0)
