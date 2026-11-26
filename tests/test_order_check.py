import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from qwen_probe.transport import TransportResponse
from scripts.run_eval import CONDITIONS, run_order_check


class OrderCheckTests(unittest.TestCase):
    def test_swapping_images_requires_swapped_judgments(self):
        for ignores_order in (False, True):
            with self.subTest(ignores_order=ignores_order), tempfile.TemporaryDirectory() as directory:
                calls = []

                def create_image(model, prompt, urls, temperature, max_tokens):
                    calls.append((prompt, urls, temperature))
                    data = dict(is_anomaly=ignores_order or urls[1] == "target",
                                uncertain=False, anomaly_types=[], description="offline fixture")
                    return TransportResponse({}, json.dumps(data), None, None, None)

                config = SimpleNamespace(out_dir=Path(directory) / "preflight",
                                         prompt_text="formal", model_id="fake", max_tokens=None,
                                         api_base="https://example.invalid/v1",
                                         timeout_s=120, max_attempts=2)
                report = run_order_check(
                    "r", "t", {"r": ("reference", ""), "t": ("target", "")},
                    config, SimpleNamespace(create_image=create_image),
                )
                self.assertEqual([call[1] for call in calls],
                                 [["reference", "target"], ["target", "reference"]])
                expected_prompt = f"{CONDITIONS['B']}\n\nformal"
                self.assertTrue(all(call[0] == expected_prompt for call in calls))
                self.assertEqual(report["prompt_sha256"],
                                 hashlib.sha256(expected_prompt.encode()).hexdigest())
                self.assertEqual(report["passed"], not ignores_order)
                self.assertEqual(json.loads((config.out_dir / "order_check.json").read_text()),
                                 report)
