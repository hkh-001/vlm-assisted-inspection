import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from qwen_probe.transport import TransportResponse
from scripts.run_eval import run_order_check


class OrderCheckTests(unittest.TestCase):
    def test_swapping_images_requires_swapped_judgments(self):
        for ignores_order in (False, True):
            with self.subTest(ignores_order=ignores_order), tempfile.TemporaryDirectory() as directory:
                calls = []

                def create_image(model, prompt, urls, temperature, max_tokens):
                    calls.append((prompt, urls, temperature))
                    data = {
                        f"image_{index}": dict(
                            is_anomaly=url == "target", uncertain=False,
                            anomaly_types=[], description="offline fixture",
                        )
                        for index, url in enumerate(
                            ["reference", "target"] if ignores_order else urls, 1
                        )
                    }
                    return TransportResponse({}, json.dumps(data), None, None, None)

                config = SimpleNamespace(out_dir=Path(directory) / "preflight",
                                         prompt_text="formal", model_id="fake", max_tokens=None)
                report = run_order_check(
                    "r", "t", {"r": ("reference", ""), "t": ("target", "")},
                    config, SimpleNamespace(create_image=create_image),
                )
                self.assertEqual([call[1] for call in calls],
                                 [["reference", "target"], ["target", "reference"]])
                self.assertEqual(calls[0][0], calls[1][0])
                self.assertEqual(report["passed"], not ignores_order)
                self.assertEqual(json.loads((config.out_dir / "order_check.json").read_text()),
                                 report)
