"""机房巡检 v1 的离线测试：不联网，用假 transport 走完编排链路。"""
import csv
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

from qwen_probe.transport import TransportResponse
from scripts.run_machine_room import evaluate
from scripts.score_machine_room import compute

BASE = Path(__file__).resolve().parents[1]


def make_rows(n_ab=11, n_no=19):
    rows = []
    for i in range(n_ab):
        rows.append({"sample_id": f"mr-a{i:03d}", "truth": "abnormal", "image": f"a{i}.jpg"})
    for i in range(n_no):
        rows.append({"sample_id": f"mr-n{i:03d}", "truth": "normal", "image": f"n{i}.jpg"})
    return rows


class MachineRoomTests(unittest.TestCase):
    def _run(self, rows, handler, rounds=2):
        images = {r["sample_id"]: (f"data:image/jpeg;base64,{r['sample_id']}", r["sample_id"]) for r in rows}
        calls = []

        def create_image(model, prompt, urls, temperature, max_tokens):
            calls.append(urls[0])
            return handler(urls[0], len(calls))

        config = SimpleNamespace(
            out_dir=None, model_id="fake", api_base="https://example.invalid/v1",
            temperature=0, timeout_s=120, max_attempts=2, max_tokens=None,
            prompt_text="基础规则", api_key="example-secret",
        )
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        config.out_dir = Path(tmp.name) / "machine_room_v1_test"
        metrics = evaluate(rows, images, config, SimpleNamespace(create_image=create_image),
                           rounds, b"manifest-bytes")
        return config.out_dir, metrics, calls

    def test_free_category_is_accepted_and_counted(self):
        """自由类别（如「编织袋」）不得被判 schema 失败，异常图计为命中。"""
        def handler(url, n):
            body = {"is_anomaly": True, "uncertain": False,
                    "anomaly_types": ["编织袋"], "description": "通道中央有编织袋", "location": "通道中央"}
            return TransportResponse({}, json.dumps(body), None, None, None)

        rows = make_rows()
        out, metrics, calls = self._run(rows, handler)
        self.assertEqual(len(calls), 60)
        self.assertEqual(metrics["counts"]["failed"], 0)
        self.assertEqual(metrics["by_truth"]["abnormal"]["abnormal"], 22)   # 11 张 × 2 轮
        self.assertEqual(metrics["by_truth"]["normal"]["abnormal"], 38)     # 19 张 × 2 轮
        self.assertEqual(metrics["same_verdict"], 30)
        self.assertEqual(metrics["both_valid"], 30)

    def test_missing_uncertain_is_failed(self):
        def handler(url, n):
            body = {"is_anomaly": True, "anomaly_types": [], "description": "x"}
            return TransportResponse({}, json.dumps(body), None, None, None)

        rows = make_rows(n_ab=1, n_no=0)
        out, metrics, _ = self._run(rows, handler)
        self.assertEqual(metrics["by_truth"]["abnormal"]["failed"], 2)
        recs = [json.loads(l) for l in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(r["error_kind"] == "schema" for r in recs))
        self.assertTrue(all(r["violation"] for r in recs))

    def test_markdown_wrapped_is_failed_but_kept(self):
        def handler(url, n):
            body = {"is_anomaly": False, "uncertain": False, "anomaly_types": [], "description": "ok"}
            return TransportResponse({}, "```json\n" + json.dumps(body) + "\n```", None, None, None)

        rows = make_rows(n_ab=0, n_no=1)
        out, metrics, _ = self._run(rows, handler)
        self.assertEqual(metrics["by_truth"]["normal"]["failed"], 2)
        recs = [json.loads(l) for l in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertNotIn("example-secret", (out / "predictions.jsonl").read_text(encoding="utf-8"))
        self.assertTrue(all(r["error_kind"] == "schema" for r in recs))

    def test_run_meta_hashes(self):
        def handler(url, n):
            body = {"is_anomaly": None, "uncertain": True, "anomaly_types": [], "description": "反光遮挡"}
            return TransportResponse({}, json.dumps(body), None, None, None)

        rows = make_rows(n_ab=1, n_no=1)
        out, _, _ = self._run(rows, handler)
        meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
        for key in ("prompt_sha256", "manifest_sha256", "image_sha256", "model_id"):
            self.assertIn(key, meta)
        self.assertEqual(len(meta["image_sha256"]), 2)

    def test_pending_is_accepted_and_not_scored(self):
        """pending 行可被接收，但不进分母。"""
        rows = [{"sample_id": "p1", "truth": "pending", "image": "p1.jpg"},
                {"sample_id": "a1", "truth": "abnormal", "image": "a1.jpg"}]

        def handler(url, n):
            body = {"is_anomaly": True, "uncertain": False, "anomaly_types": [],
                    "description": "有异物", "location": "中央"}
            return TransportResponse({}, json.dumps(body), None, None, None)

        out, metrics, _ = self._run(rows, handler, rounds=1)
        self.assertEqual(metrics["by_truth"]["pending"]["abnormal"], 1)
        self.assertEqual(metrics["provenance"]["truth_counts"]["pending"], 1)
        from scripts.score_machine_room import compute as score
        preds = [json.loads(l) for l in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        m = score({"p1": {"truth": "pending"}, "a1": {"truth": "abnormal"}}, preds, 1, 1)
        self.assertEqual(m["sample_counts"]["abnormal"], 1)
        self.assertEqual(m["sample_counts"]["pending"], 1)
        self.assertEqual(m["truth_abnormal"]["abnormal"], 1)

    def test_missing_and_duplicate_records_are_reported(self):
        """缺记录 / 重复记录必须被检出，且 complete=False。"""
        manifest = {s: {"truth": "normal"} for s in ("s1", "s2", "s3")}
        preds = [
            {"sample_id": "s1", "truth": "normal", "run": 1, "verdict": "normal"},
            {"sample_id": "s1", "truth": "normal", "run": 1, "verdict": "normal"},
            {"sample_id": "s2", "truth": "normal", "run": 1, "verdict": "normal"},
        ]
        m = compute(manifest, preds, 1, 1)
        self.assertFalse(m["complete"])
        self.assertEqual(m["duplicates"], ["s1#r1"])
        self.assertEqual(m["missing"], ["s3#r1"])

    def test_complete_batch_is_flagged_complete(self):
        manifest = {s: {"truth": "normal"} for s in ("s1", "s2")}
        preds = [{"sample_id": s, "truth": "normal", "run": r, "verdict": "normal"}
                 for s in ("s1", "s2") for r in (1, 2)]
        m = compute(manifest, preds, 1, 2)
        self.assertTrue(m["complete"])

    def test_abstain_and_failed_are_separated(self):
        """弃权与失败必须分开计数；基线由真实样本量动态生成。"""
        manifest = {"a1": {"truth": "abnormal"}, "n1": {"truth": "normal"}}
        preds = [
            {"sample_id": "a1", "truth": "abnormal", "run": 1, "verdict": "null"},
            {"sample_id": "n1", "truth": "normal", "run": 1, "verdict": "normal"},
            {"sample_id": "a1", "truth": "abnormal", "run": 2, "verdict": "failed"},
            {"sample_id": "n1", "truth": "normal", "run": 2, "verdict": "normal"},
        ]
        m = compute(manifest, preds, round_no=1)
        self.assertEqual(m["truth_abnormal"]["null"], 1)
        self.assertEqual(m["truth_normal"]["normal"], 1)
        self.assertEqual(m["baselines"]["all_abnormal"]["truth_abnormal"]["abnormal"], 1)
        self.assertEqual(m["baselines"]["all_normal"]["truth_abnormal"]["normal"], 1)
        self.assertEqual(m["baselines"]["all_normal"]["truth_normal"]["normal"], 1)
        self.assertEqual(m["baselines"]["all_null"]["truth_normal"]["null"], 1)
        self.assertEqual(m["both_valid"], 1)      # a1 第二轮 failed，不计入分母
        self.assertEqual(m["same_verdict"], 1)


if __name__ == "__main__":
    unittest.main()
