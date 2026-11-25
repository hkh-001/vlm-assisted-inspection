"""Check denominators and completeness for the stage-three report."""
import unittest

from scripts.compute_metrics import compute, markdown, rate, review_metrics


class MetricsTests(unittest.TestCase):
    def test_unknown_failures_zero_denominator_and_paired_agreement(self):
        manifest = [
            dict(sample_id=key, role="evaluation", label=label, group=group)
            for key, label, group in (
                ("n", "normal", "normal"), ("x", "anomaly", "appearance"),
                ("y", "anomaly", "constraint"), ("z", "anomaly", "other"),
            )
        ]
        states = {"A": [("anomaly", "normal"), ("anomaly", "anomaly"),
                        ("unknown", "unknown"), ("failed", "anomaly")],
                  "B": [("normal", "normal"), ("unknown", "unknown"),
                        ("failed", "failed"), ("normal", "normal")]}
        rows = [
            dict(sample_id=sample["sample_id"], role="evaluation", condition=condition,
                 run=str(run), judgment=state if state != "failed" else "",
                 status="failed" if state == "failed" else "ok")
            for condition, values in states.items()
            for sample, pair in zip(manifest, values)
            for run, state in enumerate(pair, 1)
        ]
        manifest[1]["category"] = "burnt,dirt"
        rows[2]["anomaly_types"] = '["Dirt"]'
        result = compute(manifest, rows)
        self.assertEqual(result["A"]["overall"]["category_hit_rate"], rate(1, 1))
        self.assertEqual(result["B"]["overall"]["category_hit_rate"], rate(0, 0))
        reviews = [dict(sample_id="n", condition="A", decision="直接采用"),
                   dict(sample_id="x", condition="A", decision="modify"),
                   dict(sample_id="n", condition="B", decision="reject"),
                   dict(sample_id="z", condition="B", decision=""),
                   dict(sample_id="z", condition="A", decision="modify"),
                   dict(sample_id="y", condition="A", decision="reject")]
        review = review_metrics(reviews, rows)
        self.assertEqual(review["A"]["adopt"], rate(1, 2))
        self.assertEqual(review["B"]["reject"], rate(1, 1))
        self.assertEqual(review["overall"]["modify"], rate(1, 3))
        self.assertEqual(review["B"]["coverage"], rate(1, 2))
        self.assertEqual(review["B"]["pending"], 1)
        self.assertEqual(review["A"]["noncandidate_reviewed"], 2)
        self.assertEqual(review_metrics([], rows)["overall"]["pending"], 4)
        with self.assertRaisesRegex(ValueError, "重复"):
            review_metrics(reviews + reviews[:1], rows)
        first = result["A"]["overall"]
        self.assertEqual(first["recall"], rate(1, 3))
        self.assertEqual(first["precision"], rate(1, 2))
        self.assertEqual(first["false_positive_rate"], rate(1, 1))
        self.assertEqual(first["coverage"], rate(2, 4))
        self.assertEqual(first["both_parsed"], rate(3, 4))
        self.assertEqual(first["agreement"], rate(2, 3))
        self.assertEqual(result["B"]["overall"]["precision"], rate(0, 0))
        self.assertEqual(result["A"]["other"]["first_run_counts"]["failed"], 1)
        self.assertIn("0/0 (不可计算)", markdown(result))
        with self.assertRaisesRegex(ValueError, "缺少"):
            compute(manifest, rows[:-1])
        with self.assertRaisesRegex(ValueError, "重复"):
            compute(manifest, rows + rows[:1])
