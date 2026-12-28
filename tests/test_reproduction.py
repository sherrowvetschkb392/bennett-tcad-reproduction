"""Offline checks of both equations and committed outputs. No model download."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np

from ws2.paper.recheck import OUT as RESULTS
from ws2.paper.recheck import score

IDS = [f"TEST_{i}" for i in range(25000, 26000)]


def read(path):
    with (RESULTS / path).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def metadata(path):
    return json.loads((RESULTS / path).read_text(encoding="utf8"))


class ReproductionTests(unittest.TestCase):
    def test_weighting(self):
        x = np.array([[[1.0, 1.0], [2.0, 3.0], [3.0, 5.0]]])
        y = x.copy()
        y[0, :, 0] = 2.0
        r2, parts = score(x, y)
        np.testing.assert_allclose(parts, [[0.0, 1.0]])
        self.assertAlmostEqual(r2[0], 0.5)

    def test_forward_scores(self):
        rows = read("scores.csv")
        self.assertEqual([r["device"] for r in rows], IDS)
        stats = metadata("summary.json")
        for tag in ["1000", "25000"]:
            r2 = np.array([float(r["r2_" + tag]) for r in rows])
            self.assertTrue(np.all(np.isfinite(r2)))
            self.assertAlmostEqual(np.median(r2), stats[tag]["median"])
            self.assertEqual(int((r2 < 0.95).sum()), stats[tag]["count_below_0.95"])
        self.assertAlmostEqual(stats["25000"]["median"], 0.9999705, places=5)
        self.assertAlmostEqual(stats["1000"]["median"], 0.994361, places=5)

    def test_s3(self):
        rows = sorted(read("scores.csv"), key=lambda r: float(r["r2_25000"]))
        vals = read("s3.csv")
        self.assertEqual(len(vals), 3)
        for row, pos, paper, observed in zip(
            vals, [5, 10, 25], [0.9915, 0.9970, 0.9973], [0.9985, 0.9990, 0.9994]
        ):
            self.assertEqual(int(row["rank_1based"]), pos + 1)
            self.assertEqual(row["device"], rows[pos]["device"])
            self.assertEqual(float(row["paper_v2_r2"]), paper)
            self.assertAlmostEqual(
                float(row["recheck_r2"]), float(rows[pos]["r2_25000"])
            )
            self.assertAlmostEqual(float(row["recheck_r2"]), observed, places=4)

    def test_inverse(self):
        rows = read("inverse_scores.csv")
        self.assertEqual([r["device"] for r in rows], IDS)
        summary = metadata("inverse_summary.json")
        for ch, key in [
            ("current", "current_r2"),
            ("derivative", "derivative_r2_diagnostic"),
        ]:
            cols = [k for k in rows[0] if k.startswith(ch + "_r2_")]
            self.assertEqual(len(cols), 4)
            scores = np.array([float(r[ch + "_r2"]) for r in rows])
            np.testing.assert_allclose(
                scores, [np.mean([float(r[c]) for c in cols]) for r in rows]
            )
            self.assertAlmostEqual(np.median(scores), summary[key]["median"])
        params = read("inverse_parameters.csv")
        self.assertEqual(len(params), 8)
        for par in params:
            errors = np.array([float(row["error_" + par["parameter"]]) for row in rows])
            self.assertAlmostEqual(
                np.abs(errors).mean(), float(par["mean_absolute_error"])
            )
            self.assertAlmostEqual(
                np.median(np.abs(errors)), float(par["median_absolute_error"])
            )

    def test_released_parameter_statistics(self):
        rows = read("inverse_scores.csv")
        stats = metadata("s4_s5_released.json")
        s4 = read("s4_released.csv")
        self.assertEqual(len(s4), 8)
        self.assertEqual(stats["s4_matches_of_16"], 16)
        for v in s4:
            errors = np.array([float(r["error_" + v["parameter"]]) for r in rows])
            for metric, actual in [
                ("medae", np.median(np.abs(errors))),
                ("std", np.std(errors)),
            ]:
                self.assertAlmostEqual(actual, float(v["observed_" + metric]))
                self.assertEqual(round(float(actual), 3), float(v["paper_" + metric]))
        a, b = np.array(
            [
                [float(r["error_acceptor_tail_" + k]) for r in rows]
                for k in ("peak", "width")
            ]
        )
        self.assertEqual((a * b < 0).sum(), stats["s5_opposite_signs"])
        self.assertEqual(round(100 * stats["s5_opposite_signs"] / len(rows)), 77)
        self.assertAlmostEqual(np.corrcoef(a, b)[0, 1], stats["s5_pearson_diagnostic"])

    def test_audit(self):
        audit = metadata("audit.json")
        self.assertEqual(audit["distinct_parameters"], 26000)
        self.assertEqual(
            audit["test_set_extrema"]["DOSpeak_min"]["device"], "TEST_25064"
        )
        self.assertEqual(
            audit["test_set_extrema"]["DonorEmid_max"]["device"], "TEST_25543"
        )
        self.assertGreater(audit["score_variants"]["as_released"]["minimum"], 0.9915)

    def test_crosscheck(self):
        result = metadata("keras_check.json")["checks"]
        for name in ("1000", "25000", "inverse"):
            self.assertLess(result[name]["max_abs_score_difference"], 1e-4)
        self.assertLess(
            result["inverse"]["max_abs_parameter_difference_fraction_of_span"], 1e-5
        )

    def test_training_records(self):
        smoke = metadata("inverse_smoke.json")
        self.assertTrue(smoke["smoke_test_only"])
        self.assertTrue(smoke["forward_checkpoint_verified"])
        self.assertEqual(smoke["finite_roundtrips"], 1000)
        for scaling in ("upstream", "train"):
            folder = Path(f"{scaling}-500-19700101")
            report = metadata(folder / "metrics.json")
            self.assertEqual(report["scaling"], scaling)
            items = read(folder / "split.csv")
            self.assertEqual(
                [r["partition"] for r in items], ["train"] * 425 + ["dev"] * 75
            )
            order = np.random.RandomState(19700101).permutation(25000)[:500]
            self.assertEqual([r["device"] for r in items], [f"{i:05d}" for i in order])
            results = read(folder / "test.csv")
            self.assertEqual([r["device"] for r in results], IDS)
            scores = np.array([float(r["r2"]) for r in results])
            self.assertAlmostEqual(np.quantile(scores, 0.05), report["p05"])
            self.assertAlmostEqual(np.median(scores), report["median"])
            self.assertEqual(int((scores < 0.95).sum()), report["failed_at_095"])
            epochs = read(folder / "epochs.csv")
            self.assertEqual(len(epochs), sum(report["epochs"]))
            for tick in range(4):
                cycle = [
                    float(r["val_loss"]) for r in epochs if int(r["cycle"]) == tick + 1
                ]
                self.assertEqual(len(cycle), report["epochs"][tick])
                self.assertAlmostEqual(min(cycle), report["best_val_by_cycle"][tick])


if __name__ == "__main__":
    unittest.main()
