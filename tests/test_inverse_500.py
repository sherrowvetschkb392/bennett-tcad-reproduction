"""Audit the complete paired training records offline, without retraining."""

import unittest

import numpy as np

from ws2.paper.compare_inverse import check_design, paired, read_run
from ws2.paper.score_inverse import DEST, NAMES, RUNS, read_predictions
from tests.test_reproduction import IDS, metadata, read


class FreshInverseTests(unittest.TestCase):
    def test_same_devices_and_schedule(self):
        check_design()
        for variant in ("direct", "augmented"):
            folder = DEST / variant
            config = metadata(folder / "training.json")
            self.assertEqual(config["variant"], variant)
            self.assertEqual(config["seed"], 19700101)
            self.assertEqual(config["forward_tag"], "upstream-500-19700101")
            self.assertLess(config["max_abs_keras_numpy"], 2e-5)
            history = read(folder / "epochs.csv")
            sequence = [
                (phase, step, epoch + 1)
                for phase, lengths in config["epochs"].items()
                for step, size in enumerate(lengths, start=1)
                for epoch in range(size)
            ]
            self.assertEqual(
                [(r["phase"], int(r["cycle"]), int(r["epoch"])) for r in history],
                sequence,
            )
            for col in ("loss", "val_loss"):
                self.assertTrue(np.isfinite([float(r[col]) for r in history]).all())
            metrics = metadata(folder / "summary.json")["current_r2"]
            self.assertAlmostEqual(metrics["median"], config["median"])
            self.assertAlmostEqual(metrics["p05_linear"], config["p05"])

    def test_scores_and_units(self):
        # Independent barrier target from the public-weight swap diagnostic.
        phi = np.array([float(r["reference_meV"]) for r in read("barrier_swaps.csv")])
        scaling = metadata("scaling.json")
        for name in RUNS:
            folder = DEST / name
            rows = read_run(name)
            self.assertEqual(len(rows["current_r2"]), len(IDS))
            estimates = read_predictions(folder)
            self.assertEqual(estimates.shape, (1000, 8))
            self.assertTrue(np.all(np.abs(estimates) <= 1))
            lo, hi = scaling["pmin"][1], scaling["pmax"][1]
            affinity = lo + (estimates[:, 1].astype(float) + 1) * (hi - lo) * 0.5
            np.testing.assert_allclose(
                rows["error_schottky_barrier"],
                phi - (5000 - 1000 * affinity),
                atol=1e-9,
            )
            summary = metadata(folder / "summary.json")
            self.assertEqual(summary["new_sentaurus_runs"], 0)
            current = rows["current_r2"]
            channels = [v for k, v in rows.items() if k.startswith(("id_", "log10_"))]
            self.assertEqual(len(channels), 4)
            np.testing.assert_allclose(current, np.mean(channels, axis=0))
            for key, metric in [
                ("current_r2", "current_r2"),
                ("derivative_r2", "derivative_r2_diagnostic"),
            ]:
                s, v = summary[metric], rows[key]
                self.assertAlmostEqual(s["median"], np.median(v))
                self.assertAlmostEqual(s["p05_linear"], np.quantile(v, 0.05))
                self.assertAlmostEqual(s["p05_author_index"], np.sort(v)[50])
                self.assertEqual(s["n_below_0.95"], (v < 0.95).sum())
            params = read(folder / "parameters.csv")
            self.assertEqual([p["parameter"] for p in params], NAMES)
            for p in params:
                err = rows["error_" + p["parameter"]]
                self.assertAlmostEqual(float(p["observed_medae"]), np.median(abs(err)))
                self.assertAlmostEqual(float(p["observed_std"]), np.std(err))
            for k, offset in (
                ("barrier_by_true_value", 0),
                ("barrier_with_5p01_eV_reference", 10),
            ):
                split = summary[k]
                low = phi + offset < split["cutoff_meV"]
                for label, mask in (("low", low), ("rest", ~low)):
                    err = rows["error_schottky_barrier"][mask]
                    self.assertEqual(split[label]["n"], mask.sum())
                    self.assertAlmostEqual(
                        split[label]["median_r2"], np.median(current[mask])
                    )
                    self.assertAlmostEqual(
                        split[label]["medae_meV"], np.median(abs(err))
                    )

    def test_contrasts(self):
        runs = {s: read_run(s) for s in RUNS}
        rows = read(DEST / "contrasts.csv")
        self.assertEqual(len(rows), 22)
        for row in rows:
            self.assertEqual(row["target"], "augmented")
            key = row["metric"].removeprefix("abs_")
            a, b = runs[row["baseline"]][key], runs["augmented"][key]
            if row["better"] == "lower":
                a, b = np.abs(a), np.abs(b)
                better = b < a
            else:
                better = b > a
            q = float(row["quantile"])
            self.assertAlmostEqual(
                float(row["delta"]), np.quantile(b, q) - np.quantile(a, q)
            )
            self.assertEqual(int(row["n_target_better"]), better.sum())
            self.assertEqual(int(row["n_ties"]), (a == b).sum())
            self.assertLessEqual(float(row["paired_low"]), float(row["paired_high"]))

    def test_same_device_curve_and_barrier_tradeoff(self):
        from ws2.paper.sensitivity import THRESHOLD

        groups = read(DEST / "barrier_groups.csv")
        self.assertEqual(len(groups), 8)
        phi = np.array([float(r["reference_meV"]) for r in read("barrier_swaps.csv")])
        runs = {s: read_run(s) for s in RUNS}
        for row in groups:
            left, right = runs[row["baseline"]], runs["augmented"]
            low = phi + float(row["offset_meV"]) < THRESHOLD
            mask = low if row["group"] == "low" else ~low
            up = right["current_r2"] > left["current_r2"]
            a, b = (abs(r["error_schottky_barrier"]) for r in (left, right))
            self.assertEqual(int(row["n"]), mask.sum())
            self.assertEqual(int(row["r2_improved"]), (mask & up).sum())
            self.assertEqual(
                int(row["barrier_abs_error_worse"]), (mask & (b > a)).sum()
            )
            self.assertEqual(int(row["both"]), (mask & up & (b > a)).sum())
            self.assertAlmostEqual(
                float(row["delta_meV"]), np.median(b[mask]) - np.median(a[mask])
            )

    def test_paired_bootstrap_uses_common_indices(self):
        idx = np.random.default_rng(0).integers(0, 4, (100, 4))
        a = np.array([1, 7, 200, 1000])
        for q in (0.05, 0.5):
            out = paired(a, a - 1, q, False, idx)
            np.testing.assert_allclose(out[2:], [-1, -1, -1, 4, 0])


if __name__ == "__main__":
    unittest.main()
