"""Offline verification of model dimensions, projection trimming and timings."""

import unittest

import numpy as np

from tests.test_reproduction import metadata, read
from ws2.width.width_bench import ATOL, BATCHES, MODELS, ROUNDS, cost, predict, trim


class WidthBenchTests(unittest.TestCase):
    def test_storage_and_macs(self):
        for w, o, n, mac in (
            (2048, 136, 5_005_448, 4_997_120),
            (2048, 8, 4_743_176, 4_734_976),
            (176, 136, 100_808, 99_968),
            (176, 8, 78_152, 77_440),
        ):
            result = cost(w, o)
            self.assertEqual(result["parameters"], n)
            self.assertEqual(result["fp32_bytes"], n * 4)
            self.assertEqual(result["dense_macs_per_device"], mac)

    def test_removing_output_columns(self):
        rng = np.random.default_rng(101)
        w = 176
        shapes = [(256, w), (w,), (w,), (w,), (w, w), (w,), (w, 136), (136,)]
        full = tuple(rng.normal(0, 0.1, shape).astype(np.float32) for shape in shapes)
        short = trim(full)
        for a, b in zip(full[-2:], short[-2:]):
            self.assertFalse(np.shares_memory(a, b))
            np.testing.assert_array_equal(a[..., :8], b)
        self.assertEqual(sum(t.size for t in short), 78_152)
        for n in BATCHES:
            x = rng.normal(size=(n, 32, 8)).astype(np.float32)
            target = predict(x, full)
            self.assertEqual(target.shape, (n, 136))
            np.testing.assert_allclose(
                predict(x, short), target[:, :8], atol=ATOL, rtol=0
            )

    def test_recorded_benchmark(self):
        report = metadata("width_bench.json")
        self.assertEqual(report["devices"], 1000)
        self.assertEqual(report["rounds"], ROUNDS)
        self.assertEqual({b["num_threads"] for b in report["blas"]}, {1})
        rows = read("width_bench.csv")
        self.assertEqual(len(rows), ROUNDS * len(BATCHES) * len(MODELS) * 2)
        for width, tag in MODELS.items():
            item = report["widths"][str(width)]
            self.assertEqual(item["checkpoint"], tag)
            self.assertEqual([d["batch"] for d in item["agreement"]], list(BATCHES))
            for check in item["agreement"]:
                for key in (
                    "max_abs_trim",
                    "max_abs_full_vs_keras",
                    "max_abs_trim_vs_keras",
                ):
                    self.assertTrue(0 <= check[key] <= ATOL)
            for outputs in (136, 8):
                summary = item[str(outputs)]
                for key, value in cost(width, outputs).items():
                    self.assertEqual(summary[key], value)
                self.assertEqual(
                    [t["batch"] for t in summary["timings"]], list(BATCHES)
                )
                for t in summary["timings"]:
                    batch = t["batch"]
                    subset = [
                        r
                        for r in rows
                        if int(r["width"]) == width
                        and int(r["outputs"]) == outputs
                        and int(r["batch"]) == batch
                    ]
                    self.assertEqual(
                        [int(r["round"]) for r in subset], list(range(1, ROUNDS + 1))
                    )
                    self.assertEqual(
                        {int(r["calls"]) for r in subset}, {BATCHES[batch]}
                    )
                    us = (
                        np.array([int(r["elapsed_ns"]) for r in subset])
                        / BATCHES[batch]
                        / 1000
                    )
                    self.assertTrue(np.all(us > 0))
                    np.testing.assert_allclose(
                        [t["q25_us"], t["median_us"], t["q75_us"]],
                        np.percentile(us, [25, 50, 75]),
                    )
                    self.assertAlmostEqual(
                        t["median_us_per_device"], np.median(us) / batch
                    )


if __name__ == "__main__":
    unittest.main()
