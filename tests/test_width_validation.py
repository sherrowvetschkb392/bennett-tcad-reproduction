"""Offline tests for aggregating the upstream tandem loss over the dev set."""

import unittest

import numpy as np

from tests.test_reproduction import read
from ws2.width.width_validation import STAGES, WIDTHS, aggregate, losses_by_device


class WidthValidationTests(unittest.TestCase):
    def test_weighted_batches(self):
        # Three devices in batch one, one in batch two. Equal weighting of
        # batches or computing a single product would each give the wrong value.
        p = np.array([1.0, 1, 1, 16])
        c = np.array([4.0, 4, 4, 1])
        self.assertAlmostEqual(aggregate(p, c, 3), 2.5)
        self.assertAlmostEqual(aggregate(p, c, 4), np.sqrt(4.75 * 3.25))
        self.assertLess(aggregate(p, c, 3), aggregate(p, c, 4))
        self.assertAlmostEqual(aggregate(p, p, 3), aggregate(p, p, 4))

    def test_channel_boundary(self):
        # The second of the four channels is constant one. In the flattened
        # stream that contributes two jumps to the first difference, four
        # to the second. Gradient inputs (last four columns) must be ignored.
        features = np.zeros((1, 32, 8))
        features[:, :, 1] = 1
        features[:, :, 4:] = 77
        p, c = losses_by_device(
            np.ones((1, 8)), np.zeros((1, 8)), features, np.zeros((1, 32, 4))
        )
        self.assertEqual(p[0], 1)
        self.assertAlmostEqual(c[0], 32 / 128 + 2 / 127 + 4 / 126)

    def test_export(self):
        rows = read("width_validation.csv")
        self.assertEqual(
            [(int(r["width"]), r["stage"]) for r in rows],
            [(width, stage) for width in WIDTHS for stage in STAGES],
        )
        for r in rows:
            self.assertEqual(int(r["dev_count"]), 75)
            a, b = float(r["loss_75"]), float(r["loss_32"])
            self.assertAlmostEqual(
                a * a, float(r["parameter_mse"]) * float(r["curve_loss"])
            )
            self.assertGreaterEqual(b, 0)
            self.assertLessEqual(b, a + 1e-12)
            self.assertAlmostEqual(float(r["gap"]), a - b)
            self.assertEqual(r["fit_min_75"] == "", r["stage"] == "synthetic")
            if r["stage"] != "synthetic":
                folder = "inverse_500/" if r["width"] == "2048" else "inverse_w176_500/"
                epochs = read(folder + r["stage"] + "/epochs.csv")
                phase = STAGES[r["stage"]][2]
                best = min(float(e["val_loss"]) for e in epochs if e["phase"] == phase)
                self.assertAlmostEqual(float(r["fit_min_75"]), best)
                self.assertAlmostEqual(a, best, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
