"""Offline audit of the continuation, early stop and zero-epoch control."""

import unittest

import numpy as np

from ws2.width.compare_extension import audit
from ws2.paper.score_inverse import EXTENDED, NARROW, read_predictions
from tests.test_reproduction import metadata, read


class ExtensionTests(unittest.TestCase):
    def test_checkpoint_selection(self):
        info = audit()
        data = read(EXTENDED / "augmented/epochs.csv")
        extra = [r for r in data if r["phase"] == "pretraining"]
        parent = [
            r
            for r in read(NARROW / "augmented/epochs.csv")
            if r["phase"] == "pretraining"
        ]
        history = metadata(EXTENDED / "augmented/training.json")["epochs"]
        self.assertEqual(len(parent), 100)
        self.assertEqual(len(extra), history["pretraining"][0])
        self.assertEqual(info["optimizer_variables_checked"], 18)
        self.assertEqual(info["parent_adam_steps"], 16650)
        self.assertAlmostEqual(
            info["parent_synthetic_val_loss"], float(parent[-1]["val_loss"])
        )
        values = [info["parent_synthetic_val_loss"]] + [
            float(r["val_loss"]) for r in extra
        ]
        best = int(np.argmin(values))
        self.assertEqual(info["selected_total_epochs"], 100 + best)
        self.assertAlmostEqual(info["selected_val_loss"], values[best])
        self.assertEqual(info["selected_adam_steps"], 16650 + 333 * best)
        for i in range(1, len(extra) + 1):
            waited = i - int(np.argmin(values[: i + 1]))
            if i < len(extra):
                self.assertLess(waited, 5)
            elif i < info["max_extra"]:
                self.assertEqual(waited, 5)

    def test_restart(self):
        chk = metadata(EXTENDED / "restart_check.json")
        self.assertEqual(chk["control_additional_epochs"], 0)
        self.assertEqual(chk["identical_normalized_predictions"], 8000)
        self.assertEqual(
            chk["identical_finetuning_log_rows"], sum(chk["control_finetuning"])
        )
        self.assertEqual(
            chk["parent_checkpoint_sha256"], audit()["parent_checkpoint_sha256"]
        )
        for item in chk["narrow_extended_dev"]:
            self.assertEqual(item["dev_count"], 75)
            self.assertAlmostEqual(
                item["loss_75"] ** 2, item["parameter_mse"] * item["curve_loss"]
            )
        if audit()["selected_total_epochs"] == 100:
            for stage in ["synthetic", "augmented"]:
                np.testing.assert_array_equal(
                    read_predictions(EXTENDED / stage), read_predictions(NARROW / stage)
                )
            for root in (NARROW, EXTENDED):
                rows = read(root / "augmented/epochs.csv")
                ft = [r for r in rows if r["phase"] == "finetuning"]
                if root == NARROW:
                    prior = ft
                else:
                    self.assertEqual(prior, ft)

    def test_contrasts(self):
        table = read(EXTENDED / "comparisons.csv")
        self.assertEqual(len(table), 60)
        self.assertEqual(sum(bool(row["passes"]) for row in table), 9)
        result = metadata(EXTENDED / "summary.json")
        self.assertTrue(result["post_hoc"])
        for row in table:
            self.assertAlmostEqual(
                float(row["delta"]),
                float(row["extended_value"]) - float(row["baseline_value"]),
            )
            if row["passes"]:
                self.assertEqual(row["baseline"], "w2048")
                self.assertEqual(
                    result["same_screen_vs_w2048"][row["metric"]],
                    row["passes"] == "True",
                )
        self.assertEqual(
            result["passes_all"], all(result["same_screen_vs_w2048"].values())
        )


if __name__ == "__main__":
    unittest.main()
