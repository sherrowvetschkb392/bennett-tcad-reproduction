"""Information, acquisition budget, randomization, and export checks."""

import csv
import unittest
from itertools import permutations

import numpy as np

from ws2.measurement.adaptive import COST, FULL, NAMES, START, A, B, finish, random_expectation
from ws2.measurement.adaptive_fit import COLS, OUT, partitions
from ws2.replay.adaptive_meter import MODELS, measure


def rows(name):
    with (OUT / name).open(encoding="utf-8") as f:
        table = csv.DictReader(f)
        assert len(set(table.fieldnames)) == len(table.fieldnames)
        return list(table)


class TestAdaptive(unittest.TestCase):
    def test_partitions(self):
        seen = []
        for train, val, cal, test in partitions():
            self.assertEqual(len(train), 12500)
            self.assertEqual(len(val), 1000)
            np.testing.assert_array_equal(
                np.sort(np.r_[train, val, cal, test]), np.arange(25000)
            )
            seen.extend(test)
        np.testing.assert_array_equal(np.sort(seen), np.arange(25000))
        for panel in ("A", "B"):
            self.assertTrue(set(COLS["start"]) < set(COLS[panel]) < set(COLS["full"]))
        v = rows("validation.csv")
        self.assertEqual(len(v), 63)
        for r in v:
            self.assertEqual(
                float(r["val_" + r["epoch"]]),
                min(float(r[f"val_{j}"]) for j in range(5, 101, 5)),
            )

    def test_second_decision_reads_only_the_chosen_panels(self):
        c = np.array([START, B, A, B, START, A])
        called = []

        class Fake:
            @staticmethod
            def predict(x):
                return x

        def read(name, idx):
            np.testing.assert_array_equal(idx, np.flatnonzero(c == NAMES.index(name)))
            called.extend(idx)
            return idx.astype(float)

        action = finish({"A": Fake(), "B": Fake()}, c, 2, read)
        self.assertEqual(sorted(called), [1, 2, 3, 5])
        self.assertEqual(action.tolist(), [START, B, A, FULL, START, FULL])

    def test_random_expectation(self):
        err = np.random.default_rng(1).uniform(0, 150, (4, len(COST)))
        act = np.array([A, START, B, START])
        result = random_expectation(act, err, np.zeros(len(act)))
        brute = [err[np.arange(4), sample] for sample in permutations(act)]
        self.assertAlmostEqual(
            result["expected_gt100"], np.mean(np.sum(np.array(brute) > 100, axis=1))
        )
        self.assertAlmostEqual(result["expected_mae"], np.mean(brute))

    def test_budgets_and_error_accounting(self):
        s = [r for r in rows("summary.csv") if r["group"] == "all"]
        for r in s:
            n = [int(r["n_" + name]) for name in NAMES]
            self.assertEqual(sum(n), 25000)
            self.assertEqual(int(r["readings"]), int(COST @ n))
            if r["policy"] in (
                "gain",
                "gain_B",
                "risk",
                "spread",
                "fixed12",
                "choose",
                "three",
            ):
                self.assertEqual(int(r["readings"]), 300000)
            if r["policy"] == "three":
                self.assertEqual(n[FULL], 1000)
                self.assertEqual(n[START], 18500)
            self.assertEqual(
                int(r["gt100"]),
                sum(int(r[k]) for k in ("introduced", "persistent", "missed")),
            )

    def test_recompute_main_rows_and_single_device(self):
        table = rows("decisions.csv")
        self.assertEqual(
            [r["device"] for r in table], [f"{i:05d}" for i in range(25000)]
        )
        phi = np.array([float(r["phi_meV"]) for r in table])
        for summary in rows("summary.csv"):
            if summary["draw"] != "0" or summary["group"] != "all":
                continue
            key = "action_" + summary["policy"]
            y = np.array([float(r["pred_" + r[key]]) for r in table])
            self.assertEqual(int(summary["gt100"]), sum(abs(y - phi) > 100))
            self.assertAlmostEqual(
                float(summary["median"]), np.median(abs(y - phi)), delta=0.00001
            )
        with np.load(MODELS / "examples.npz", allow_pickle=False) as f:
            examples = dict(f)
        models = []
        for i in range(3):
            with np.load(MODELS / f"meter_{i}.npz", allow_pickle=False) as f:
                models.append(dict(f))
        stopping = set()
        for i, r in enumerate(table[:100]):
            model = models[int(r["fold"])]
            calls = []

            def read(cols, j=i, observed=calls):
                if not observed:
                    np.testing.assert_array_equal(cols, COLS["start"])
                else:
                    self.assertFalse(set(cols) & set(observed))
                observed.extend(cols)
                return examples["readings"][
                    j, np.searchsorted(examples["columns"], cols)
                ]

            out = measure(model, read)
            self.assertEqual(out["readings"], len(calls))
            self.assertAlmostEqual(
                out["gain_score"], float(r["gain_B"]), delta=0.000001
            )
            panel = "B" if len(calls) == 16 else "start"
            self.assertAlmostEqual(
                out["final_meV"], float(r["pred_" + panel]), delta=0.000001
            )
            stopping.add(len(calls))
        self.assertEqual(stopping, {8, 16})


if __name__ == "__main__":
    unittest.main()
