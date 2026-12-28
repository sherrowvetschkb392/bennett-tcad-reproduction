"""Recompute matched summaries from archived predictions; no fitting."""

import csv
from collections import defaultdict

import numpy as np

from ws2.design.sampling import METHODS, OUT, SEEDS, N, splits, stats, write_table


def read(filename):
    with (OUT / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_predictions():
    table = np.genfromtxt(OUT / "predictions.csv", delimiter=",", names=True)
    assert np.array_equal(table["device"], np.arange(N))
    plans = read("plans.csv")
    assert len(plans) == 12
    for i, (_, _, test) in enumerate(splits()):
        assert (table["fold"][test] == i).all()
        for method in METHODS:
            matching = [
                r for r in plans if int(r["fold"]) == i and r["design"] == method
            ]
            assert len(matching) == 1
            assert table[f"in_{method}"][test].sum() == int(matching[0]["n_devices"])
    return table


def aggregate(table):
    pooled = defaultdict(list)
    rows = read("overall.csv")
    for row in rows:
        key = (row["case"], row["design"], row["encoding"])
        pooled[key].append(row)
        if row["case"] == "clean":
            check = stats(table[f"{key[1]}_{key[2]}_{row['seed']}"], table["phi_meV"])
            for field, value in check.items():
                assert abs(float(row[field]) - value) < 0.00002
    assert len(pooled) == 30
    summary = []
    for (case, method, encoding), group in pooled.items():
        assert sorted(int(r["seed"]) for r in group) == list(SEEDS)
        medians = {
            k: float(np.median([float(r[k]) for r in group]))
            for k in ("median", "mae", "p95", "gt50", "gt100")
        }
        summary.append(
            {
                "case": case,
                "design": method,
                "encoding": encoding,
                **medians,
                "pct50": round(100 * medians["gt50"] / N, 4),
                "pct100": round(100 * medians["gt100"] / N, 4),
            }
        )
    write_table("summary.csv", summary)


def stratify(table):
    phi = table["phi_meV"]
    u = table["in_uniform"].astype(bool)
    g = table["in_greedy"].astype(bool)
    groups = {
        "all": np.ones(N, dtype=bool),
        "uniform_only": u & ~g,
        "greedy_only": g & ~u,
        "both": u & g,
        "neither": ~u & ~g,
        "below170": phi < 170,
        "170to400": (phi >= 170) & (phi <= 400),
        "above400": phi > 400,
        **{f"fold_{i}": table["fold"] == i for i in range(3)},
    }
    result = []
    for method in (
        "uniform_log",
        "greedy_log",
        "balanced_log",
        "paired_log",
        "uniform_step",
        "greedy_step",
        "balanced_step",
        "paired_step",
        "uniform_ratio",
        "paired_ratio",
    ):
        err = np.stack([abs(table[f"{method}_{s}"] - phi) for s in SEEDS])
        if method == "uniform_log":
            base = err
        for group, mask in groups.items():
            if not mask.any():
                continue
            ae, old = err[:, mask], base[:, mask]
            new = (ae > 50) & (old <= 50)
            saved = (ae <= 50) & (old > 50)
            assert int(new.sum()) - int(saved.sum()) == int((ae > 50).sum()) - int(
                (old > 50).sum()
            )
            result.append(
                {
                    "method": method,
                    "group": group,
                    "n": int(mask.sum()),
                    "median_seed_medae": round(
                        float(np.median(np.median(ae, axis=1))), 4
                    ),
                    "avg_pct50": round(float((ae > 50).mean()) * 100, 4),
                    "avg_mae_delta": round(float((ae - old).mean()), 4),
                    "new50_sum_over_seeds": int(new.sum()),
                    "saved50_sum_over_seeds": int(saved.sum()),
                    "net50_sum_over_seeds": int(new.sum()) - int(saved.sum()),
                }
            )
    write_table("strata.csv", result)


if __name__ == "__main__":
    data = load_predictions()
    aggregate(data)
    stratify(data)
    print("All 30 clean model summaries agree with archived device predictions.")
