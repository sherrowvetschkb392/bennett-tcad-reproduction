"""Paired recheck of the archived initial-noise decisions; no training or oracle."""

import csv

import numpy as np

from ws2.measurement.adaptive_fit import OUT, save
from ws2.design.sampling import stats


def run():
    with (OUT / "decisions.csv").open(encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    with (OUT / "individual.csv").open(encoding="utf-8") as f:
        per_fold = [r for r in csv.DictReader(f) if r["draw"] == "0"]
    thresholds = {r["fold"]: float(r["cutoff"]) for r in per_fold}
    phi = np.array([float(r["phi_meV"]) for r in data])
    fields = [k for k in data[0] if k.startswith("action_")]
    preds = {k[7:]: np.array([float(r["pred_" + r[k]]) for r in data]) for k in fields}
    route = np.array([float(r["gain_B"]) >= thresholds[r["fold"]] for r in data])
    preds["individual"] = np.where(route, preds["B"], preds["start"])
    single = stats(preds["individual"], phi)
    assert sum(route) == sum(int(r["upgraded"]) for r in per_fold)
    assert single["gt100"] == sum(int(r["gt100"]) for r in per_fold)
    save(
        "single_summary.csv",
        [
            {
                "draw": 0,
                "upgraded": int(route.sum()),
                "readings": int(8 * len(data) + 8 * sum(route)),
                **single,
            }
        ],
    )
    comparisons = []
    for before, after in [
        ("fixed12", "gain"),
        ("fixed12", "gain_B"),
        ("nested12", "gain_B"),
        ("B", "gain_B"),
        ("gain", "same_list_B"),
        ("choose", "choose_list_B"),
        ("fixed12", "individual"),
        ("B", "individual"),
    ]:
        bad1 = abs(preds[before] - phi) > 100
        bad2 = abs(preds[after] - phi) > 100
        comparisons.append(
            {
                "before": before,
                "after": after,
                "before_gt100": int(bad1.sum()),
                "after_gt100": int(bad2.sum()),
                "corrected": int((bad1 & ~bad2).sum()),
                "new": int((~bad1 & bad2).sum()),
                "both": int((bad1 & bad2).sum()),
            }
        )
    save("paired.csv", comparisons)


if __name__ == "__main__":
    run()
