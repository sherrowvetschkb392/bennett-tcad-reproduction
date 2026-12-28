"""Validate budgets and compare fixed triples with per-device rereads from CSV alone."""

import csv
from itertools import combinations
from statistics import mean

from ws2.measurement.interval import GATE_IDS, OUT, save
from ws2.measurement.repeat import SEEDS


def rows(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def audit():
    records = rows("repeats")
    grid = rows("fixed_triples")
    freq = rows("frequency")
    table = {
        (
            int(r["seed"]),
            r["group"],
            r["model"],
            r["method"],
            int(r["pairs"]),
            r["rho"],
        ): r
        for r in records
    }
    assert len(table) == len(records) == 8 * 4 * 2 * 14
    for (seed, group, model, method, k, rho), r in table.items():
        no = table[seed, group, model, "none", 0, ""]
        n = int(no["n"])
        up = int(no["readings"]) // 8 - n
        assert 0 <= up <= n
        assert int(r["readings"]) == (
            n * 16 if method == "full" else n * 8 + up * (8 + 2 * k)
        )
        assert r["readings"] == table[seed, group, "direct", method, k, rho]["readings"]
        assert int(r["gt100"]) == int(no["gt100"]) + int(r["introduced"]) - int(
            r["corrected"]
        )
        if group == "all":
            for col in ("n", "readings", "gt100", "corrected", "introduced"):
                assert int(r[col]) == sum(
                    int(table[seed, g, model, method, k, rho][col])
                    for g in ("low", "mid", "high")
                )
    assert len(freq) == 8 * 3 * 2 * 8
    for seed in SEEDS:
        for method in ("fixed", "random", "sensitive"):
            for k in (1, 3):
                bins = [
                    r
                    for r in freq
                    if (int(r["seed"]), r["method"], int(r["pairs"]))
                    == (seed, method, k)
                ]
                up = (
                    int(table[seed, "all", "refit", "none", 0, ""]["readings"]) // 8
                    - 25000
                )
                assert {int(r["gate"]) for r in bins} == set(GATE_IDS)
                assert all(
                    int(r["upgraded"]) == up and 0 <= int(r["selected"]) <= up
                    for r in bins
                )
                assert sum(int(r["selected"]) for r in bins) == k * up
    fixed = {(int(r["seed"]), r["group"], r["rho"], r["gates"]): r for r in grid}
    triples = [" ".join(map(str, c)) for c in combinations(GATE_IDS, 3)]
    assert len(fixed) == len(grid) == 8 * 2 * 2 * 56
    for (seed, group, rho, gates), r in fixed.items():
        baseline = table[seed, group, "refit", "fixed", 3, rho]
        assert gates in triples and r["readings"] == baseline["readings"]
        if gates == triples[-1]:
            for key in ("median", "p95", "mae", "gt100", "gt50"):
                assert r[key] == baseline[key]
    return table, fixed, triples


def comparison():
    table, fixed, triples = audit()
    for group in ("all", "mid"):
        for rho in ("0.0", "0.8"):
            for split, seeds in (
                ("first4", SEEDS[:4]),
                ("last4", SEEDS[4:]),
                ("all8", SEEDS),
            ):
                methods = {}
                for name in ("none", "full", "fixed", "random", "sensitive"):
                    repeat = name not in ("none", "full")
                    methods[name] = [
                        table[
                            s,
                            group,
                            "refit",
                            name,
                            3 if repeat else 0,
                            rho if repeat else "",
                        ]
                        for s in seeds
                    ]
                scores = {
                    g: [int(fixed[s, group, rho, g]["gt100"]) for s in seeds]
                    for g in triples
                }
                best = min(scores, key=lambda g: sum(scores[g]))
                mins = [min(v) for v in zip(*scores.values())]
                adaptive = [int(r["gt100"]) for r in methods["sensitive"]]
                yield {
                    "group": group,
                    "rho": rho,
                    "seeds": split,
                    "mean_readings": mean(
                        int(r["readings"]) for r in methods["sensitive"]
                    ),
                    **{
                        name: mean(int(r["gt100"]) for r in records)
                        for name, records in methods.items()
                    },
                    "best_fixed_gates": best,
                    "best_fixed_mean": mean(scores[best]),
                    "mean_of_per_draw_minima": mean(mins),
                    "wins_vs_per_draw_min": sum(a < b for a, b in zip(adaptive, mins)),
                    "ties_vs_per_draw_min": sum(a == b for a, b in zip(adaptive, mins)),
                }


if __name__ == "__main__":
    save("comparison.csv", list(comparison()))
