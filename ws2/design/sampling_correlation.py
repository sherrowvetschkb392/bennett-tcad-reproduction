"""Secondary paired-noise sensitivity analysis at fixed marginal noise."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ws2.design.sampling import SEEDS, N, design, fit_one, load_pool, splits, stats, write_table
from ws2.design.sampling_audit import read

RHO = (0.0, 0.5, 0.9, 1.0)


def correlate(dz, rho):
    """Both sweeps retain the same marginal standard deviation."""
    a, b = np.split(dz, 2, axis=1)
    return np.column_stack((a, rho * a + np.sqrt(1 - rho**2) * b))


def run():
    x, phi = load_pool()
    noise = np.random.default_rng(1222).normal(0, 0.01, x.shape)
    baseline = read("overall.csv")
    augmented = read("noise_overall.csv")
    pred = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, parts in enumerate(splits()):
            train, _, test = parts
            cols = design(x[train], phi[train], "uniform")
            perturbations = tuple(correlate(noise[test][:, cols], r) for r in RHO)
            tasks = []
            for kind in ("standard", "augmented"):
                for mode in ("log", "ratio"):
                    for seed in SEEDS:
                        task = (
                            i,
                            kind,
                            mode,
                            seed,
                            x[:, cols].copy(),
                            perturbations,
                            phi,
                            parts,
                        )
                        tasks.append(task if kind == "standard" else (*task, cols))
            for _, kind, mode, seed, _, _, values in pool.map(fit_one, tasks):
                for r, v in zip(RHO, values[2:], strict=True):
                    key = (kind, mode, seed, r)
                    if key not in pred:
                        pred[key] = np.full(N, np.nan)
                    pred[key][test] = v
            print("Finished correlation check, fold", i, flush=True)
    rows = []
    for (kind, mode, seed, r), values in pred.items():
        assert np.isfinite(values).all()
        scores = stats(values, phi)
        if r == 0:
            reference = baseline if kind == "standard" else augmented
            (row,) = [
                a
                for a in reference
                if a["design"] == "uniform"
                and a["case"] == "noise"
                and a["encoding"] == mode
                and int(a["seed"]) == seed
            ]
            assert all(float(row[k]) == v for k, v in scores.items())
        rows.append(
            {"training": kind, "encoding": mode, "seed": seed, "rho": r, **scores}
        )
    write_table("correlation.csv", rows)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    run()
