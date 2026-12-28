"""Post-hoc noise control on the two common-gate schedules, same clean validation."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ws2.design.sampling import SEEDS, N, design, fit_one, load_pool, splits, stats, write_table
from ws2.design.sampling_audit import read


def run():
    x, phi = load_pool()
    noise = np.random.default_rng(1222).normal(0, 0.01, x.shape)
    references = read("overall.csv")
    predictions = {}
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, parts in enumerate(splits()):
            train, _, test = parts
            tasks = []
            for name in ("uniform", "paired"):
                cols = design(x[train], phi[train], name)
                assert np.array_equal(cols[:8] + 32, cols[8:])
                for mode in ("log", "ratio"):
                    for seed in SEEDS:
                        tasks.append(
                            (
                                i,
                                name,
                                mode,
                                seed,
                                x[:, cols].copy(),
                                noise[test][:, cols],
                                phi,
                                parts,
                                cols,
                            )
                        )
            for fold, name, mode, seed, epoch, trace, preds in pool.map(fit_one, tasks):
                for case, pred in (("clean", preds[0]), ("noise", preds[2])):
                    key = (name, mode, case, seed)
                    if key not in predictions:
                        predictions[key] = np.full(N, np.nan)
                    predictions[key][test] = pred
                    rows.append(
                        {
                            "fold": fold,
                            "design": name,
                            "encoding": mode,
                            "case": case,
                            "seed": seed,
                            "epoch": epoch,
                            "val_mae": round(min(trace), 6),
                            **stats(pred, phi[test]),
                        }
                    )
            print("Completed augmented training, fold", i, flush=True)
    write_table("noise_folds.csv", rows)
    summary = []
    for (name, mode, case, seed), values in predictions.items():
        assert np.isfinite(values).all()
        (ref,) = [
            r
            for r in references
            if r["design"] == name
            and r["encoding"] == mode
            and r["case"] == case
            and int(r["seed"]) == seed
        ]
        summary.append(
            {
                "design": name,
                "encoding": mode,
                "case": case,
                "seed": seed,
                "base_median": ref["median"],
                "base_gt50": ref["gt50"],
                "base_gt100": ref["gt100"],
                **stats(values, phi),
            }
        )
    write_table("noise_overall.csv", summary)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    run()
