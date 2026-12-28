"""Follow-up: shared-scale control and response to independent log-current noise."""

import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ws2.design.ratio_controls import OUT, matrix, save
from ws2.design.sampling import SEEDS, N, design, encode, fit_one, load_pool, splits, stats

CASES = ("clean", "mild", "nominal", "strong")
JOBS = (
    ("ratio", False),
    ("swap_high", False),
    ("zca", False),
    ("ridge", False),
    ("ratio", True),
    ("zca", True),
    ("ridge", True),
)


def transform(train, mode):
    if mode == "swap_high":
        w = matrix(train, "ratio")
        w[8:, 8:] = np.eye(8)[:, np.arange(8) ^ 1]
        return w
    if mode == "ridge":
        std = train.std(0)
        q = (train - train.mean(0)) / std
        lam, u = np.linalg.eigh(q.T @ q / len(q) + np.diag((0.01 / std) ** 2))
        return ((u / np.sqrt(lam)) @ u.T) / std[:, None]
    return matrix(train, mode)


def run():
    x, phi = load_pool()
    cols = design(None, None, "uniform")
    z = x[:, cols].copy()
    noise = np.random.default_rng(1222).normal(0, 0.01, x.shape)[:, cols]
    results = {}
    detail = []
    diagnostics = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, parts in enumerate(splits()):
            train, _, test = parts
            perturb = tuple(noise[test] * a for a in (0.3, 1.0, 2.0))
            jobs = []
            for mode, aug in JOBS:
                w = transform(z[train], mode)
                enc = "ratio" if mode == "ratio" else w
                scale = None
                if mode == "swap_high":
                    scale = encode(z[train], "ratio").std(0)
                divisor = scale if scale is not None else encode(z, enc)[train].std(0)
                norm = w / divisor
                if not aug:
                    diagnostics.append(
                        {
                            "fold": i,
                            "mode": mode,
                            "rms_noise_standardized": 0.01 * np.linalg.norm(norm) / 4,
                            "max_direction_noise": 0.01 * np.linalg.norm(norm, ord=2),
                        }
                    )
                for seed in SEEDS:
                    task = (i, (mode, aug), enc, seed, z, perturb, phi, parts)
                    if aug:
                        task = (*task, cols)
                    jobs.append(pool.submit(fit_one, task, input_scale=scale))
            for job in jobs:
                fold, (mode, aug), _, seed, epoch, trace, p = job.result()
                for case, arr in zip(CASES, p[[0, 2, 3, 4]], strict=True):
                    key = (mode, aug, case, seed)
                    if key not in results:
                        results[key] = np.full(N, np.nan)
                    results[key][test] = arr
                    detail.append(
                        {
                            "fold": fold,
                            "mode": mode,
                            "augmented": int(aug),
                            "seed": seed,
                            "case": case,
                            "epoch": epoch,
                            "val_mae": round(min(trace), 6),
                            **stats(arr, phi[test]),
                        }
                    )
            print("Completed stress fold", i, flush=True)
    rows = []
    summaries = []
    for mode, aug in JOBS:
        for case in CASES:
            values = []
            for seed in SEEDS:
                yhat = results[mode, aug, case, seed]
                assert np.isfinite(yhat).all()
                m = stats(yhat, phi)
                values.append(m)
                rows.append(
                    {
                        "mode": mode,
                        "augmented": int(aug),
                        "case": case,
                        "seed": seed,
                        **m,
                    }
                )
            summaries.append(
                {
                    "mode": mode,
                    "augmented": int(aug),
                    "case": case,
                    **{k: float(np.median([s[k] for s in values])) for k in m},
                }
            )
    with (OUT / "control_seeds.csv").open(encoding="utf-8") as f:
        check = list(csv.DictReader(f))
    for row in rows:
        if (
            row["mode"] in ("ratio", "zca")
            and not row["augmented"]
            and row["case"] in ("clean", "nominal")
        ):
            case = "clean" if row["case"] == "clean" else "noise"
            (expected,) = [
                r
                for r in check
                if r["case"] == case
                and r["mode"] == row["mode"]
                and int(r["seed"]) == row["seed"]
            ]
            assert all(float(expected[k]) == row[k] for k in m)
    save("stress_folds.csv", detail)
    save("stress_seeds.csv", rows)
    save("stress_summary.csv", summaries)
    save("noise_gain.csv", diagnostics)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    run()
