"""Train nested-panel estimators. Only calibration and held-out predictions are cached."""

import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ws2.paper import recheck as ref
from ws2.design.increment import pair_cols, ratio_map
from ws2.design.sampling import SEEDS, fit_one, load_pool, splits

START = np.array([0, 9, 22, 31])
GATES = {
    "start": START,
    "A": np.sort(np.r_[START, [4, 13, 18, 27]]),
    "B": np.sort(np.r_[START, [1, 3, 6, 15]]),
    "fixed12": np.rint(np.linspace(0, 31, 6)).astype(int),
    "full": np.arange(32),
    # Additional fixed 12-reading controls after the primary comparison.
    "nested12": np.sort(np.r_[START, [3, 15]]),
    "low12": np.array([0, 1, 3, 6, 15, 31]),
}
COLS = {name: pair_cols(g) for name, g in GATES.items()}
OUT = ref.OUT / "adaptive"
CACHE = ref.BASE / ".models" / "adaptive_v1"
DRAWS = (1222, 2401, 2402, 2403)


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def partitions():
    for train, remaining, test in splits():
        yield train, remaining[:1000], remaining[1000:], test


def run():
    x, phi = load_pool()
    CACHE.mkdir(exist_ok=True, parents=True)
    trace_rows = []
    plans = []
    for name, indices in GATES.items():
        plans.append(
            {
                "panel": name,
                "readings": 2 * len(indices),
                "gate_indices": " ".join(str(int(j)) for j in indices),
                "Vgs": " ".join(f"{v:.1f}" for v in ref.V[indices]),
            }
        )
    save("panels.csv", plans)
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, (train, val, cal, test) in enumerate(partitions()):
            targets = np.r_[cal, test]
            noises = []
            for seed in DRAWS:
                dz = np.random.default_rng(seed).normal(0, 0.01, x.shape)[targets]
                noises.append(dz)
            tasks = []
            for name, cols in COLS.items():
                mode = "ratio" if len(cols) == 16 else ratio_map(len(cols) // 2)
                perturbations = tuple(d[:, cols] for d in noises)
                for seed in SEEDS:
                    tasks.append(
                        (
                            i,
                            name,
                            mode,
                            seed,
                            x[:, cols].copy(),
                            perturbations,
                            phi,
                            (train, val, targets),
                            cols,
                        )
                    )
            forecasts = {
                name: np.empty((len(DRAWS), len(targets), len(SEEDS))) for name in GATES
            }
            for fold, name, _, seed, epoch, trace, p in pool.map(fit_one, tasks):
                forecasts[name][:, :, SEEDS.index(seed)] = p[2:]
                trace_rows.append(
                    {
                        "fold": fold,
                        "panel": name,
                        "seed": seed,
                        "n_train": len(train),
                        "n_val": len(val),
                        "n_policy": len(cal),
                        "n_test": len(test),
                        "epoch": epoch,
                        **{
                            f"val_{5 * (j + 1)}": round(float(v), 7)
                            for j, v in enumerate(trace)
                        },
                    }
                )
                if seed == SEEDS[-1]:
                    print("Completed", i, name, flush=True)
            save("validation.csv", trace_rows)
            # Counterfactuals for offline evaluation only, not classifier inputs.
            np.savez(
                CACHE / f"fold{i}.npz",
                ids=targets,
                phi=phi[targets],
                obs=np.stack([x[targets] + n for n in noises]),
                **forecasts,
            )


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    run()
