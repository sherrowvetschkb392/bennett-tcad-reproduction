"""Refit the two estimators at known reporting limits. Do not refit the policy."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ws2.measurement.adaptive_export import pack_estimator
from ws2.measurement.adaptive_fit import COLS, partitions
from ws2.design.increment import ratio_map
from ws2.measurement.readout import FIRST, LOG_F, PANEL, F, load_models, raw_panel
from ws2.replay.readout_meter import DEST
from ws2.design.sampling import SEEDS, fit_one


def fill_values(train_logs, limit):
    """Mean legacy log reading per censored channel, using training rows only."""
    mask = train_logs <= limit
    count = mask.sum(axis=0)
    totals = np.where(mask, np.maximum(train_logs, LOG_F), 0.0).sum(axis=0)
    return np.divide(totals, count, out=np.full_like(totals, limit), where=count > 0)


def refit(pool, i, train, val, logs, phi, level):
    limit = np.log10(level * F)
    jobs = {}
    clipped = np.maximum(logs, limit)
    for name, z in [("start", clipped[:, FIRST]), ("B", clipped)]:
        mode = ratio_map(4) if name == "start" else "ratio"
        # Only pass fitting and validation rows. fit_one also returns diagnostics
        # on a third subset in other uses, so reuse validation there.
        ids = np.r_[train, val]
        t = np.arange(len(train))
        v = np.arange(len(train), len(ids))
        for seed in SEEDS:
            task = (i, name, mode, seed, z[ids], 0.0, phi[ids], (t, v, v), COLS[name])
            jobs[name, seed] = pool.submit(fit_one, task, return_model=True)
    model = {}
    for name in ("start", "B"):
        pack_estimator(model, name, [jobs[name, s].result() for s in SEEDS])
    return model


def run():
    logs, phi = raw_panel()
    old = load_models()
    DEST.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for level in (1, 2, 5):
            for i, (train, val, _, _) in enumerate(partitions()):
                model = refit(pool, i, train, val, logs, phi, level)
                if level == 1:
                    for name, array in model.items():
                        np.testing.assert_allclose(
                            array, old[i][name], atol=1e-10, rtol=0
                        )
                else:
                    limit = np.log10(level * F)
                    np.savez_compressed(
                        DEST / f"limit_{level}_{i}.npz",
                        **model,
                        columns=PANEL,
                        limit=limit,
                        log_F=LOG_F,
                        fill=fill_values(logs[train], limit),
                    )
                print(f"{level}F fold {i} complete", flush=True)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    run()
