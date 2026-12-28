"""Fixed-budget paired rereads under independent and correlated noise."""

import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from ws2.measurement.adaptive_fit import DRAWS
from ws2.replay.adaptive_meter import estimate
from ws2.measurement.interval import GATE_IDS, LIMIT, save, segments, summary
from ws2.measurement.readout import FIRST, PANEL, SEVERE, predict, raw_panel, sources
from ws2.replay.readout_meter import DEST, load_pair
from ws2.replay.repeat_meter import merge, priority

SEEDS = (*DRAWS, 3401, 3402, 3403, 3404)


def simulate(logs, noise, fresh, rho):
    return np.maximum(LIMIT, logs + rho * noise + np.sqrt(1 - rho**2) * fresh)


def choices(obs, up, fold, models, rng):
    choices = {
        "fixed": np.tile(np.arange(7, -1, -1), (up.sum(), 1)),
        "random": np.argsort(rng.random((up.sum(), 8)), axis=1),
        "sensitive": np.empty((up.sum(), 8), int),
    }
    for i, (_, new) in enumerate(models):
        choices["sensitive"][fold[up] == i] = priority(new, obs[(fold == i) & up])
    return choices


def dual_estimate(panel, fold, models, name):
    out = {k: np.empty(len(panel)) for k in ("direct", "refit")}
    for i, pair in enumerate(models):
        m = fold == i
        if m.any():
            for key, model in zip(out, pair):
                out[key][m] = estimate(model, name, panel[m]).mean(1)
    return out


def replay(args):
    seed, logs, phi = args
    models = [load_pair(5, i) for i in range(3)]
    noise = sources(seed, len(logs))[0]
    obs = np.maximum(logs + noise, LIMIT)
    before, full, up, fold = predict(obs, [old for old, _ in models])
    all16 = dual_estimate(obs, fold, models, "B")
    all8 = dual_estimate(obs[:, FIRST], fold, models, "start")
    baseline = {k: np.where(up, all16[k], all8[k]) for k in all16}
    np.testing.assert_allclose(
        baseline["direct"], np.where(up, full, before), rtol=0, atol=1e-9
    )
    orders = choices(obs, up, fold, models, np.random.default_rng([3502, seed]))
    fresh = np.random.default_rng([3501, seed]).normal(0, 0.01, logs.shape)
    rows, frequencies, triples = [], [], []
    costs = 8 + 8 * up.astype(int)
    groups = segments(phi)
    common = {"seed": seed, "set": "previous" if seed in DRAWS else "new"}

    def record(policy, rho, k, pred, counts):
        for key, y in pred.items():
            prior = abs(baseline[key] - phi) > SEVERE
            bad = abs(y - phi) > SEVERE
            for group in ("all", "low", "mid", "high"):
                mask = groups[group]
                rows.append(
                    {
                        **common,
                        "model": key,
                        "method": policy,
                        "pairs": k,
                        "rho": rho,
                        "group": group,
                        "readings": int(counts[mask].sum()),
                        **summary(y[mask], phi[mask]),
                        "corrected": int((mask & prior & ~bad).sum()),
                        "introduced": int((mask & ~prior & bad).sum()),
                    }
                )

    record("none", "", 0, baseline, costs)
    record("full", "", 0, all16, np.full(len(up), 16))
    for rho in (0.0, 0.8):
        repeat = simulate(logs, noise, fresh, rho)
        if rho == 0 and seed == SEEDS[0]:
            with np.load(DEST / "examples.npz", allow_pickle=False) as f:
                np.testing.assert_array_equal(f["level_5"], obs[:100])
            np.savez_compressed(
                DEST / "repeat.npz", columns=PANEL, independent=repeat[:100]
            )
        for policy, order in orders.items():
            for k in (1, 3):
                idx = order[:, :k]
                if rho == 0:
                    for j, gate in enumerate(GATE_IDS):
                        frequencies.append(
                            {
                                **common,
                                "method": policy,
                                "pairs": k,
                                "gate": gate,
                                "upgraded": int(up.sum()),
                                "selected": int((idx == j).sum()),
                            }
                        )
                chosen = np.hstack([idx, idx + 8])
                readings = np.take_along_axis(repeat[up], chosen, axis=1)
                avg = merge(obs[up], idx, readings)
                result = dual_estimate(avg, fold[up], models, "B")
                final = {key: base.copy() for key, base in baseline.items()}
                for key, value in result.items():
                    final[key][up] = value
                record(policy, rho, k, final, costs + 2 * k * up)
        # Post-hoc benchmark. Never use errors or the winning triple in priority().
        for gates in combinations(range(8), 3):
            pos = np.array(gates)
            chosen = np.r_[pos, pos + 8]
            y = baseline["refit"].copy()
            for i, (_, new) in enumerate(models):
                mask = up & (fold == i)
                panel = obs[mask]
                panel[:, chosen] = (panel[:, chosen] + repeat[np.ix_(mask, chosen)]) / 2
                y[mask] = estimate(new, "B", panel).mean(1)
            for group in ("all", "mid"):
                m = groups[group]
                triples.append(
                    {
                        **common,
                        "rho": rho,
                        "gates": " ".join(map(str, GATE_IDS[pos])),
                        "group": group,
                        "readings": int((costs[m] + 6 * up[m]).sum()),
                        **summary(y[m], phi[m]),
                    }
                )
    return rows, frequencies, triples


def run():
    logs, phi = raw_panel()
    results = defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed, (rows, freq, triples) in zip(
            SEEDS, pool.map(replay, [(s, logs, phi) for s in SEEDS])
        ):
            results["repeats"].extend(rows)
            results["frequency"].extend(freq)
            results["fixed_triples"].extend(triples)
            print(
                seed,
                [
                    (r["method"], r["group"], r["gt100"])
                    for r in rows
                    if r["model"] == "refit"
                    and r["rho"] in ("", 0)
                    and r["pairs"] != 1
                    and r["group"] in ("mid", "all")
                ],
                flush=True,
            )
    for key, table in results.items():
        save(key + ".csv", table)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    run()
