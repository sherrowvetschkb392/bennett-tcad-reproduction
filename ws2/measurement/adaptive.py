"""Offline replay with separate devices for estimator, checkpoint, policy and test."""

import csv

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from ws2.measurement.adaptive_fit import CACHE, COLS, DRAWS, OUT, partitions, save

NAMES = ("start", "A", "B", "fixed12", "full", "nested12", "low12")
START, A, B, FIXED12, FULL = range(5)
COST = np.array([len(COLS[name]) for name in NAMES])
LIMIT = 100.0


def features(obs, ensemble):
    """Only pass readings and three forecasts available for this particular panel."""
    assert len(obs) == len(ensemble) and ensemble.shape[1] == 3
    l, h = np.split(obs, 2, axis=1)
    return np.column_stack([l, h - l, ensemble.mean(axis=1), ensemble.std(axis=1)])


def panel_features(obs, forecasts, name, idx):
    return features(obs[idx][:, COLS[name]], forecasts[name][idx])


def fit_policy(obs, forecasts, phi, fold):
    # Calibration devices only, all four noise draws of a device stay together.
    models = {}
    flat = {k: v.reshape(-1, v.shape[-1]) for k, v in forecasts.items()}
    data = obs.reshape(-1, 64)
    truth = np.tile(phi, len(obs))
    bad = {
        k: (abs(v.mean(axis=1) - truth) > LIMIT).astype(float) for k, v in flat.items()
    }
    targets = {
        "start": np.column_stack(
            [bad["start"], bad["start"] - bad["A"], bad["start"] - bad["B"]]
        ),
        "A": bad["A"] - bad["full"],
        "B": bad["B"] - bad["full"],
    }
    for i, name in enumerate(("start", "A", "B")):
        model = ExtraTreesRegressor(
            n_estimators=128,
            min_samples_leaf=80,
            n_jobs=1,
            random_state=2210 + 10 * fold + i,
        )
        model.fit(panel_features(data, flat, name, slice(None)), targets[name])
        models[name] = model
    return models


def first_decision(model, initial, ensemble):
    return model.predict(features(initial, ensemble))


def top(score, k):
    if not 0 <= k <= len(score) or not np.isfinite(score).all():
        raise ValueError("Invalid score or budget")
    mask = np.zeros(len(score), dtype=bool)
    mask[np.argsort(-score, kind="stable")[:k]] = True
    return mask


def budget(start, n, part, whole):
    return ((start + n) * part) // whole - (start * part) // whole


def choose(scores, first, offset):
    risk, ga, gb = scores.T
    n = len(ga)
    half = budget(offset, n, 1, 2)
    nfull = budget(offset, n, 1, 25)
    best = np.maximum(ga, gb)
    branch = np.where(ga >= gb, A, B)
    actions = {name: np.full(n, j) for j, name in enumerate(NAMES)}
    for name, score in (
        ("low_phi", -first.mean(axis=1)),
        ("spread", first.std(axis=1)),
        ("risk", risk),
        ("gain", ga),
    ):
        actions[name] = np.where(top(score, half), A, START)
    actions["gain10"] = np.where(top(ga, budget(offset, n, 1, 4)), A, START)
    actions["gain14"] = np.where(top(ga, budget(offset, n, 3, 4)), A, START)
    actions["choose"] = np.where(top(best, half), branch, START)
    actions["choose_same_list"] = np.where(actions["gain"] == A, branch, START)
    actions["gain_B"] = np.where(top(gb, half), B, START)
    actions["risk_B"] = np.where(top(risk, half), B, START)
    actions["same_list_B"] = np.where(actions["gain"] == A, B, START)
    actions["choose_list_B"] = np.where(actions["choose"] != START, B, START)
    # Each additional full sweep costs six top-ups beyond the initial 16.
    candidate = np.where(top(best, half - 6 * nfull), branch, START)
    return actions, candidate, nfull


def finish(models, candidate, nfull, read):
    """The callback is asked only for the selected devices and their chosen panel."""
    scores = np.full(len(candidate), -np.inf)
    for j in (A, B):
        idx = np.flatnonzero(candidate == j)
        if len(idx):
            scores[idx] = models[NAMES[j]].predict(read(NAMES[j], idx))
    eligible = np.flatnonzero(candidate != START)
    advance = eligible[top(scores[eligible], nfull)]
    result = candidate.copy()
    result[advance] = FULL
    return result


def outcome(action, ae):
    i = np.arange(len(action))
    return ae[i, action]


def metrics(action, ae, idx):
    start = ae[idx, START] > LIMIT
    err = outcome(action, ae)[idx]
    bad = err > LIMIT
    moved = action[idx] != START
    return {
        "n": int(idx.sum()),
        "readings": int(COST[action[idx]].sum()),
        "mean_readings": round(float(COST[action[idx]].mean()), 5),
        "median": round(float(np.median(err)), 5),
        "mae": round(float(err.mean()), 5),
        "gt50": int(sum(err > 50)),
        "gt100": int(bad.sum()),
        "pct100": round(100 * float(bad.mean()), 5),
        "rescued": int(sum(start & ~bad)),
        "introduced": int(sum(~start & bad)),
        "missed": int(sum(start & ~moved)),
        "persistent": int(sum(start & moved & bad)),
        **{"n_" + panel: int(sum(action[idx] == j)) for j, panel in enumerate(NAMES)},
    }


def random_expectation(action, ae, fold):
    # Permute terminal actions within each held-out batch, analytically.
    # For deterministic nesting, a terminal reading panel defines the prediction.
    prob = np.empty_like(ae)
    for i in np.unique(fold):
        mask = fold == i
        prob[mask] = np.bincount(action[mask], minlength=len(COST)) / mask.sum()
    severe = ae > LIMIT
    return {
        "readings": int(COST[action].sum()),
        "expected_mae": float(np.sum(ae * prob) / len(ae)),
        "expected_gt50": float(np.sum((ae > 50) * prob)),
        "expected_gt100": float(np.sum(severe * prob)),
        "expected_rescued": float(np.sum((severe[:, [0]] & ~severe) * prob)),
        "expected_introduced": float(np.sum((~severe[:, [0]] & severe) * prob)),
    }


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = [[] for _ in DRAWS]
    offset = 0
    for i, (_, _, cal, test) in enumerate(partitions()):
        with np.load(CACHE / f"fold{i}.npz", allow_pickle=False) as f:
            assert np.array_equal(f["ids"], np.r_[cal, test])
            data = {name: f[name] for name in NAMES}
            obs, phi = f["obs"], f["phi"]
        nc = len(cal)
        models = fit_policy(
            obs[:, :nc], {k: v[:, :nc] for k, v in data.items()}, phi[:nc], i
        )
        for draw in range(len(DRAWS)):
            x = obs[draw, nc:]
            values = {name: data[name][draw, nc:] for name in NAMES}
            scores = first_decision(
                models["start"], x[:, COLS["start"]], values["start"]
            )
            actions, candidate, nfull = choose(scores, values["start"], offset)

            def read(name, idx, current=x, predicted=values):
                return panel_features(current, predicted, name, idx)

            actions["three"] = finish(models, candidate, nfull, read)
            preds = np.column_stack([values[name].mean(axis=1) for name in NAMES])
            # No held-out outcomes were exposed when choosing the actions.
            chunks[draw].append(
                (
                    test,
                    np.full(len(test), i),
                    phi[nc:],
                    preds,
                    scores,
                    candidate,
                    actions,
                )
            )
        offset += len(test)
        print("Replayed fold", i, flush=True)

    overall, byfold, shuffled = [], [], []
    for draw, batches in enumerate(chunks):
        ids, fold, phi, preds, scores, candidate = [
            np.concatenate([c[j] for c in batches]) for j in range(6)
        ]
        actions = {
            name: np.concatenate([c[6][name] for c in batches])
            for name in batches[0][6]
        }
        ae = abs(preds - phi[:, None])
        assert np.array_equal(np.sort(ids), np.arange(25000))
        for name, act in actions.items():
            for label, idx in (
                ("all", np.ones(len(phi), dtype=bool)),
                ("170to400", (phi >= 170) & (phi <= 400)),
            ):
                result = metrics(act, ae, idx)
                overall.append({"draw": draw, "policy": name, "group": label, **result})
            for i in range(3):
                byfold.append(
                    {
                        "draw": draw,
                        "policy": name,
                        "fold": i,
                        **metrics(act, ae, fold == i),
                    }
                )
            if name in ("gain", "gain_B", "choose", "three", "gain10", "gain14"):
                shuffled.append(
                    {"draw": draw, "policy": name, **random_expectation(act, ae, fold)}
                )
        if draw == 0:
            with (OUT / "decisions.csv").open("w", newline="", encoding="utf8") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(
                    ["device", "fold", "phi_meV"]
                    + ["pred_" + n for n in NAMES]
                    + ["risk", "gain_A", "gain_B", "three_mid"]
                    + ["action_" + key for key in actions]
                )
                for j in np.argsort(ids):
                    w.writerow(
                        [
                            f"{ids[j]:05d}",
                            fold[j],
                            f"{phi[j]:.9f}",
                            *[f"{v:.9f}" for v in preds[j]],
                            *[f"{v:.9f}" for v in scores[j]],
                            NAMES[candidate[j]],
                            *[NAMES[a[j]] for a in actions.values()],
                        ]
                    )
    save("summary.csv", overall)
    save("folds.csv", byfold)
    save("random.csv", shuffled)


if __name__ == "__main__":
    run()
