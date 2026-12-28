"""Matched-panel diagnostics of the 5F barrier-error reversal."""

import csv
from collections import defaultdict

import numpy as np

from ws2.measurement.adaptive_fit import DRAWS, GATES
from ws2.replay.adaptive_meter import estimate_features
from ws2.measurement.interval_params import associations
from ws2.measurement.readout import (
    FIRST,
    LOG_F,
    PANEL,
    SEVERE,
    Condition,
    F,
    observe,
    predict,
    raw_parameters,
    ref,
    sources,
)
from ws2.measurement.readout import OUT as READOUT
from ws2.replay.readout_meter import load_pair
from ws2.measurement.readout_recovery import flags
from ws2.design.sampling import stats

OUT = ref.OUT / "interval"
LIMIT = np.log10(5 * F)
KEYS = ("direct", "only_L", "refit", "f_same", "restore_L", "restore_R")
GATE_IDS = GATES["B"]


def save(filename, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / filename).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def features(obs):
    low, high = np.split(obs, 2, axis=1)
    return low, high - low


def evaluate(hi, lo, up, fold, models):
    """Compare feature interventions on the very same selected channels."""
    pred = {k: np.empty(len(up)) for k in KEYS}
    undone = np.empty((len(up), len(GATE_IDS)))
    for i, (old, new) in enumerate(models):
        for name, mask, cols in (
            ("start", (fold == i) & ~up, FIRST),
            ("B", (fold == i) & up, np.arange(len(PANEL))),
        ):
            if not mask.any():
                continue
            l5, r5 = features(hi[np.ix_(mask, cols)])
            l1, r1 = features(lo[np.ix_(mask, cols)])
            filled = np.where(l5 == LIMIT, LOG_F, l5)
            for k, model, low, ratio in [
                ("direct", old, l5, r5),
                ("only_L", old, filled, r5),
                ("refit", new, l5, r5),
                ("f_same", old, l1, r1),
                ("restore_L", old, l1, r5),
                ("restore_R", old, l5, r1),
            ]:
                z = np.column_stack((low, ratio))
                pred[k][mask] = estimate_features(model, name, z).mean(1)
            undone[mask] = pred["only_L"][mask, None]
            for j, pos in enumerate(cols[: l5.shape[1]]):
                hit = l5[:, j] == LIMIT
                if not hit.any():
                    continue
                modified = filled[hit].copy()
                modified[:, j] = l5[hit, j]
                z = np.column_stack((modified, r5[hit]))
                undone[np.flatnonzero(mask)[hit], pos] = estimate_features(
                    old, name, z
                ).mean(1)
    return pred, undone


def segments(phi):
    mid = (phi >= 170) & (phi <= 400)
    masks = {
        "all": np.ones(len(phi), bool),
        "low": phi < 170,
        "mid": mid,
        "high": phi > 400,
        "160to390": (phi >= 160) & (phi <= 390),
        "180to410": (phi >= 180) & (phi <= 410),
    }
    for a, b in [(170, 200), (200, 250), (250, 300), (300, 350), (350, 400)]:
        masks[f"{a}to{b}"] = mid & (phi >= a) & ((phi < b) if b < 400 else (phi <= b))
    return masks


def summary(pred, phi):
    e = pred - phi
    return {
        **stats(pred, phi),
        "bias": round(float(e.mean()), 5),
        "under100": int(np.sum(e < -SEVERE)),
        "over100": int(np.sum(e > SEVERE)),
        **{f"gt{k}": int(np.sum(abs(e) > k)) for k in (75, 125, 150)},
    }


def transition(base, method, same, phi):
    prior = abs(base - phi) > SEVERE
    now = abs(method - phi) > SEVERE
    at_f = abs(same - phi) > SEVERE
    new = now & ~prior
    return {
        "before": int(prior.sum()),
        "after": int(now.sum()),
        "corrected": int((prior & ~now).sum()),
        "new": int(new.sum()),
        "both": int((prior & now).sum()),
        "new_under": int((new & (method < phi)).sum()),
        "new_also_bad_F": int((new & at_f).sum()),
        "new_base_bias": round(float((base - phi)[new].mean()), 5) if new.any() else "",
        "new_mean_shift": round(float((method - base)[new].mean()), 5)
        if new.any()
        else "",
    }


def gate_rows(draw, phi, up, hi, pred, undone):
    mid = segments(phi)["mid"]
    acquired = np.zeros((len(phi), 8), bool)
    acquired[:, FIRST[:4]] = True
    acquired[up] = True
    low, high = np.split(hi, 2, axis=1)
    new = (
        mid
        & (abs(pred["direct"] - phi) <= SEVERE)
        & (abs(pred["only_L"] - phi) > SEVERE)
    )
    bad = mid & (abs(pred["only_L"] - phi) > SEVERE)
    for pos, gate in enumerate(GATE_IDS):
        hit = mid & acquired[:, pos] & (low[:, pos] == LIMIT)
        single = hit & (high[:, pos] > LIMIT)
        other = mid & (abs(undone[:, pos] - phi) > SEVERE)
        yield {
            "draw": draw,
            "gate": gate,
            "Vgs": round(float(ref.V[gate]), 1),
            "low_limit": int(hit.sum()),
            "only_low_limit": int(single.sum()),
            "new_hits": int((new & hit).sum()),
            "new_single": int((new & single).sum()),
            "new_back_in_range": int((new & ~other).sum()),
            "corrected": int((bad & ~other).sum()),
            "introduced": int((~bad & other).sum()),
            "mid_gt100_after_undo": int(other.sum()),
            "low_gt100_after_undo": int(
                ((phi < 170) & (abs(undone[:, pos] - phi) > SEVERE)).sum()
            ),
        }


def shift_control(draw, phi, up, hi, pred):
    """Post-hoc negative control: translate predictions without changing inputs."""
    selected = up & flags(hi, up, LIMIT)["one_sided"]
    groups = segments(phi)
    for tag in ("low", "mid", "high"):
        mask = selected & groups[tag]
        if not mask.any():
            continue
        base = pred["direct"][mask]
        for offset in (0, -10, -20, -30, -40):
            yield {
                "draw": draw,
                "group": tag,
                "offset": offset,
                **summary(base + offset, phi[mask]),
            }


def summarize_draw(tables, draw, phi, up, hi, pred, undone):
    groups = segments(phi)
    hits = flags(hi, up, LIMIT)
    mid = groups["mid"]
    groups.update({f"mid_{k}": mid & v for k, v in hits.items()})
    groups.update({"mid_8": mid & ~up, "mid_16": mid & up})
    for name, mask in groups.items():
        if not mask.any():
            continue
        common = {"draw": draw, "group": name, "n": int(mask.sum())}
        for k, y in pred.items():
            tables["summary"].append(
                {**common, "method": k, **summary(y[mask], phi[mask])}
            )
        for base in ("direct", "f_same"):
            for key in ("direct", "only_L", "refit", "f_same"):
                if key == base:
                    continue
                tables["changes"].append(
                    {
                        **common,
                        "base": base,
                        "method": key,
                        **transition(
                            pred[base][mask],
                            pred[key][mask],
                            pred["f_same"][mask],
                            phi[mask],
                        ),
                    }
                )
    tables["gates"].extend(gate_rows(draw, phi, up, hi, pred, undone))


def devices(phi, up, up_f, fold, hi, pred):
    hit = flags(hi, up, LIMIT)
    for i in range(len(phi)):
        yield {
            "id": f"{i:05d}",
            "fold": int(fold[i]),
            "phi": float(phi[i]),
            "readings_5F": 16 if up[i] else 8,
            "readings_F": 16 if up_f[i] else 8,
            "pattern": next(k for k, v in hit.items() if v[i]),
            **{k: round(float(p[i]), 8) for k, p in pred.items()},
        }


def check_previous(draw, pred, phi, up):
    with (READOUT / "recovery.csv").open(encoding="utf-8") as f:
        old = {
            r["method"]: r
            for r in csv.DictReader(f)
            if r["case"] == "floor_5" and int(r["draw"]) == draw and r["group"] == "all"
        }
    for k in ("direct", "refit", "only_L"):
        assert int(old[k]["readings"]) == 8 * (len(up) + up.sum())
        for metric, value in stats(pred[k], phi).items():
            assert float(old[k][metric]) == value


def run():
    logs, params = raw_parameters()
    phi = params[:, 1] + 10
    models = [load_pair(5, i) for i in range(3)]
    old = [model[0] for model in models]
    tables = defaultdict(list)
    for draw, seed in enumerate(DRAWS):
        random = sources(seed, len(phi))
        hi, _ = observe(logs, Condition("5F", floor=5), random)
        lo, _ = observe(logs, Condition("F"), random)
        b, a, up, fold = predict(hi, old)
        fb, fa, up_f, _ = predict(lo, old)
        pred, undo = evaluate(hi, lo, up, fold, models)
        np.testing.assert_allclose(
            pred["f_same"], np.where(up, fa, fb), atol=1e-9, rtol=0
        )
        np.testing.assert_allclose(
            pred["direct"], np.where(up, a, b), atol=1e-9, rtol=0
        )
        pred["f_own"] = np.where(up_f, fa, fb)
        check_previous(draw, pred, phi, up)
        summarize_draw(tables, draw, phi, up, hi, pred, undo)
        tables["parameters"].extend(
            associations(params, phi, up, pred, draw, flags(hi, up, LIMIT))
        )
        tables["shift"].extend(shift_control(draw, phi, up, hi, pred))
        if draw == 0:
            save("devices.csv", list(devices(phi, up, up_f, fold, hi, pred)))
            clean_hi = np.maximum(logs, LIMIT)
            clean, ablation = evaluate(
                clean_hi, np.maximum(logs, LOG_F), up, fold, models
            )
            summarize_draw(tables, "clean", phi, up, clean_hi, clean, ablation)
        print(f"Matched draw {draw}", flush=True)
    for key, rows in tables.items():
        save(key + ".csv", rows)


if __name__ == "__main__":
    run()
