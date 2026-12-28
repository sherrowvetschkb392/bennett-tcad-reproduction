"""Frozen WS2 policy under changes in acquisition order and current reporting."""

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np

from ws2.paper import recheck as ref
from ws2.measurement.adaptive_fit import COLS, DRAWS, partitions
from ws2.replay.adaptive_meter import MODELS, estimate, initial
from ws2.paper.inverse import PARAMETERS, convert
from ws2.design.sampling import N, stats

OUT = ref.OUT / "readout"
F = ref.FLOOR
LOG_F = np.log10(F)
PANEL = COLS["B"]
FIRST = np.searchsorted(PANEL, COLS["start"])
MORE = np.setdiff1d(np.arange(16), FIRST)
SEVERE = 100


@dataclass(frozen=True)
class Condition:
    name: str
    kind: str = "iid"
    paired: bool = False
    delay: int = 0
    additive: float = 0
    floor: float = 1


CASES = [
    Condition("previous", "previous"),
    Condition("zero", "zero"),
    Condition("iid"),
    Condition("common", "common"),
]
CASES += [
    Condition(f"{label}_d{delay}", "ar", paired, delay)
    for delay in (0, 1, 4)
    for paired, label in ((False, "block"), (True, "pair"))
]
CASES += [Condition(f"add_{a:g}", additive=a) for a in (0.1, 0.5, 1.0)]
CASES += [Condition(f"floor_{k}", floor=k) for k in (2, 5)]
CASES += [
    Condition(f"mixed_{label}", "ar", paired, 1, 0.5)
    for paired, label in ((False, "block"), (True, "pair"))
]


def save(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def raw_parameters():
    ref.check_archive()
    with ZipFile(ref.ARCHIVE) as z:
        curves, raw, keys = ref.read_dataset(z, z.namelist()[0], log_floor=1e-300)
    assert keys == [p[0] for p in PARAMETERS]
    logs = np.column_stack([curves[:N, :, 1], curves[:N, :, 3]])[:, PANEL]
    if logs.min() <= -300:
        raise ValueError("Unexpected zero-current endpoint")
    return logs, convert(raw[:N])


def raw_panel():
    logs, params = raw_parameters()
    return logs, params[:, 1] + 10


def order(paired):
    if not paired:
        return np.r_[FIRST, MORE[4:], MORE[:4]]
    # Keep the last bias of one pair for the first read of the next pair.
    seq = []
    for part in (FIRST, MORE):
        for k in range(4):
            ij = [part[k], part[k + 4]]
            seq.extend(ij if k % 2 == 0 else ij[::-1])
    return np.array(seq)


def switches(seq):
    return np.r_[0, np.diff((PANEL[seq] >= 32).astype(int)) != 0].astype(int)


def sources(seed, n):
    # Exact channel-to-seed mapping used by the archived individual policy.
    iid = np.random.default_rng(seed).normal(0, 0.01, (n, 64))[:, PANEL]
    rng = np.random.default_rng([421, seed])
    return iid, rng.normal(size=(n, 16)), rng.normal(size=(n, 16))


def drift(innov, paired, delay):
    seq = order(paired)
    transitions = switches(seq)
    out = np.empty_like(innov)
    out[:, seq[0]] = innov[:, 0]
    for j in range(1, len(seq)):
        rho = 0.9 ** (1 + delay * transitions[j])
        out[:, seq[j]] = rho * out[:, seq[j - 1]] + np.sqrt(1 - rho**2) * innov[:, j]
    return out


def observe(logs, case, random):
    iid, innov, offset = random
    if case.kind == "previous":
        return np.maximum(logs, LOG_F) + iid, np.zeros_like(logs, bool)
    if case.kind == "zero":
        return np.maximum(logs, LOG_F), np.zeros_like(logs, bool)
    if case.kind == "iid":
        error = iid
    elif case.kind == "common":
        error = 0.01 * innov[:, :1]
    elif case.kind == "ar":
        error = np.sqrt(0.2) * iid + 0.01 * np.sqrt(0.8) * drift(
            innov, case.paired, case.delay
        )
    else:
        raise ValueError(case)
    if case.additive == 0:
        return np.maximum(logs + error, np.log10(case.floor * F)), np.zeros_like(
            logs, bool
        )
    amp = 10 ** (logs + error) + F * case.additive * offset
    return np.log10(np.maximum(amp, case.floor * F)), amp <= 0


def load_models():
    models = []
    for i in range(3):
        with np.load(MODELS / f"meter_{i}.npz", allow_pickle=False) as f:
            models.append(dict(f))
        assert np.array_equal(models[-1]["initial"], PANEL[FIRST])
        assert np.array_equal(models[-1]["extra"], PANEL[MORE])
    return models


def predict(obs, models):
    before = np.empty(len(obs))
    after = np.empty(len(obs))
    upgrade = np.zeros(len(obs), bool)
    fold = np.empty(len(obs), int)
    for i, (_, _, _, test) in enumerate(partitions()):
        fold[test] = i
        before[test], _, upgrade[test] = initial(models[i], obs[test][:, FIRST])
        # Compute the full-panel counterfactual only after stop decisions.
        after[test] = estimate(models[i], "B", obs[test]).mean(1)
    return before, after, upgrade, fold


def diagnostics(phi, before, after, upgrade, fold, group):
    old = abs(before - phi) > SEVERE
    new = abs(after - phi) > SEVERE
    q = np.array([upgrade[fold == i].mean() for i in range(3)])[fold]
    return {
        "rescued": int(sum(group & upgrade & old & ~new)),
        "introduced": int(sum(group & upgrade & ~old & new)),
        "missed": int(sum(group & ~upgrade & old)),
        "persistent": int(sum(group & upgrade & old & new)),
        "random_expected_gt100": float(np.sum(((1 - q) * old + q * new)[group])),
    }


def summarize(case, draw, logs, phi, obs, negative, models):
    before, after, up, fold = predict(obs, models)
    final = np.where(up, after, before)
    seq = order(case.paired)
    change = switches(seq)
    hit = (logs[:, FIRST] <= LOG_F).any(axis=1)
    chosen = np.zeros_like(obs, bool)
    chosen[:, FIRST] = True
    chosen[up] = True
    group_rows = []
    for tag, mask in (
        ("all", np.ones(len(phi), bool)),
        ("at_floor", hit),
        ("above_floor", ~hit),
        ("170to400", (phi >= 170) & (phi <= 400)),
    ):
        n = int(mask.sum())
        m = int(up[mask].sum())
        common = {"case": case.name, "draw": draw, "group": tag}
        for policy, pred, count in (
            ("start", before, 0),
            ("adaptive", final, m),
            ("B", after, n),
        ):
            group_rows.append(
                {
                    **common,
                    "policy": policy,
                    "readings": 8 * (n + count),
                    "changes": int(n * sum(change[:8]) + count * sum(change[8:])),
                    **stats(pred[mask], phi[mask]),
                }
            )
    d = diagnostics(phi, before, after, up, fold, np.ones(len(phi), bool))
    diag = {
        "case": case.name,
        "draw": draw,
        "upgraded": int(up.sum()),
        "negative_or_zero_readings": int((chosen & negative).sum()),
        "at_limit_readings": int((chosen & (obs <= np.log10(case.floor * F))).sum()),
        **d,
    }
    if case.kind == "previous":
        with (ref.OUT / "adaptive/individual.csv").open(encoding="utf-8") as stream:
            expected = [r for r in csv.DictReader(stream) if int(r["draw"]) == draw]
        for i in range(3):
            mask = fold == i
            (r,) = [r for r in expected if int(r["fold"]) == i]
            assert sum(up[mask]) == int(r["upgraded"])
            for k, v in stats(final[mask], phi[mask]).items():
                assert float(r[k]) == v, (k, r[k], v)
    return group_rows, diag, up, abs(final - phi) > SEVERE


def replay(args):
    draw, logs, phi = args
    models = load_models()
    random = sources(DRAWS[draw], len(logs))
    rows, diag, checks = [], [], {}
    for case in CASES:
        obs, negative = observe(logs, case, random)
        metrics, d, up, bad = summarize(case, draw, logs, phi, obs, negative, models)
        rows.extend(metrics)
        diag.append(d)
        checks[case.name] = (up, bad)
    paired = []
    comparisons = [(f"block_d{j}", f"pair_d{j}") for j in (0, 1, 4)]
    comparisons.append(("mixed_block", "mixed_pair"))
    comparisons.extend(
        [
            ("iid", name)
            for name in ("add_0.1", "add_0.5", "add_1", "floor_2", "floor_5")
        ]
    )
    for base, other in comparisons:
        u, b = checks[base]
        v, c = checks[other]
        paired.append(
            {
                "draw": draw,
                "before": base,
                "after": other,
                "decision_flips": int(sum(u != v)),
                "corrected": int(sum(b & ~c)),
                "new": int(sum(c & ~b)),
                "net": int(c.sum() - b.sum()),
            }
        )
    return rows, diag, paired


def run():
    logs, phi = raw_panel()
    rows, diag, paired = [], [], []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, (a, b, c) in enumerate(
            pool.map(replay, [(i, logs, phi) for i in range(len(DRAWS))])
        ):
            rows.extend(a)
            diag.extend(b)
            paired.extend(c)
            print("Completed readout noise draw", i, flush=True)
    save("conditions.csv", rows)
    save("decisions.csv", diag)
    save("contrasts.csv", paired)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    run()
