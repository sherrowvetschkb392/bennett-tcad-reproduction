"""NumPy replay: compare estimates using the very same acquired readings."""

import argparse

import numpy as np

from ws2.replay.adaptive_meter import MODELS, estimate, estimate_features, measure

DEST = MODELS.parent / "readout"
METHODS = (
    "direct",
    "fill_F",
    "fill_mean",
    "refit",
    "if_hit",
    "average",
    "fill_pairs",
    "only_L",
    "only_R",
)


def paired_fill(obs, limit, log_f):
    low, high = np.split(obs == limit, 2, axis=1)
    both = low & high
    return np.where(np.hstack((both, both)), log_f, obs)


def feature_controls(obs, limit, log_f):
    """Hold double hits at F. On unilateral hits swap only L or only R."""
    pair = paired_fill(obs, limit, log_f)
    full = np.where(obs == limit, log_f, obs)
    l0, h0 = np.split(pair, 2, axis=1)
    l1, h1 = np.split(full, 2, axis=1)
    return {
        "only_L": np.column_stack((l1, h0 - l0)),
        "only_R": np.column_stack((l0, h1 - l1)),
    }


def load_pair(level, fold):
    with np.load(MODELS / f"meter_{fold}.npz", allow_pickle=False) as f:
        old = dict(f)
    with np.load(DEST / f"limit_{level}_{fold}.npz", allow_pickle=False) as f:
        new = dict(f)
    if not np.array_equal(new["columns"], np.sort(np.r_[old["initial"], old["extra"]])):
        raise ValueError("Incompatible panel")
    return old, new


def estimates(old, new, name, obs):
    """Use only already measured columns. All values are in log10 units."""
    if name not in ("start", "B"):
        raise ValueError(name)
    positions = (
        np.searchsorted(new["columns"], old["initial"])
        if name == "start"
        else slice(None)
    )
    fill = new["fill"][positions]
    if obs.ndim != 2 or obs.shape[1] != len(fill) or not np.isfinite(obs).all():
        raise ValueError("Invalid current panel")
    if np.any(obs < new["limit"]):
        raise ValueError("Input must already reflect the configured reporting limit")
    hit = obs == new["limit"]
    direct = estimate(old, name, obs).mean(1)
    refit = estimate(new, name, obs).mean(1)
    controls = feature_controls(obs, new["limit"], new["log_F"])
    return {
        "direct": direct,
        "fill_F": estimate(old, name, np.where(hit, new["log_F"], obs)).mean(1),
        "fill_mean": estimate(old, name, np.where(hit, fill, obs)).mean(1),
        "refit": refit,
        "if_hit": np.where(hit.any(axis=1), refit, direct),
        "average": (direct + refit) / 2,
        "fill_pairs": estimate(
            old, name, paired_fill(obs, new["limit"], new["log_F"])
        ).mean(1),
        **{key: estimate_features(old, name, z).mean(1) for key, z in controls.items()},
    }


def compare(old, new, read):
    """Use the original policy exactly once, keeping only what it requested."""
    acquired = {}

    def collect(cols):
        values = np.asarray(read(cols), dtype=float)
        if values.shape != cols.shape or np.any(values < new["limit"]):
            raise ValueError("Expected reported log10 readings")
        acquired.update(zip(cols, values))
        return values

    decision = measure(old, collect)
    name = "start" if decision["readings"] == 8 else "B"
    obs = np.array([[acquired[c] for c in sorted(acquired)]])
    preds = estimates(old, new, name, obs)
    return decision["readings"], {key: float(v[0]) for key, v in preds.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", type=int, required=True, choices=range(100), metavar="0-99"
    )
    parser.add_argument("--level", type=int, choices=(2, 5), default=5)
    args = parser.parse_args()
    with np.load(DEST / "examples.npz", allow_pickle=False) as f:
        i = args.device
        fold = int(f["fold"][i])
        reported = f[f"level_{args.level}"][i]
        columns = f["columns"]
        truth = f["truth"][i]
    old, new = load_pair(args.level, fold)

    def read(ids):
        values = reported[np.searchsorted(columns, ids)]
        low, high = np.split(values, 2)
        for gate, a, b in zip(ids[:4], low, high):
            if min(a, b) == new["limit"]:
                ratio = max(a, b) - min(a, b)
                change = 0.0 if a == b else np.log10(args.level)
                print(
                    f"Vgs {-5.9 + 1.8 * gate:5.1f} V   "
                    f"low {10 ** (a - new['log_F']):.4g}F   high {10 ** (b - new['log_F']):.4g}F   "
                    f"|log10 ratio| {ratio:.4f} -> {ratio + change:.4f} if filled to F"
                )
        return values

    count, preds = compare(old, new, read)
    print(f"Device {i:05d}, fold {fold}, {args.level}F, {count} readings")
    for k, p in preds.items():
        print(f"{k:>10}   {p:8.3f} meV   absolute error {abs(p - truth):8.3f} meV")
    print(f"TCAD reference {truth:.3f} meV")


if __name__ == "__main__":
    main()
