"""NumPy replay: compare estimates using the very same acquired readings."""

import argparse

import numpy as np

from adaptive_meter import MODELS, estimate, measure

DEST = MODELS.parent / "readout"
METHODS = ("direct", "fill_F", "fill_mean", "refit", "if_hit", "average")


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
    return {
        "direct": direct,
        "fill_F": estimate(old, name, np.where(hit, new["log_F"], obs)).mean(1),
        "fill_mean": estimate(old, name, np.where(hit, fill, obs)).mean(1),
        "refit": refit,
        "if_hit": np.where(hit.any(axis=1), refit, direct),
        "average": (direct + refit) / 2,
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
    count, preds = compare(
        old, new, lambda ids: reported[np.searchsorted(columns, ids)]
    )
    print(f"Device {i:05d}, fold {fold}, {args.level}F, {count} readings")
    for k, p in preds.items():
        print(f"{k:>10}   {p:8.3f} meV   absolute error {abs(p - truth):8.3f} meV")
    print(f"TCAD reference {truth:.3f} meV")


if __name__ == "__main__":
    main()
