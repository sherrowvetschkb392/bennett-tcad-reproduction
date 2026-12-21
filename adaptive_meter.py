"""NumPy-only replay of a WS2 stop-or-top-up policy on one simulated device."""

import argparse
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models" / "adaptive"


def estimate(model, name, logs):
    low, high = np.split(logs, 2, axis=1)
    z = np.column_stack((low, high - low))
    return estimate_features(model, name, z)


def estimate_features(model, name, z):
    """Evaluate an already encoded [log I_low, log(I_high/I_low)] matrix."""
    z = (z - model[name + "_center"]) / model[name + "_scale"]
    hidden = np.maximum(0, z @ model[name + "_W0"] + model[name + "_b0"])
    hidden = np.maximum(0, hidden @ model[name + "_W1"] + model[name + "_b1"])
    pred = hidden @ model[name + "_W2"] + model[name + "_b2"]
    return pred[:, :, 0].T * 250 + 260


def gains(model, X):
    # Scikit-learn's trees evaluate float32 features against double thresholds.
    x = X.astype(np.float32)
    feature = model["feature"]
    left, right = model["left"], model["right"]
    total = np.zeros(len(x))
    for root in model["roots"]:
        node = np.full(len(x), root)
        while True:
            idx = np.flatnonzero(feature[node] >= 0)
            if not len(idx):
                break
            t = node[idx]
            node[idx] = np.where(
                x[idx, feature[t]] <= model["cuts"][t], left[t], right[t]
            )
        total += model["gain"][node]
    return total / len(model["roots"])


def initial(model, logs):
    """Accept only the eight initial log10 currents; return prediction and decision."""
    if logs.ndim != 2 or logs.shape[1] != 8 or not np.isfinite(logs).all():
        raise ValueError("Expected finite initial readings in shape (n,8)")
    votes = estimate(model, "start", logs)
    l, h = np.split(logs, 2, axis=1)
    info = np.column_stack((l, h - l, votes.mean(axis=1), votes.std(axis=1)))
    score = gains(model, info)
    return votes.mean(axis=1), score, score >= float(model["threshold"])


def measure(model, read):
    """read(ids) must return paired log10 currents for the requested column IDs."""
    cols = model["initial"]
    logs = np.asarray(read(cols), dtype=float)
    if logs.shape != (8,):
        raise ValueError("Expected 8 initial log currents")
    p, s, upgrade = initial(model, logs[None, :])
    result = {
        "initial_meV": float(p[0]),
        "gain_score": float(s[0]),
        "threshold": float(model["threshold"]),
        "readings": 8,
        "final_meV": float(p[0]),
    }
    if upgrade[0]:
        extra = model["extra"]
        more = np.asarray(read(extra), dtype=float)
        if more.shape != (8,) or not np.isfinite(more).all():
            raise ValueError("Expected 8 additional log currents")
        combined = np.r_[logs, more][np.argsort(np.r_[cols, extra])]
        result.update(
            readings=16, final_meV=float(estimate(model, "B", combined[None, :]).mean())
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    args = parser.parse_args()
    if args.device < 0 or args.device >= 100:
        parser.error("Choose an archived simulation example numbered 0 through 99")
    with np.load(MODELS / "examples.npz", allow_pickle=False) as f:
        fold = int(f["fold"][args.device])
        readings = f["readings"][args.device]
        ids = f["columns"]
        truth = f["truth"][args.device]
    with np.load(MODELS / f"meter_{fold}.npz", allow_pickle=False) as f:
        model = dict(f)

    def read(cols):
        print(
            "Vgs at both drain biases:", np.linspace(-5.9, 49.9, 32)[cols[:4]].round(1)
        )
        positions = np.searchsorted(ids, cols)
        assert np.array_equal(ids[positions], cols)
        return readings[positions]

    print("Device", f"{args.device:05d}", "held-out fold", fold)
    for key, value in measure(model, read).items():
        print(key, round(value, 6))
    print("TCAD reference after decision (meV)", round(float(truth), 6))


if __name__ == "__main__":
    main()
