"""NumPy-only replay of extra paired reads for a 5F simulated device."""

import argparse

import numpy as np

from ws2.replay.adaptive_meter import estimate, initial
from ws2.replay.readout_meter import DEST, load_pair


def sensitivity(model, panel):
    """Return eight scores based solely on the sixteen readings already in hand."""
    if panel.ndim != 2 or panel.shape[1] != 16 or not np.isfinite(panel).all():
        raise ValueError("Expected 16 finite log10 currents")
    if np.any(panel < model["limit"]):
        raise ValueError("Panel contains an unreported sub-limit value")
    score = np.zeros((len(panel), 8))
    for col in range(16):
        plus = panel.copy()
        minus = panel.copy()
        plus[:, col] += 0.01
        minus[:, col] = np.maximum(panel[:, col] - 0.01, model["limit"])
        diff = (estimate(model, "B", plus) - estimate(model, "B", minus)).mean(1)
        score[:, col % 8] += (diff / 2) ** 2
    return score


def priority(model, panel):
    return np.argsort(-sensitivity(model, panel), axis=1, kind="stable")


def merge(panel, order, values):
    """Average only the queried pairs in log space. Columns ordered by bias."""
    rows = np.arange(len(panel))[:, None]
    chosen = np.hstack((order, order + 8))
    if values.shape != chosen.shape or not np.isfinite(values).all():
        raise ValueError("Expected one repeat per selected channel")
    result = panel.copy()
    result[rows, chosen] = (panel[rows, chosen] + values) / 2
    return result


def measure_again(old, new, read, reread, count=3):
    """Run the frozen upgrade policy, then choose all repeats before seeing any."""
    if count not in (1, 3):
        raise ValueError("Repeat one or three gate pairs")

    def acquire(callback, cols):
        x = np.asarray(callback(cols), dtype=float)
        if (
            x.shape != cols.shape
            or not np.isfinite(x).all()
            or (x < new["limit"]).any()
        ):
            raise ValueError("Expected reported log10 currents")
        return x

    first = acquire(read, old["initial"])
    _, _, up = initial(old, first[None, :])
    if not up[0]:
        y = float(estimate(new, "start", first[None, :]).mean())
        return 8, y, y
    extra = acquire(read, old["extra"])
    order = np.argsort(np.r_[old["initial"], old["extra"]])
    panel = np.r_[first, extra][order][None, :]
    before = float(estimate(new, "B", panel).mean())
    idx = priority(new, panel)[:, :count]
    cols = new["columns"][np.r_[idx[0], idx[0] + 8]]
    values = acquire(reread, cols)
    after = float(estimate(new, "B", merge(panel, idx, values[None, :])).mean())
    return 16 + 2 * count, before, after


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--device", type=int, required=True, choices=range(100), metavar="0-99"
    )
    p.add_argument("--count", type=int, choices=(1, 3), default=3)
    args = p.parse_args()
    with np.load(DEST / "examples.npz", allow_pickle=False) as f:
        columns = f["columns"]
        first = f["level_5"][args.device]
        truth = f["truth"][args.device]
        fold = f["fold"][args.device]
    with np.load(DEST / "repeat.npz", allow_pickle=False) as f:
        repeat = f["independent"][args.device]
        np.testing.assert_array_equal(columns, f["columns"])
    old, new = load_pair(5, fold)

    def read(ids):
        return first[np.searchsorted(columns, ids)]

    def reread(ids):
        print(
            "Repeated Vgs (V) at both biases", (-5.9 + 1.8 * ids[: args.count]).round(1)
        )
        return repeat[np.searchsorted(columns, ids)]

    n, a, b = measure_again(old, new, read, reread, args.count)
    print(f"Device {args.device:05d}, {n} readings, 5F, independent repeat")
    print(f"Estimates {a:.3f} -> {b:.3f} meV, TCAD reference {truth:.3f} meV")
    print(f"Absolute error {abs(a - truth):.3f} -> {abs(b - truth):.3f} meV")


if __name__ == "__main__":
    main()
