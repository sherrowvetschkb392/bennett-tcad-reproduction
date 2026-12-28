"""Separate local, two-bias responses in the released forward checkpoint."""

from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from ws2.paper import recheck as ref
from ws2.paper.inverse import PARAMETERS, convert
from ws2.design.ratio_controls import save
from ws2.design.sampling import design

NAMES = [p[1] for p in PARAMETERS]
GATE = design(None, None, "uniform")[:8]


def select(raw, lower, upper):
    margin = 0.01 * (upper - lower)
    return ((raw >= lower + margin) & (raw <= upper - margin)).all(axis=1)


def difference(predict, raw, step, j):
    delta = np.zeros(8)
    # For chi0, lower electron affinity corresponds to higher nominal barrier.
    delta[j] = step[j] * (-1 if j == 1 else 1)
    full = (predict(raw + delta) - predict(raw - delta)) * 0.5
    half = predict(raw + 0.5 * delta) - predict(raw - 0.5 * delta)
    return full, half


def share(y):
    """Fraction of squared response in the unit H-minus-L directions."""
    numer = np.square(y[:, :, 1] - y[:, :, 0]).sum(axis=1)
    denom = 2 * np.square(y).sum(axis=(1, 2))
    if np.any(denom <= 0):
        raise ValueError("Empty directional response")
    return numer / denom


def rms(y):
    return np.sqrt(np.mean(np.square(y), axis=-1))


def median(arr):
    return float(np.median(arr))


def summarize(y, half):
    delta = y[:, :, 1] - y[:, :, 0]
    change = rms(delta - (half[:, :, 1] - half[:, :, 0]))
    return {
        "rms_low": median(rms(y[:, :, 0])),
        "rms_high": median(rms(y[:, :, 1])),
        "rms_ratio": median(rms(delta)),
        "rms_halfstep_drift": median(change),
        "contrast_fraction": median(share(y)),
        "half_fraction": median(share(half)),
        "share_p25": float(np.quantile(share(y), 0.25)),
        "share_p75": float(np.quantile(share(y), 0.75)),
    }


def run():
    ref.check_archive()
    with ZipFile(ref.ARCHIVE) as z:
        root = z.namelist()[0]
        curves, raw, keys = ref.read_dataset(z, root)
        weights = ref.read_weights(z, root, "NN_forward_well_trained")
    assert keys == [p[0] for p in PARAMETERS]
    pool = raw[: -ref.TEST_N]
    lo, hi = pool.min(0), pool.max(0)
    step = 0.01 * (hi - lo)
    parameters = raw[-ref.TEST_N :]
    keep = select(parameters, lo, hi)
    where = parameters[keep]
    print("Included", keep.sum(), flush=True)
    phi = convert(where)[:, 1] + 10
    # Keep the checkpoint's original normalization; guard support separately.
    p0, p1 = raw.min(0), raw.max(0)
    c0, c1 = curves.min((0, 1)), curves.max((0, 1))

    def predict(x):
        if np.any((x < lo) | (x > hi)):
            raise ValueError("Outside training range")
        scaled = 2 * (x - p0) / (p1 - p0) - 1
        out = ref.forward(scaled, weights).astype(float)
        current = (out + 1) * 0.5 * (c1 - c0) + c0
        return current[:, GATE, 1::2]

    truth = curves[-ref.TEST_N :][keep][:, GATE, 1::2]
    residual = predict(where) - truth
    groups = {
        "all": np.ones(len(phi), bool),
        "below170": phi < 170,
        "170to400": (phi >= 170) & (phi <= 400),
        "above400": phi > 400,
    }
    sections = {"all": slice(None), "first4": slice(4), "last4": slice(4, None)}
    per_device = [
        {"device": f"TEST_{25000 + i}", "phi_meV": float(v), "included": int(included)}
        for i, (v, included) in enumerate(zip(convert(parameters)[:, 1] + 10, keep))
    ]
    positions = np.flatnonzero(keep)
    segments, gates, errors = [], [], []
    for group, mask in groups.items():
        e = residual[mask]
        for tag, s in sections.items():
            r = e[:, s]
            errors.append(
                {
                    "group": group,
                    "segment": tag,
                    "n": int(mask.sum()),
                    "med_rms_low": median(rms(r[:, :, 0])),
                    "med_rms_high": median(rms(r[:, :, 1])),
                    "med_rms_ratio": median(rms(r[:, :, 1] - r[:, :, 0])),
                }
            )
    for j, name in enumerate(NAMES):
        full, half = difference(predict, where, step, j)
        assert np.isfinite([full, half]).all()
        for group, mask in groups.items():
            info = {
                "parameter": name,
                "step": float(step[j] * abs(PARAMETERS[j][3])),
                "unit": PARAMETERS[j][2],
                "group": group,
                "n": int(mask.sum()),
            }
            for tag, s in sections.items():
                y = full[mask][:, s]
                segments.append(
                    {**info, "segment": tag, **summarize(y, half[mask][:, s])}
                )
            for k, g in enumerate(GATE):
                y = full[mask, k]
                d = y[:, 1] - y[:, 0]
                h = half[mask, k]
                gates.append(
                    {
                        **info,
                        "Vgs": round(float(ref.V[g]), 1),
                        "abs_low": median(abs(y[:, 0])),
                        "abs_high": median(abs(y[:, 1])),
                        "abs_ratio": median(abs(d)),
                        "half_abs_ratio": median(abs(h[:, 1] - h[:, 0])),
                        "ratio_positive_fraction": float(np.mean(d > 0)),
                    }
                )
        d = full[:, :, 1] - full[:, :, 0]
        for pos, f, v in zip(positions, share(full), rms(d)):
            per_device[pos][name + "_fraction"] = float(f)
            per_device[pos][name + "_rms"] = float(v)
        print(
            name,
            "fraction",
            round(median(share(full)), 5),
            "ratio RMS",
            median(rms(d)),
            flush=True,
        )
    for item in per_device:
        for name in NAMES:
            for suffix in ("_fraction", "_rms"):
                item.setdefault(name + suffix, "")
    save("response_segments.csv", segments)
    save("response_gates.csv", gates)
    save("response_devices.csv", per_device)
    save("forward_residuals.csv", errors)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
