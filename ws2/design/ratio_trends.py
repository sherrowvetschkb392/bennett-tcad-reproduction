"""Post-hoc linear trends across existing TCAD devices, no surrogate calls."""

from zipfile import ZipFile

import numpy as np

from ws2.paper import recheck as ref
from ws2.paper.inverse import PARAMETERS, convert
from ws2.design.ratio_controls import save
from ws2.design.ratio_response import GATE, NAMES
from ws2.design.sampling import N


def fit_trends(z, y):
    """Per-column OLS with an intercept and HC3 standard errors."""
    x = np.column_stack((np.ones(len(z)), z - z.mean(axis=0)))
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("Singular design")
    a = np.linalg.solve(x.T @ x, x.T)
    b = a @ y
    leverage = (x * a.T).sum(1)
    adjusted = (y - x @ b) / (1 - leverage[:, None])
    se = np.sqrt((a**2) @ (adjusted**2))
    return b[1:], se[1:]


def run():
    ref.check_archive()
    with ZipFile(ref.ARCHIVE) as archive:
        curves, raw, keys = ref.read_dataset(archive, archive.namelist()[0])
    assert keys == [p[0] for p in PARAMETERS]
    p = convert(raw[:N])
    p[:, 1] += 10
    phi = p[:, 1]
    z = (p - p.min(axis=0)) / (0.01 * np.ptp(p, axis=0))
    groups = {
        "all": np.ones(N, bool),
        "below170": phi < 170,
        "170to400": (phi >= 170) & (phi <= 400),
        "above400": phi > 400,
    }
    logs = curves[:N, :, 1::2]
    alt = np.log10(curves[:N, :, 0::2])
    rows = []
    for interp, values in [("log_first", logs), ("linear_first", alt)]:
        d = values[:, :, 1] - values[:, :, 0]
        for group, keep in groups.items():
            b, se = fit_trends(z[keep], d[keep])
            for j, name in enumerate(NAMES):
                for k, v in enumerate(ref.V):
                    rows.append(
                        {
                            "interpolation": interp,
                            "group": group,
                            "n": int(keep.sum()),
                            "parameter": name,
                            "Vgs": round(float(v), 1),
                            "uniform_gate": int(k in GATE),
                            "slope": float(b[j, k]),
                            "hc3_se": float(se[j, k]),
                        }
                    )
    save("tcad_trends.csv", rows)


if __name__ == "__main__":
    run()
