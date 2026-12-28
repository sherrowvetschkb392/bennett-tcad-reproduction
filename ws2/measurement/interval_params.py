"""Post-hoc parameter ranks for newly severe errors in the 170-400 meV group."""

import numpy as np

from ws2.paper.inverse import PARAMETERS
from ws2.measurement.readout import SEVERE

OTHER = [j for j, p in enumerate(PARAMETERS) if p[0] != "chi0"]


def _ranks(cases, controls):
    """Per case and parameter, percentage of controls below it, ties worth half."""
    if not len(controls):
        return cases[:0]
    delta = cases[:, None, :] - controls[None, :, :]
    return 100 * ((delta > 0) + 0.5 * (delta == 0)).mean(axis=1)


def _rows(draw, method, match, stratum, new, controls, ranks):
    for j, col in enumerate(OTHER):
        x = ranks[:, j]
        yield {
            "draw": draw,
            "method": method,
            "match": match,
            "stratum": stratum,
            "parameter": PARAMETERS[col][0],
            "new": new,
            "matched_new": len(x),
            "unmatched_new": new - len(x),
            "controls": controls,
            "mean_percentile": round(float(x.mean()), 5) if len(x) else None,
            "median_percentile": round(float(np.median(x)), 5) if len(x) else None,
        }


def associations(params, phi, up, preds, draw, hit_groups=None):
    """Compare new failures with devices passing both direct and revised estimates.

    Strata use 10 meV bins (400 included in the last bin), reading count and
    optionally the observed hit pattern. Only strata with cases are reported.
    Each matched case has equal weight in "all", regardless of control count.
    """
    x = params[:, OTHER]
    eligible = (phi >= 170) & (phi <= 400) & (abs(preds["direct"] - phi) <= SEVERE)
    bins = np.minimum(phi // 10, 39).astype(int) * 10
    readings = np.where(up, 16, 8)
    schemes = {"phi_up": {"": np.ones(len(phi), bool)}}
    if hit_groups is not None:
        if not np.all(np.sum(list(hit_groups.values()), axis=0) == 1):
            raise ValueError("Hit groups must partition devices")
        schemes["phi_up_hit"] = hit_groups

    rows = []
    for method in ("only_L", "refit"):
        bad = abs(preds[method] - phi) > SEVERE
        cases = eligible & bad
        for match, groups in schemes.items():
            ranks, controls = [x[:0]], 0
            for hit, mask in groups.items():
                idx = cases & mask
                for lo, n in sorted(set(zip(bins[idx], readings[idx]))):
                    cell = eligible & mask & (bins == lo) & (readings == n)
                    a, b = x[cell & bad], x[cell & ~bad]
                    q = _ranks(a, b)
                    key = f"{lo}/{n}" + (f"/{hit}" if hit else "")
                    rows.extend(_rows(draw, method, match, key, len(a), len(b), q))
                    ranks.append(q)
                    controls += len(b)
            rows.extend(
                _rows(
                    draw,
                    method,
                    match,
                    "all",
                    int(cases.sum()),
                    controls,
                    np.vstack(ranks),
                )
            )
    return rows
