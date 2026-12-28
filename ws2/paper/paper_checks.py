"""Compare a fixed inverse run to printed Figure S4 and S5 summaries."""

import csv
import json

import numpy as np

from ws2.paper.inverse import PARAMETERS
from ws2.paper.recheck import OUT, TEST_N

# https://arxiv.org/pdf/2507.05134v2#page=31
# Visual transcription. The *signed* error standard deviation uses ddof=0
# in demo/test_inverse/test_inverse_1_param-extract.py.
S4 = {
    "mobility": (0.875, 1.882),
    "schottky_barrier": (18.396, 47.144),
    "effective_dos": (0.124, 0.195),
    "donor_peak": (0.303, 0.486),
    "donor_mid": (26.788, 40.768),
    "donor_width": (36.816, 46.962),
    "acceptor_tail_peak": (0.525, 0.773),
    "acceptor_tail_width": (41.657, 58.026),
}


def parameter_check(errors, path):
    """Preserve full precision in the CSV. Match only at the precision printed."""
    if errors.shape != (TEST_N, 8) or not np.isfinite(errors).all():
        raise ValueError("Expected all eight finite errors on the full test set")
    matches = 0
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "parameter",
                "unit",
                "paper_medae",
                "observed_medae",
                "paper_std",
                "observed_std",
                "matches_at_3dp",
            ]
        )
        for (_, key, unit, *_), err in zip(PARAMETERS, errors.T):
            med, sd = np.median(np.abs(err)), np.std(err, ddof=0)
            pmed, psd = S4[key]
            same = int(round(float(med), 3) == pmed) + int(round(float(sd), 3) == psd)
            matches += same
            writer.writerow([key, unit, pmed, med, psd, sd, same])
    peak, width = errors[:, -2:].T
    return {
        "s4_matches_of_16": matches,
        "s5_opposite_signs": int((peak * width < 0).sum()),
        "s5_count": len(peak),
        "s5_reported_percent": 77,
        "s5_pearson_diagnostic": float(np.corrcoef(peak, width)[0, 1]),
    }


def main():
    with (OUT / "inverse_scores.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["device"] for r in rows] != [f"TEST_{i}" for i in range(25000, 26000)]:
        raise ValueError("Unexpected device IDs")
    errors = np.array(
        [[float(row["error_" + p[1]]) for p in PARAMETERS] for row in rows]
    )
    check = parameter_check(errors, OUT / "s4_released.csv")
    check["source"] = "NN_inverse.keras"
    out = json.dumps(check, indent=2, allow_nan=False)
    (OUT / "s4_s5_released.json").write_text(out + "\n", encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
