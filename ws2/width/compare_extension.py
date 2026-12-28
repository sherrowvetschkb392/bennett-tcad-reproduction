"""Post-hoc continuation at fixed width, followed by the same width screen."""

import argparse
import csv
import json

import numpy as np

from ws2.width.compare_width import audit_design, reference_barriers, summarize
from ws2.paper.score_inverse import DEST, EXTENDED, NARROW, read_predictions
from ws2.paper.sensitivity import THRESHOLD


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf8"))


def record_local():
    from ws2.width import width_validation as dev
    from ws2.paper.recheck import BASE

    model = BASE / ".models"
    control = model / "inverse-w176-control-500-19700101"
    extended = model / "inverse-w176-extended-500-19700101"
    record = read(control, "report.json")
    parent = read(NARROW, "augmented/training.json")
    if record["continuation"]["max_extra"] != 0 or record["epochs"]["pretraining"]:
        raise ValueError("The control performed extra updates")
    if (
        record["continuation"]["parent_checkpoint_sha256"]
        != read(NARROW, "synthetic/summary.json")["pretraining_sha256"]
    ):
        raise ValueError("The control restarted from a different checkpoint")
    estimates = np.load(control / "estimates.npy", allow_pickle=False)
    np.testing.assert_array_equal(estimates, read_predictions(NARROW / "augmented"))
    old = (NARROW / "augmented/epochs.csv").read_text(encoding="utf8").splitlines()
    old_ft = [s for s in old if s.startswith("finetuning,")]
    new_ft = (control / "epochs.csv").read_text(encoding="utf8").splitlines()[1:]
    if (
        old_ft != new_ft
        or record["epochs"]["finetuning"] != parent["epochs"]["finetuning"]
    ):
        raise ValueError("Repeat fine-tuning differs from the original")
    result = {
        "parent_checkpoint_sha256": record["continuation"]["parent_checkpoint_sha256"],
        "control_additional_epochs": 0,
        "control_finetuning": record["epochs"]["finetuning"],
        "identical_finetuning_log_rows": len(old_ft),
        "identical_normalized_predictions": int(estimates.size),
        "narrow_extended_dev": list(
            dev.audit(176, dev.read_dev(), *dev.training_forward(), run=extended)
        ),
    }
    (EXTENDED / "restart_check.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def audit():
    audit_design()
    previous, current = [
        read(root, "augmented/training.json") for root in (NARROW, EXTENDED)
    ]
    for key in (
        "hidden_width",
        "parameters",
        "initial_inverse_sha256",
        "fixed_forward_sha256",
        "seed",
        "forward_tag",
        "synthetic_parameters_sha256",
        "synthetic_count",
        "settings",
        "tensorflow",
        "keras",
        "numpy",
        "intraop_threads",
    ):
        if previous[key] != current[key]:
            raise ValueError(f"Parent mismatch: {key}")
    extra = current["continuation"]
    parent = read(NARROW, "synthetic/summary.json")["pretraining_sha256"]
    if extra["parent_checkpoint_sha256"] != parent:
        raise ValueError("This run continued a different pretraining checkpoint")
    if (
        read(EXTENDED, "synthetic/summary.json")["pretraining_sha256"]
        != read(EXTENDED, "augmented/summary.json")["pretraining_sha256"]
    ):
        raise ValueError("The extended snapshots come from different runs")
    if (
        current["smoke_test_only"]
        or not current["forward_checkpoint_verified"]
        or previous["epochs"]["pretraining"] != [50, 50]
        or len(current["epochs"]["pretraining"]) != 1
        or not 0 < current["epochs"]["pretraining"][0] <= 50
        or len(current["epochs"]["finetuning"]) != 3
    ):
        raise ValueError("Incomplete continuation")
    return extra


def contrasts(reference, masks, label):
    for stage in ("synthetic", "augmented"):
        for row in summarize(stage, masks, reference=reference, candidate=EXTENDED):
            # The core contrast uses historical column names for the two arms.
            row["baseline"] = label
            row["baseline_value"] = row.pop("w2048")
            row["extended_value"] = row.pop("w176")
            row["n_extended_better"] = row.pop("n_narrow_better")
            if reference == NARROW:
                row["passes"] = ""
            yield row


def main():
    info = audit()
    low = reference_barriers() < THRESHOLD
    masks = {"all": np.ones_like(low), "below_2kBT": low, "rest": ~low}
    rows = [
        *contrasts(NARROW, masks, "w176_original"),
        *contrasts(DEST, masks, "w2048"),
    ]
    with (EXTENDED / "comparisons.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    criteria = {r["metric"]: r["passes"] for r in rows if r["passes"] != ""}
    if len(criteria) != 9:
        raise ValueError("Incomplete comparison")
    result = {
        "post_hoc": True,
        "selected_total_epochs": info["selected_total_epochs"],
        "same_screen_vs_w2048": criteria,
        "passes_all": all(criteria.values()),
    }
    out = json.dumps(result, indent=2, allow_nan=False)
    (EXTENDED / "summary.json").write_text(out + "\n", encoding="utf8")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--record",
        action="store_true",
        help="Audit new checkpoints and the restart control",
    )
    if parser.parse_args().record:
        record_local()
    main()
