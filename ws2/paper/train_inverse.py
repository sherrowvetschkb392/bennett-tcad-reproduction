"""Continue the 500-device demo from its saved, locally trained forward model.

Use --smoke for a short integration test only. Its outputs are never treated
as measurements of the paper's performance.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
import numpy as np

from ws2.paper.recheck import ARCHIVE, BASE, OUT, V, forward, read_dataset, read_weights, score
from ws2.paper.train_forward import load_upstream


def fingerprint(model):
    digest = hashlib.sha256()
    for w in model.get_weights():
        digest.update(w.tobytes())
    return digest.hexdigest()


def run(te, cfg, smoke, direct=False, width=2048, extend=False, control=False):
    import tensorflow as tf
    import transistor_extract.utils_training as training

    seed = 19700101
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    tag = "upstream-500-19700101"
    saved = BASE / ".models" / tag / "final.weights.h5"
    if not saved.exists():
        raise FileNotFoundError("Run python -m ws2.paper.train_forward first.")
    variant = "direct" if direct else "augmented"
    label = "inverse-smoke" if smoke else f"inverse-{variant}-500-{seed}"
    if width != 2048:
        label = f"inverse-w{width}-{variant}-500-{seed}"
    if extend or control:
        if width != 176 or direct or smoke:
            raise ValueError("Continuation only applies to the narrow pretrained model")
        extension_tag = "control" if control else "extended"
        label = f"inverse-w176-{extension_tag}-500-{seed}"
    work = BASE / ".models" / label
    work.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE) as z:
        root = z.namelist()[0]
        x, p, _ = read_dataset(z, root)
        evaluator = read_weights(z, root, "NN_forward_well_trained")
    features = np.concatenate([x, np.gradient(x, V, axis=1)], axis=-1)
    xs, xl, xh = te.scale_X(features)
    ps, pl, ph = te.scale_Y(p)
    np.random.seed(seed)
    order = np.random.permutation(25000)[:500]
    with (OUT / tag / "split.csv").open(encoding="utf8") as f:
        split = list(csv.DictReader(f))
    np.testing.assert_array_equal(order, [int(r["device"]) for r in split])
    fwd = te.build_model_forward(8, 2, 32)
    fwd.load_weights(saved)
    # Match the demo's order of model construction before pretraining.
    te.build_model_inverse(32, 2, 4, 8)
    inv = te.build_model_inverse(32, 2, 4, 8)
    if inv.count_params() != width**2 + 396 * width + 136:
        raise ValueError("Unexpected inverse parameter count")
    initial = fingerprint(inv)
    fixed = fingerprint(fwd)
    # Verify the local forward checkpoint against its recorded held-out scores.
    ref_scores = np.loadtxt(
        OUT / tag / "test.csv", skiprows=1, delimiter=",", usecols=1
    )
    reconstructed = fwd.predict(ps[25000:], batch_size=128, verbose=0).astype(float)
    reconstructed = (reconstructed + 1) * 0.5 * (np.array(xh[:4]) - xl[:4]) + xl[:4]
    np.testing.assert_allclose(
        score(x[25000:], reconstructed)[0], ref_scores, rtol=1e-5, atol=1e-5
    )
    n = 0 if direct else (512 if smoke else 100000)
    phases = []
    if n:
        sx, sy = te.augment_data(
            fwd, n, 8, np.array([xl, xh]), np.array([pl, ph]), V, save=False
        )
        # The upstream sampler follows the shuffled development pool.
        rng = np.random.RandomState(seed)
        rng.permutation(25000)
        np.testing.assert_array_equal(sy, rng.uniform(-1, 1, (n, 8)))
        phases.append(("pretraining", "_pre", sx, sy, int(0.85 * n)))
        phases.append(("finetuning", "_ft", xs[order], ps[order], 425))
    else:
        phases.append(("training", "", xs[order], ps[order], 425))
    log = work / "epochs.csv"
    log.write_text("phase,cycle,epoch,loss,val_loss\n", encoding="utf8")
    history = {}

    class Trace(tf.keras.callbacks.Callback):
        def __init__(self, *args, **kwargs):
            super().__init__()
            history[phase].append(0)

        def on_epoch_end(self, epoch, logs=None):
            history[phase][-1] = epoch + 1
            with log.open("a", encoding="utf8", newline="") as fp:
                csv.writer(fp).writerow(
                    [
                        phase,
                        len(history[phase]),
                        epoch + 1,
                        logs["loss"],
                        logs["val_loss"],
                    ]
                )
            # Methods, p. 16 caps each synthetic annealing step. The released
            # helper otherwise relies solely on patience for every phase.
            if smoke or (phase == "pretraining" and epoch + 1 >= 50):
                self.model.stop_training = True
            if epoch % 10 == 0:
                print(
                    phase, len(history[phase]), epoch + 1, logs["val_loss"], flush=True
                )

    training.PrintEveryNEpochs = Trace
    for phase, suffix, data, target, cut in phases:
        history[phase] = []
        conf = cfg["inverse_" + phase]
        labels = te.concat_X_and_Y(data, target)
        if (extend or control) and phase == "pretraining":
            from ws2.width.continue_pretraining import resume

            extension = resume(
                inv,
                fwd,
                work,
                data,
                labels,
                cut,
                conf,
                Trace,
                {
                    "initial_inverse_sha256": initial,
                    "fixed_forward_sha256": fixed,
                    "synthetic_parameters_sha256": hashlib.sha256(
                        sy.tobytes()
                    ).hexdigest(),
                },
                control=control,
            )
            continue
        inv, _ = te.train_inverse_NN(
            str(work),
            data[:cut],
            labels[:cut],
            data[cut:],
            labels[cut:],
            inv,
            phase + ".keras",
            fwd,
            conf["lr0_inverse" + suffix],
            conf["ar_inverse" + suffix],
            1 if smoke else conf["N_anneals_inverse" + suffix],
            conf["patience_inverse" + suffix],
            conf["bs_inverse" + suffix],
        )
        if not smoke:
            inv.save_weights(work / (phase + ".weights.h5"))
    if fingerprint(fwd) != fixed:
        raise ArithmeticError("Forward weights changed during inverse training")
    estimates = inv.predict(xs[25000:], verbose=0)[:, :8]
    if estimates.shape != (1000, 8) or not np.isfinite(estimates).all():
        raise ArithmeticError("Invalid inverse parameters")
    pred = forward(estimates, evaluator).astype(float)
    pred = (pred + 1) * 0.5 * (np.array(xh[:4]) - xl[:4]) + xl[:4]
    r2 = score(x[25000:], pred)[0]
    if not np.isfinite(r2).all():
        raise ArithmeticError("Invalid round-trip results")
    report = {
        "smoke_test_only": smoke,
        "synthetic_count": n,
        "epochs": history,
        "forward_checkpoint_verified": True,
        "finite_roundtrips": len(r2),
    }
    if not smoke:
        import keras

        if extend or control:
            report["continuation"] = extension

        report.update(
            variant=variant,
            seed=seed,
            forward_tag=tag,
            initial_inverse_sha256=initial,
            fixed_forward_sha256=fixed,
            tensorflow=tf.__version__,
            keras=keras.__version__,
            numpy=np.__version__,
            settings={phase: cfg["inverse_" + phase] for phase in history},
        )
        report.update(median=float(np.median(r2)), p05=float(np.quantile(r2, 0.05)))
        if width != 2048:
            report.update(
                hidden_width=width,
                parameters=inv.count_params(),
                synthetic_parameters_sha256=hashlib.sha256(sy.tobytes()).hexdigest()
                if n
                else None,
                intraop_threads=int(os.environ["TF_NUM_INTRAOP_THREADS"]),
            )
        np.savetxt(work / "scores.csv", r2, header="current_r2", comments="")
        np.save(work / "estimates.npy", estimates)
        inv.save_weights(work / "final.weights.h5")
    (work / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    if smoke:
        (OUT / "inverse_smoke.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument(
        "--restart-control",
        action="store_true",
        help="Restore the epoch-100 checkpoint and repeat fine-tuning without additional updates",
    )
    mode.add_argument(
        "--extend", action="store_true", help="Continue the 176-unit run from epoch 100"
    )
    mode.add_argument(
        "--direct",
        action="store_true",
        help="Use inverse_training without synthetic pretraining",
    )
    parser.add_argument("--width", type=int, choices=[176, 2048], default=2048)
    options = parser.parse_args()
    if options.smoke and options.width != 2048:
        parser.error("The smoke-test record is reserved for the original model")
    with TemporaryDirectory() as temp:
        run(
            *load_upstream(Path(temp), inverse_width=options.width),
            options.smoke,
            options.direct,
            options.width,
            options.extend,
            options.restart_control,
        )
