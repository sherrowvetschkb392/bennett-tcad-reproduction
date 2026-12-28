"""Extend the last pretraining phase of the 176-unit model, never the baseline."""

import csv
import hashlib
import json

import h5py
import numpy as np

from ws2.paper.recheck import BASE

SOURCE = BASE / ".models" / "inverse-w176-augmented-500-19700101"
MAX_EXTRA = 50
SHUFFLE_SEED = 19700102


def resume(inv, fwd, work, data, labels, cut, conf, trace, fingerprints, control=False):
    import tensorflow as tf
    import transistor_extract.utils_training as training

    checkpoint = SOURCE / "pretraining.weights.h5"
    previous = json.loads((SOURCE / "report.json").read_text(encoding="utf8"))
    for key, digest in fingerprints.items():
        if digest != previous[key]:
            raise ValueError("Mismatched parent: " + key)
    with (SOURCE / "epochs.csv").open(encoding="utf8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "pretraining"]
    losses = [float(r["val_loss"]) for r in rows]
    if (
        previous["epochs"]["pretraining"] != [50, 50]
        or len(losses) != 100
        or losses[-1] != min(losses)
    ):
        raise ValueError("The experiment requires the best state at epoch 100")
    batch = conf["bs_inverse_pre"]
    lr = conf["lr0_inverse_pre"] * conf["ar_inverse_pre"]
    training.model_forward_pretrained = fwd
    inv.compile(
        loss=training.surrogate_loss,
        optimizer=tf.keras.optimizers.Adam(lr),
        jit_compile=False,
    )
    inv.optimizer.build(inv.trainable_variables)
    inv.load_weights(checkpoint)
    with h5py.File(checkpoint, "r") as f:
        tensors = f["optimizer/vars"]
        if len(tensors) != len(inv.optimizer.variables) or len(tensors) != 18:
            raise ValueError("Missing optimizer slots")
        for i, v in enumerate(inv.optimizer.variables):
            np.testing.assert_array_equal(v.numpy(), tensors[str(i)][()])
    steps_per_epoch = (cut + batch - 1) // batch
    start = int(inv.optimizer.iterations.numpy())
    if start != 50 * steps_per_epoch:
        raise ValueError("Unexpected parent optimizer iteration")
    np.testing.assert_allclose(
        float(inv.optimizer.learning_rate.numpy()), lr, rtol=1e-6
    )
    dev = data[cut:], labels[cut:]
    initial = float(inv.evaluate(*dev, batch_size=batch, verbose=0))
    np.testing.assert_allclose(initial, losses[-1], atol=1e-7, rtol=0)
    print("Verified pretraining parent", start, initial, flush=True)
    tf.keras.utils.set_random_seed(SHUFFLE_SEED)
    best = work / "pretraining.weights.h5"
    inv.save_weights(best)

    class KeepBest(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.low = initial
            self.epoch = 0

        def on_epoch_end(self, epoch, logs=None):
            value = float(logs["val_loss"])
            if not np.isfinite(value):
                raise ArithmeticError("Non-finite validation loss")
            if value < self.low:
                self.low = value
                self.epoch = epoch + 1
                self.model.save_weights(best)
            if epoch + 1 - self.epoch >= conf["patience_inverse_pre"]:
                self.model.stop_training = True

    keep = KeepBest()
    if not control:
        inv.fit(
            data[:cut],
            labels[:cut],
            batch_size=batch,
            validation_data=dev,
            epochs=MAX_EXTRA,
            verbose=0,
            callbacks=[keep, trace()],
        )
    inv.load_weights(best)
    if int(inv.optimizer.iterations.numpy()) != start + keep.epoch * steps_per_epoch:
        raise ValueError("Restored optimizer is not from the selected epoch")
    np.testing.assert_allclose(
        inv.evaluate(*dev, batch_size=batch, verbose=0), keep.low, atol=1e-7, rtol=0
    )
    tf.keras.utils.set_random_seed(previous["seed"])
    return {
        "parent_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "parent_synthetic_val_loss": initial,
        "parent_adam_steps": start,
        "optimizer_variables_checked": 18,
        "shuffle_seed_extra": SHUFFLE_SEED,
        "initial_learning_rate": lr,
        "max_extra": 0 if control else MAX_EXTRA,
        "selected_total_epochs": 100 + keep.epoch,
        "selected_val_loss": keep.low,
        "selected_adam_steps": int(inv.optimizer.iterations.numpy()),
    }
