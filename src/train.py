"""Shared Keras training setup, so every deep-learning model is trained the same way.

Usage in a model notebook:

    import tensorflow as tf
    from src.train import compile_multilabel, default_callbacks, predict_proba
    model = ...                                    # your architecture, ending in Dense(5, "sigmoid")
    compile_multilabel(model, learning_rate=1e-3)
    history = model.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=50, batch_size=128,
                        callbacks=default_callbacks("cnn_1d"))
    p_val, p_test = predict_proba(model, Xva), predict_proba(model, Xte)

Then evaluate with src.evaluate (tune_thresholds on validation, evaluate_multilabel
on test) and call save_results(...) so the model appears in comparison.csv.
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from .config import MODELS_DIR, RESULTS_DIR, ROOT
from .evaluate import evaluate_multilabel, save_results, tune_thresholds

LOG_DIR = ROOT / "logs"     # TensorBoard logs (git-ignored)


def compile_multilabel(model, learning_rate=1e-3, weight_decay=0.0):
    """Binary cross-entropy on 5 sigmoid outputs + AUC monitoring.

    weight_decay > 0 uses AdamW (L2-style regularisation of the weights).
    """
    if weight_decay > 0:
        opt = tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
    else:
        opt = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=opt, loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(multi_label=True, name="auc")])
    return model


def default_callbacks(run_name, patience=8, min_epochs=5, monitor="val_auc"):
    """Early stopping on validation macro AUC (best weights restored),
    learning-rate halving on plateau, TensorBoard logging, best-model checkpoint."""
    os.makedirs(LOG_DIR / run_name, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(monitor=monitor, mode="max", patience=patience,
                                         restore_best_weights=True, start_from_epoch=min_epochs),
        tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor, mode="max", factor=0.5,
                                             patience=max(2, patience // 3), min_lr=1e-6),
        tf.keras.callbacks.TensorBoard(log_dir=str(LOG_DIR / run_name)),
        tf.keras.callbacks.ModelCheckpoint(str(MODELS_DIR / f"{run_name}.keras"), monitor=monitor,
                                           mode="max", save_best_only=True),
    ]


def predict_proba(model, X, batch_size=256):
    """Probabilities (n, 5) for the 5 superclasses."""
    return np.asarray(model.predict(X, batch_size=batch_size, verbose=0))


# ---------------------------------------------------------------------------
# One call = train + evaluate + save (used by every model notebook)
# ---------------------------------------------------------------------------
def fit_evaluate(model, name, data, epochs=30, batch_size=128, learning_rate=1e-3,
                 patience=6, train_source=None, extra=None, verbose=2):
    """Train `model` on data["train"], early-stop on data["val"], evaluate on data["test"].

    - train_source: optional Keras PyDataset (e.g. augmented batches) used instead
      of the raw training arrays;
    - decision thresholds are tuned on validation, then applied to test;
    - results go to reports/results/<name>.json + comparison.csv, and the test /
      validation probabilities to reports/results/preds_<name>_{val,test}.npy.
    """
    compile_multilabel(model, learning_rate)
    val = (data["val"]["X"], data["val"]["Y"])
    t0 = time.time()
    if train_source is None:
        history = model.fit(data["train"]["X"], data["train"]["Y"], validation_data=val,
                            epochs=epochs, batch_size=batch_size, verbose=verbose,
                            callbacks=default_callbacks(name, patience=patience))
    else:
        history = model.fit(train_source, validation_data=val, epochs=epochs, verbose=verbose,
                            callbacks=default_callbacks(name, patience=patience))
    train_time = time.time() - t0

    p_val = predict_proba(model, data["val"]["X"])
    p_test = predict_proba(model, data["test"]["X"])
    th = tune_thresholds(data["val"]["Y"], p_val)
    val_m = evaluate_multilabel(data["val"]["Y"], p_val, th)
    test_m = evaluate_multilabel(data["test"]["Y"], p_test, th)
    n_epochs = len(history.history["loss"])
    best_epoch = int(np.argmax(history.history["val_auc"])) + 1
    info = {"family": "deep", "params": int(model.count_params()), "epochs_run": n_epochs,
            "best_epoch": best_epoch, "train_time_s": round(train_time),
            "learning_rate": learning_rate, "batch_size": batch_size, **(extra or {})}
    save_results(name, test_m, val_m, extra={**info, "thresholds": [round(float(t), 3) for t in th]})
    np.save(RESULTS_DIR / f"preds_{name}_val.npy", p_val.astype(np.float32))
    np.save(RESULTS_DIR / f"preds_{name}_test.npy", p_test.astype(np.float32))
    print(f"\n{name}: val macro AUC {val_m['macro_auc']:.4f} | test macro AUC {test_m['macro_auc']:.4f} "
          f"| test macro F1 {test_m['macro_f1']:.4f} | {n_epochs} epochs (best {best_epoch}) | {train_time / 60:.1f} min")
    return {"model": model, "history": history.history, "p_val": p_val, "p_test": p_test,
            "thresholds": th, "val": val_m, "test": test_m, "train_time": train_time}


def plot_histories(runs, title="Learning curves", colors=None, path=None):
    """Training/validation loss and validation macro AUC for one or several runs.

    runs: {label: history_dict}. A widening gap between training and validation
    loss is the sign of overfitting; both losses staying high = underfitting.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for i, (label, h) in enumerate(runs.items()):
        c = (colors or {}).get(label, f"C{i}")
        ep = np.arange(1, len(h["loss"]) + 1)
        axes[0].plot(ep, h["loss"], color=c, lw=1.6, ls="--", alpha=0.8)
        axes[0].plot(ep, h["val_loss"], color=c, lw=1.8, label=label)
        axes[1].plot(ep, h["val_auc"], color=c, lw=1.8, label=label)
    axes[0].set_title("Loss (dashed = training, solid = validation)", loc="left")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("binary cross-entropy")
    axes[1].set_title("Validation macro AUC", loc="left"); axes[1].set_xlabel("epoch")
    from matplotlib.ticker import MaxNLocator
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].legend(fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    if path:
        fig.savefig(path)
    return fig
