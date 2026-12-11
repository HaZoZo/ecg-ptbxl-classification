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

import numpy as np
import tensorflow as tf

from .config import MODELS_DIR, ROOT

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
