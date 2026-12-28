"""ECG classification demo — Streamlit app.

Run locally:   streamlit run app/streamlit_app.py
Deploy:        Streamlit Community Cloud, main file path = app/streamlit_app.py

Research prototype for a university project. NOT a medical device.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent))          # so "src" can be imported

st.set_page_config(page_title="ECG classification — PTB-XL", page_icon="🫀", layout="wide")


# ------------------------------------------------------------------ loading (cached)
@st.cache_resource(show_spinner="Loading the model…")
def load_model():
    import tensorflow as tf
    from src import models  # noqa: F401  (registers custom layers, if any)
    model = tf.keras.models.load_model(APP_DIR / "model" / "ecg_cnn.keras")
    meta = json.load(open(APP_DIR / "model_meta.json"))
    return model, meta


@st.cache_data
def load_examples():
    ex = np.load(APP_DIR / "examples.npz", allow_pickle=True)
    return {k: ex[k] for k in ex.files}


def standardise(x_mv, meta):
    mean = np.array(meta["scaler"]["mean"], dtype=np.float32)
    std = np.array(meta["scaler"]["std"], dtype=np.float32)
    return ((x_mv - mean) / std).astype(np.float32)[None]


def plot_12_leads(x_mv, heat, leads, title):
    """Standard layout: 6 rows x 2 columns, Grad-CAM importance shaded in orange."""
    fig, axes = plt.subplots(6, 2, figsize=(13, 9), sharex=True)
    t = np.arange(x_mv.shape[0]) / 100
    for j, ax in enumerate(axes.T.ravel()):
        y = x_mv[:, j]
        lo, hi = y.min() - 0.15, y.max() + 0.15
        if heat is not None:
            ax.imshow(heat[None], aspect="auto", cmap="Oranges", alpha=0.5, vmin=0, vmax=1,
                      extent=[0, t[-1], lo, hi], origin="lower")
        ax.plot(t, y, color="#1f3b57", lw=0.9)
        ax.set_ylim(lo, hi)
        ax.set_xlim(0, t[-1])
        ax.text(0.005, 0.95, leads[j], transform=ax.transAxes, va="top", fontsize=9, fontweight="bold")
        ax.set_yticks([])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("seconds")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ page
model, meta = load_model()
examples = load_examples()
classes, names, leads = meta["classes"], meta["class_names"], meta["leads"]
thresholds = np.array(meta["thresholds"])

st.title("🫀 Detecting heart conditions from a 12-lead ECG")
st.caption(f"1-D CNN trained on PTB-XL (21,799 clinical ECGs). Test macro ROC-AUC: "
           f"**{meta['test_macro_auc']:.3f}** on patients never seen during training.")
st.warning("Research prototype for a university project — **not a medical device**. "
           "It must not be used to make clinical decisions.", icon="⚠️")

with st.sidebar:
    st.header("Choose an ECG")
    source = st.radio("Source", ["Example from the test set", "Upload a CSV file"])
    true_labels, info = None, ""
    if source == "Example from the test set":
        sex = {0: "male", 1: "female"}
        options = []
        for i in range(len(examples["ecg_id"])):
            lab = ", ".join(np.array(classes)[examples["Y"][i] == 1])
            age = int(examples["age"][i]) if examples["age"][i] < 300 else "90+"
            options.append(f"ECG {examples['ecg_id'][i]} — true: {lab} ({sex.get(int(examples['sex'][i]), '?')}, {age})")
        k = st.selectbox("Example", range(len(options)), format_func=lambda i: options[i])
        x_mv = examples["X_mv"][k].astype(np.float32)
        true_labels = examples["Y"][k]
        info = options[k]
    else:
        st.markdown("CSV with **1000 rows** (10 s at 100 Hz) and **12 columns** "
                    f"({', '.join(leads)}), values in **millivolts**.")
        up = st.file_uploader("ECG file", type="csv")
        demo = pd.DataFrame(examples["X_mv"][0].astype(np.float32), columns=leads)
        st.download_button("Download an example CSV", demo.to_csv(index=False), "example_ecg.csv", "text/csv")
        if up is None:
            st.info("Upload a file, or switch back to the examples.")
            st.stop()
        df = pd.read_csv(up)
        if df.shape != (1000, 12):
            st.error(f"Expected 1000 rows x 12 columns, got {df.shape[0]} x {df.shape[1]}.")
            st.stop()
        x_mv = df.values.astype(np.float32)
        info = up.name

# ------------------------------------------------------------------ prediction
x = standardise(x_mv, meta)
proba = model.predict(x, verbose=0)[0]
detected = proba >= thresholds

col1, col2 = st.columns([1.45, 1])
with col1:
    st.subheader("Prediction")
    rows = []
    for j, c in enumerate(classes):
        row = {"condition": f"{c} — {names[c]}", "probability": float(proba[j]),
               "threshold": float(thresholds[j]), "model says": "✅ yes" if detected[j] else "—"}
        if true_labels is not None:
            row["true label"] = "✅ yes" if true_labels[j] else "—"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"probability": st.column_config.ProgressColumn(
                                    "probability", min_value=0.0, max_value=1.0, format="%.2f"),
                                "threshold": st.column_config.NumberColumn("threshold", format="%.2f")})
    st.caption("A condition is reported when its probability exceeds its threshold "
               "(thresholds tuned on the validation set to maximise F1). "
               "Several conditions can be present at the same time. "
               "*True label* = diagnosis of the cardiologists (PTB-XL).")
with col2:
    st.subheader("Why? (Grad-CAM)")
    default = int(np.argmax(proba))
    target = st.selectbox("Explain the probability of", range(len(classes)), index=default,
                          format_func=lambda j: f"{classes[j]} — {names[classes[j]]} ({proba[j]:.2f})")
    st.markdown("Orange regions **increased** the predicted probability of this condition. "
                "Grad-CAM uses the gradients of the last convolution layer of the CNN.")

from src.interpret import grad_cam_1d  # noqa: E402

heat = grad_cam_1d(model, x, target, layer_name=meta.get("grad_cam_layer", "last_conv"))[0]
st.pyplot(plot_12_leads(x_mv, heat, leads, f"{info} — Grad-CAM for {classes[target]}"))

with st.expander("About the model"):
    st.markdown(f"""
- **Data:** PTB-XL 1.0.3 (PhysioNet, CC BY 4.0), 12-lead ECGs of 10 s at 100 Hz; patient-wise split
  (folds 1–8 training, 9 validation, 10 test).
- **Model:** {meta['model']} — validation macro AUC {meta['val_macro_auc']:.3f}, test macro AUC {meta['test_macro_auc']:.3f}.
- **Input preprocessing:** each lead standardised with the mean and standard deviation of the training set.
- **Code:** see the project repository (notebooks 01–08).
""")
