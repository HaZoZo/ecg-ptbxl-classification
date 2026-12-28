"""ECG classification demo — Streamlit app.

Run locally:   streamlit run app/streamlit_app.py
Deploy:        Streamlit Community Cloud, main file path = app/streamlit_app.py

Research prototype for a university project. NOT a medical device.
"""
import html
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent))          # so "src" can be imported

st.set_page_config(page_title="ECG classification — PTB-XL", page_icon="🫀", layout="wide")

NAVY, RED, INK, MUTED, PAPER = "#14213D", "#D7263D", "#1F2937", "#5A6475", "#F7F6F2"
CLASS_COLORS = {"NORM": "#2A78D6", "MI": "#D9571F", "STTC": "#13936A", "CD": "#B97F00", "HYP": "#C2457F"}

# ------------------------------------------------------------------ style
st.markdown(f"""
<style>
.block-container {{ padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1400px; }}
.hero {{ background: {NAVY}; border-radius: 18px; padding: 26px 32px; color: #E6EBF3; margin-bottom: 14px; }}
.hero h1 {{ color: #FFFFFF; font-size: 2.0rem; margin: 0 0 6px 0; padding: 0; line-height: 1.2; }}
.hero p {{ margin: 0; color: #C5CEDC; font-size: 1.0rem; }}
.chips {{ display: flex; gap: 12px; flex-wrap: wrap; margin-top: 16px; }}
.chip {{ background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.16); border-radius: 12px;
         padding: 8px 14px; }}
.chip b {{ display: block; color: #FFFFFF; font-size: 1.25rem; line-height: 1.2; }}
.chip span {{ color: #AEB9CB; font-size: 0.8rem; }}
.disclaimer {{ background: #FFF4E5; border: 1px solid #F3D3A6; color: #7A4A00; border-radius: 12px;
               padding: 10px 16px; font-size: 0.9rem; margin-bottom: 18px; }}
.section {{ font-size: 0.78rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase;
            color: {RED}; margin: 4px 0 8px 0; }}
.verdict {{ background: #FFFFFF; border-radius: 14px; padding: 16px 20px; margin-bottom: 12px;
            border: 1px solid #E3E7EE; }}
.verdict .big {{ font-size: 1.35rem; font-weight: 700; color: {INK}; }}
.verdict .sub {{ color: {MUTED}; font-size: 0.92rem; margin-top: 4px; }}
.cond {{ background: #FFFFFF; border: 1px solid #E3E7EE; border-radius: 14px; padding: 10px 16px; margin-bottom: 8px; }}
.cond.on {{ border: 2px solid var(--c); }}
.cond .top {{ display: flex; justify-content: space-between; align-items: baseline; gap: 10px; }}
.cond .name {{ font-weight: 650; color: {INK}; font-size: 0.98rem; }}
.cond .name small {{ color: {MUTED}; font-weight: 500; }}
.cond .pct {{ font-weight: 700; font-size: 1.15rem; color: {INK}; }}
.bar {{ position: relative; height: 10px; background: #EEF1F6; border-radius: 6px; margin: 9px 0 8px 0; }}
.bar .fill {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 6px; background: var(--c); }}
.bar .thr {{ position: absolute; top: -4px; width: 2px; height: 18px; background: {INK}; }}
.tags {{ display: flex; gap: 8px; flex-wrap: wrap; font-size: 0.8rem; }}
.tag {{ border-radius: 999px; padding: 2px 10px; font-weight: 600; }}
.tag.yes {{ background: #DDF1EC; color: #0E6B5C; }}
.tag.no {{ background: #EEF1F6; color: {MUTED}; }}
.tag.truth {{ background: #E6ECF8; color: #23407A; }}
.tag.thr {{ color: {MUTED}; padding-left: 0; }}
.note {{ color: {MUTED}; font-size: 0.85rem; }}
.footer {{ color: {MUTED}; font-size: 0.82rem; text-align: center; margin-top: 26px; }}
</style>
""", unsafe_allow_html=True)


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


def plot_12_leads(x_mv, heat, leads, color):
    """Standard 6 x 2 layout on ECG-paper style grid, Grad-CAM importance shaded in the class colour."""
    cmap = LinearSegmentedColormap.from_list("cam", ["#FFFFFF00", color + "CC"])
    fig, axes = plt.subplots(6, 2, figsize=(13, 8.6), sharex=True)
    fig.patch.set_facecolor("#FFFFFF")
    t = np.arange(x_mv.shape[0]) / 100
    for j, ax in enumerate(axes.T.ravel()):
        y = x_mv[:, j]
        lo, hi = min(y.min(), -0.5) - 0.15, max(y.max(), 0.5) + 0.15
        ax.set_facecolor("#FFFBFA")
        for gx in np.arange(0, 10.01, 0.2):          # ECG paper: big squares 0.2 s / 0.5 mV
            ax.axvline(gx, color="#F8E4E4", lw=0.5, zorder=0)
        for gy in np.arange(np.floor(lo * 2) / 2, hi, 0.5):
            ax.axhline(gy, color="#F8E4E4", lw=0.5, zorder=0)
        if heat is not None:
            ax.imshow(heat[None], aspect="auto", cmap=cmap, vmin=0, vmax=1,
                      extent=[0, t[-1], lo, hi], origin="lower", zorder=1)
        ax.plot(t, y, color=NAVY, lw=0.9, zorder=2)
        ax.set_ylim(lo, hi)
        ax.set_xlim(0, t[-1])
        ax.text(0.006, 0.93, leads[j], transform=ax.transAxes, va="top", fontsize=9, fontweight="bold",
                color=INK, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=3)
        ax.set_yticks([])
        ax.tick_params(axis="x", colors=MUTED, labelsize=8)
        for s in ("top", "right", "left", "bottom"):
            ax.spines[s].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("seconds", color=MUTED, fontsize=9)
    fig.tight_layout(h_pad=0.4, w_pad=1.2)
    return fig


# ------------------------------------------------------------------ data
model, meta = load_model()
examples = load_examples()
classes, names, leads = meta["classes"], meta["class_names"], meta["leads"]
thresholds = np.array(meta["thresholds"])

# ------------------------------------------------------------------ header
st.markdown(f"""
<div class="hero">
  <h1>🫀 Detecting heart conditions from a 12‑lead ECG</h1>
  <p>A 1‑D convolutional network reads 10 seconds of ECG and estimates five diagnostic classes,
     then shows which parts of the signal drove its decision.</p>
  <div class="chips">
    <div class="chip"><b>{meta['test_macro_auc']:.3f}</b><span>test macro ROC‑AUC</span></div>
    <div class="chip"><b>21,799</b><span>clinical ECGs (PTB‑XL)</span></div>
    <div class="chip"><b>5</b><span>conditions, several at once</span></div>
    <div class="chip"><b>2,158</b><span>test ECGs from unseen patients</span></div>
  </div>
</div>
<div class="disclaimer">⚠️ Research prototype for a university project — <b>not a medical device</b>.
It must not be used to make clinical decisions.</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### Choose an ECG")
    source = st.radio("Source", ["Example from the test set", "Upload a CSV file"], label_visibility="collapsed")
    true_labels, info = None, ""
    if source == "Example from the test set":
        sex = {0: "male", 1: "female"}
        options = []
        for i in range(len(examples["ecg_id"])):
            lab = ", ".join(np.array(classes)[examples["Y"][i] == 1])
            age = int(examples["age"][i]) if examples["age"][i] < 300 else "90+"
            options.append(f"ECG {examples['ecg_id'][i]} · {lab} · {sex.get(int(examples['sex'][i]), '?')}, {age}")
        k = st.selectbox("Test-set example (cardiologists' label shown)", range(len(options)),
                         format_func=lambda i: options[i])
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

    st.divider()
    st.markdown("**How to read the result**")
    st.caption("Each bar is the model's probability for one condition. The black tick is that "
               "condition's decision threshold, tuned on the validation set. A condition is reported "
               "when its bar passes the tick.")
    with st.expander("About the model"):
        st.markdown(f"""
- **Data:** PTB‑XL 1.0.3 (PhysioNet, CC BY 4.0), 12‑lead ECGs of 10 s at 100 Hz; patient‑wise split.
- **Model:** tuned 1‑D CNN trained with data augmentation — validation macro AUC {meta['val_macro_auc']:.3f},
  test macro AUC {meta['test_macro_auc']:.3f}.
- **Explanation:** Grad‑CAM on the last convolution layer.
- **Code:** project repository, notebooks 01–08.
""")

# ------------------------------------------------------------------ prediction
x = standardise(x_mv, meta)
proba = model.predict(x, verbose=0)[0]
detected = proba >= thresholds

col1, col2 = st.columns([1, 1.05], gap="large")
with col1:
    st.markdown('<div class="section">Prediction</div>', unsafe_allow_html=True)
    found = [f"{classes[j]} — {names[classes[j]]}" for j in range(len(classes)) if detected[j]]
    verdict = ", ".join(found) if found else "No condition above its threshold"
    if true_labels is not None:
        same = bool(np.all(detected == (true_labels == 1)))
        sub = ("✅ Matches the cardiologists' diagnosis." if same
               else "⚠️ Differs from the cardiologists' diagnosis.")
    else:
        sub = "Uploaded ECG — no reference diagnosis."
    st.markdown(f'<div class="verdict"><div class="big">{html.escape(verdict)}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)

    cards = []
    for j, c in enumerate(classes):
        p, thr, col = float(proba[j]), float(thresholds[j]), CLASS_COLORS[c]
        tags = [f'<span class="tag {"yes" if detected[j] else "no"}">'
                f'{"Detected" if detected[j] else "Not detected"}</span>']
        if true_labels is not None and true_labels[j]:
            tags.append('<span class="tag truth">Cardiologists: present</span>')
        tags.append(f'<span class="tag thr">threshold {thr:.2f}</span>')
        cards.append(
            f'<div class="cond{" on" if detected[j] else ""}" style="--c:{col}">'
            f'<div class="top"><div class="name">{c} <small>· {names[c]}</small></div>'
            f'<div class="pct">{p * 100:.0f}%</div></div>'
            f'<div class="bar"><div class="fill" style="width:{max(p * 100, 1):.1f}%"></div>'
            f'<div class="thr" style="left:calc({thr * 100:.1f}% - 1px)"></div></div>'
            f'<div class="tags">{"".join(tags)}</div></div>')
    st.markdown("".join(cards), unsafe_allow_html=True)

with col2:
    st.markdown('<div class="section">Why? Grad‑CAM explanation</div>', unsafe_allow_html=True)
    default = int(np.argmax(proba))
    target = st.selectbox("Explain the probability of", range(len(classes)), index=default,
                          format_func=lambda j: f"{classes[j]} — {names[classes[j]]} ({proba[j] * 100:.0f}%)")
    st.markdown(f'<p class="note">Shaded regions of the 12 leads below <b>increased</b> the probability of '
                f'<b>{html.escape(names[classes[target]])}</b>. Grad‑CAM weights the feature maps of the last '
                'convolution layer by their gradients. Cardiologists look at the same places: the QRS complex '
                'and the ST–T segment of each beat.</p>', unsafe_allow_html=True)
    st.markdown(f'<p class="note">ECG: <b>{html.escape(info)}</b></p>', unsafe_allow_html=True)

from src.interpret import grad_cam_1d  # noqa: E402

heat = grad_cam_1d(model, x, target, layer_name=meta.get("grad_cam_layer", "last_conv"))[0]
st.markdown(f'<div class="section">12 leads · Grad‑CAM for {classes[target]}</div>', unsafe_allow_html=True)
st.pyplot(plot_12_leads(x_mv, heat, leads, CLASS_COLORS[classes[target]]))

st.markdown('<div class="footer">Deep Learning project · PTB‑XL ECG classification · '
            'Hazem Maalel, Farah Majed, Tasnim Baklouti, Nour Ghalleb, Eya Bouguerra, Malak Bennasr</div>',
            unsafe_allow_html=True)
