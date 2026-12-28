# Demo app (Streamlit)

Interactive demo of the best single model (1-D CNN trained with data augmentation, test macro AUC 0.928).

**What it does**
- choose one of 20 test-set ECGs (patients never seen in training), or upload your own ECG as a CSV file (1000 rows × 12 columns, leads I, II, III, aVR, aVL, aVF, V1–V6, in millivolts, 100 Hz);
- shows the probability of each of the 5 conditions next to its decision threshold (tuned on the validation set), and the cardiologists' labels for the test examples;
- plots the 12 leads with the Grad-CAM map: the parts of the signal that pushed the model towards the selected condition;
- clear warning: research prototype, not a medical device.

**Files**

| File | Content |
|---|---|
| `streamlit_app.py` | the app (entry point) |
| `model/ecg_cnn.keras` | trained model (exported by `notebooks/04_cnn.ipynb`) |
| `model_meta.json` | standardisation statistics of the training set, tuned thresholds, test scores |
| `examples.npz` | 20 test ECGs with their labels |
| `requirements.txt` | packages for Streamlit Community Cloud (used instead of the root `requirements.txt`) |

## Run locally
```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```
(needs a working TensorFlow; otherwise use the deployed version.)

## Deploy on Streamlit Community Cloud (free)
1. Go to https://share.streamlit.io and sign in with the GitHub account that owns the repository.
2. **Create app → Deploy a public app from GitHub**.
3. Repository `HaZoZo/ecg-ptbxl-classification`, branch `main`, main file path **`app/streamlit_app.py`**.
4. **Advanced settings → Python version 3.12**, then **Deploy**. The first build installs TensorFlow and takes a few minutes.
5. Copy the app URL (`https://<name>.streamlit.app`) into the main README and the report.

Streamlit Cloud uses `app/requirements.txt` because it sits next to the entry point. Every push to `main` redeploys the app automatically.
