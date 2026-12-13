# Demo app (Streamlit) — to do

Live demo required by the guide, built with **Streamlit** and deployed on **Streamlit Community Cloud**
(free hosting connected to this GitHub repository: the app always runs the latest version of `main`).

Planned content:
- choose a test ECG (or upload one) -> plot the 12 leads;
- show the probability of each of the 5 conditions, with the thresholds tuned on the validation set;
- highlight the part of the signal the model focused on (Grad-CAM or attention);
- clear warning: research prototype, not a medical device.

Technical notes:
- entry point: `app/streamlit_app.py`; run locally with `streamlit run app/streamlit_app.py`
  (needs a working TensorFlow; otherwise use the deployed version);
- the app must apply the same standardisation as training: save `scaler.to_dict()` (see `src/data.py`)
  and the tuned thresholds together with the model;
- a few example test ECGs are stored in the repository so the app does not need the full dataset.
