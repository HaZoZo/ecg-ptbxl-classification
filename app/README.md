# Demo app (Gradio) — to do (Member 6)

Goal of the live demo required by the guide:
- choose a test ECG (or upload one) -> plot the 12 leads;
- show the probability of each of the 5 conditions with the tuned thresholds;
- highlight the part of the signal the model focused on (Grad-CAM or attention, from members 3 and 5);
- clear warning: research prototype, not a medical device.

Deploy on a Hugging Face Space and put the link in the main README.
The app must apply the same standardisation as training: save `scaler.to_dict()` (see `src/data.py`) with the model.
