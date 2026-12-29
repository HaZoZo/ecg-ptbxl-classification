# Live demo script
 
**App:** https://ecg-ptbxl-classification-eexnrsf6bwehkeykbuhbmp.streamlit.app/

## Screen 1: the app (15 s)
**Header and warning banner:**

**Say:** "This is our model running online. It reads 10 seconds of a 12-lead ECG and estimates five classes. It is a research prototype, not a medical device."

## Screen 2: normal ECG (25 s)
**Select ECG 12475 · NORM · male, 59**.
 
**Say:** "This patient is from the test set, so the model never saw him in training. It gives 94 % for normal, above the threshold of 40 %. No other class passes its threshold, which matches the cardiologists."
 
## Screen 3: infarction (30 s)
**Select ECG 15180 · MI · male, 69**.
 
**Say:** "The cardiologists reported a probably old inferior infarction. The model gives 97 % for infarction, above its threshold of 67 %. Each class has its own threshold, chosen on the validation set."
 
## Screen 4: Grad-CAM (20 s)
**keep "MI" in the explanation selector and scroll to the 12 leads.** 
 
**Say:** "The shaded moments are the ones that raised the infarction score. This shows where the model looked. It does not prove why it decided."
 
## Backup plan
| Problem | What to do | What to say |
|---|---|---|
| Page still loading after about 15 s | Switch to the screen recording | "To save time, here is a recording of the same app." |
| No internet | Play the local recording | "This was recorded on the deployed app." |
| Error on screen | Do not debug; play the recording | "Let me show the recorded run." |

## Who presents what (15 minutes)
| Order | Part | Speaker | Minutes |
|---|---|---|---|
| 1 | Introduction, data, baseline | Hazem | 3 |
| 2 | ANN | Farah | 1.5 |
| 3 | CNN, tuning, Grad-CAM | Tasnim | 2.5 |
| 4 | RNN, LSTM, GRU | Nour | 2 |
| 5 | CNN-LSTM, attention | Eya | 2 |
| 6 | Transfer, comparison, errors | Malak | 2 |
| 7 | Live demo | Eya | 1.5 |
| 8 | Conclusion | Malak | 0.5 |
