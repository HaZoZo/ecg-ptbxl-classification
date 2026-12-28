# Trained models

All models of the project, saved by `src.train.fit_evaluate` at their best validation epoch (Keras format).
Load one with `tf.keras.models.load_model("models/<file>")`; the attention model needs `import src.models` first
(it registers the custom attention layer). The demo app uses its own copy: `app/model/ecg_cnn.keras`.

| File | Model | Input | Test macro AUC |
|---|---|---|---|
| `ANN_features.keras` | ANN features | 196 hand-crafted features | 0.890 |
| `ANN_raw.keras` | ANN raw | raw ECG (250 x 12, flattened) | 0.758 |
| `CNN_1D.keras` | CNN 1D | raw ECG 1000 x 12 | 0.924 |
| `CNN_1D_augmented.keras` | CNN 1D augmented | raw ECG 1000 x 12 | 0.928 |
| `CNN_BiLSTM_Attention.keras` | CNN BiLSTM Attention | raw ECG 1000 x 12 | 0.917 |
| `CNN_LSTM.keras` | CNN LSTM | raw ECG 1000 x 12 | 0.913 |
| `CNN_leadI_scratch_100pct.keras` | CNN leadI scratch 100pct | lead I only | 0.838 |
| `CNN_leadI_scratch_20pct.keras` | CNN leadI scratch 20pct | lead I only | 0.823 |
| `CNN_leadI_transfer_100pct.keras` | CNN leadI transfer 100pct | lead I only | 0.833 |
| `CNN_leadI_transfer_20pct.keras` | CNN leadI transfer 20pct | lead I only | 0.823 |
| `GRU.keras` | GRU | raw ECG downsampled to 250 x 12 | 0.902 |
| `LSTM.keras` | LSTM | raw ECG downsampled to 250 x 12 | 0.842 |
| `SimpleRNN.keras` | SimpleRNN | raw ECG downsampled to 250 x 12 | 0.769 |
