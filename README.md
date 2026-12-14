# Detecting heart conditions from 12-lead ECGs with deep learning (PTB-XL)

Deep Learning final project (Prof. Aymen Ben Brik).

**Team:** Hazem Maalel · Farah Majed · Tasnim Baklouti · Nour Ghalleb · Eya Bouguerra · Malak Bennasr

**Problem.** An electrocardiogram (ECG) records the heart's electrical activity through 12 leads. Reading it requires a trained cardiologist. We build models that detect **five diagnostic superclasses** from a 10-second, 12-lead ECG, as a decision-support tool:

| Code | Condition |
|---|---|
| NORM | Normal ECG |
| MI | Myocardial infarction |
| STTC | ST/T change |
| CD | Conduction disturbance |
| HYP | Hypertrophy |

An ECG can have several conditions at once, so this is a **multi-label** task (5 independent yes/no outputs).

**Research questions.**
1. Do deep-learning models trained on the raw signal (ANN, CNN, RNN, LSTM/GRU, CNN-LSTM) beat a classical model on hand-crafted features?
2. Which architecture works best, and what does it look at (Grad-CAM, attention)?
3. *(original angle)* How much accuracy is lost with a single lead, as recorded by a smartwatch, compared with the 12 hospital leads?

## Dataset

**PTB-XL 1.0.3** — Wagner et al., *Scientific Data* 2020 — [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/)

- 21,799 clinical 12-lead ECGs of 10 s from 18,869 patients (52 % male, median age 62), recorded 1989–1996, annotated by up to two cardiologists.
- We use the 100 Hz version: each ECG is a 1000 × 12 matrix.
- Licence: CC BY 4.0. Ethics: publication approved by the Institutional Ethics Committee (PTB-2020-1); data anonymised.
- Split: the authors' patient-wise folds — folds 1–8 train (17,084 ECGs), fold 9 validation (2,146), fold 10 test (2,158). No patient appears in two splits.

## Results so far

Test set = fold 10 (2,158 ECGs). Decision thresholds tuned on fold 9. Full table: `reports/results/comparison.csv`.

| Model | Input | Test macro AUC | Test macro F1 | Notebook |
|---|---|---|---|---|
| Logistic regression | 196 hand-crafted features | 0.864 | 0.654 | `02_baseline` |
| Random forest | 196 hand-crafted features | 0.862 | 0.646 | `02_baseline` |
|ANN A: MLP | 196 hand-crafted features | 0.889 | 0.684 | `03_ann` |
|ANN B: MLP | raw ECG flattened | 0.737 | 0.503 | `03_ann` |
| *Literature: best deep models (Strodthoff et al., 2021)* | *raw ECG* | *≈ 0.93* | | |

## Repository structure

```
├── README.md
├── requirements.txt
├── data/
│   └── download_ptbxl.py      # downloads PTB-XL and builds data/processed/ (data itself is not in Git)
├── notebooks/
│   ├── 01_eda.ipynb           # exploratory data analysis            (done)
│   ├── 02_baseline.ipynb      # classical baseline: features + LR/RF (done)
│   ├── 03_ann.ipynb           # ANN / MLP                            (done)
│   ├── 04_cnn.ipynb           # 1-D CNN (+ Grad-CAM)                 (to do)
│   ├── 05_rnn_lstm_gru.ipynb  # RNN, LSTM, GRU                       (to do)
│   ├── 06_cnn_lstm.ipynb      # CNN-LSTM combination                 (to do)
│   └── 07_attention_transfer.ipynb  # attention, transfer learning, tuning (to do)
├── src/                       # shared code: ALWAYS use it, never copy it into notebooks
│   ├── config.py              # paths, classes, folds, seed, colours
│   ├── data.py                # loading, labels, split, standardisation
│   ├── features.py            # hand-crafted features (baseline)
│   ├── train.py               # Keras compile + callbacks (early stopping, TensorBoard, checkpoint)
│   ├── evaluate.py            # metrics, thresholds, plots, comparison table
│   └── utils.py               # set_seed
├── models/                    # trained weights (large files: link to Google Drive / HF Hub)
├── app/                       # Streamlit demo app (to do)
└── reports/
    ├── figures/               # all figures for the report and slides
    └── results/               # one JSON per model + comparison.csv
```

## Setup

### Google Colab (recommended: free GPU)
1. **Open a notebook directly from GitHub**, e.g.
   https://colab.research.google.com/github/HaZoZo/ecg-ptbxl-classification/blob/main/notebooks/01_eda.ipynb
2. For a GPU: **Runtime → Change runtime type → T4 GPU**. Then **Runtime → Run all**.

The first cell clones the repository, installs the requirements and gets the data, trying in this order:
1. downloads the team's [`ptbxl_packed` folder](https://drive.google.com/drive/folders/1P8VCy1SXN_Wal34bkS1X5AFfVKT3TCwx) (249 MB) by its link with `gdown`, then rebuilds the data from it (≈ 2–3 min);
2. if that fails, mounts your Google Drive and looks for `ptbxl_packed` in *My Drive* (for a folder shared with you: in Drive, right-click it → **Organize → Add shortcut → My Drive**);
3. otherwise, downloads PTB-XL from PhysioNet (1.7 GB).

Manual equivalent:
```python
!git clone -q https://github.com/HaZoZo/ecg-ptbxl-classification.git repo
%cd repo
!pip -q install -r requirements.txt
!gdown --folder https://drive.google.com/drive/folders/1P8VCy1SXN_Wal34bkS1X5AFfVKT3TCwx -O data/raw/packed_download
!python data/download_ptbxl.py --packed data/raw/packed_download/ptbxl_packed
```

### Local (Anaconda)
```bash
pip install -r requirements.txt
python data/download_ptbxl.py --zip "path/to/ptb-xl-1.0.3.zip"     # zip downloaded in a browser
# or, from the packed folder shared in the team:
python data/download_ptbxl.py --packed "path/to/ptbxl_packed"
```
Then open the notebooks in Jupyter or VS Code.

> Not yet tested on Colab: the `gdown` download, the Drive mount and the PhysioNet download (they cannot be reached from the environment where the code was developed). The `--packed` rebuild itself was tested on the full dataset.

## How to add a model (for every team member)

```python
import tensorflow as tf
from src.utils import set_seed; set_seed()            # after importing tensorflow
from src.data import load_splits
from src.train import compile_multilabel, default_callbacks, predict_proba
from src.evaluate import tune_thresholds, evaluate_multilabel, save_results

d = load_splits()                       # standardised X (n, 1000, 12), multi-hot Y (n, 5)
Xtr, Ytr = d["train"]["X"], d["train"]["Y"]
Xva, Yva = d["val"]["X"], d["val"]["Y"]
Xte, Yte = d["test"]["X"], d["test"]["Y"]

model = ...                              # must end with tf.keras.layers.Dense(5, activation="sigmoid")
compile_multilabel(model, learning_rate=1e-3)
history = model.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=50, batch_size=128,
                    callbacks=default_callbacks("my_model_name"))

p_val, p_test = predict_proba(model, Xva), predict_proba(model, Xte)
th = tune_thresholds(Yva, p_val)                         # thresholds from VALIDATION only
test_m = evaluate_multilabel(Yte, p_test, th)
save_results("my_model_name", test_m, evaluate_multilabel(Yva, p_val, th),
             extra={"family": "deep", "params": model.count_params()})
```

**Rules that keep the comparison fair**
- Same split, same preprocessing (`load_splits`), same metrics (`evaluate.py`).
- Never tune anything on the test set; the test set is only used for the final number.
- Fixed seed (`set_seed`), and write your hyperparameters in your notebook.
- Plot learning curves (`history.history`) and comment on under/overfitting.
- Commit **executed** notebooks (outputs visible), and the figures in `reports/figures/`.

## Team and roles

| Member | Role | Deliverables |
|---|---|---|
| Hazem Maalel | Data, EDA, preprocessing, shared `src/` code | `01_eda`, `src/data.py`, data augmentation |
| *to assign* | Classical baseline + ANN | `02_baseline`, `03_ann` |
| *to assign* | 1-D CNN, CNN-LSTM, Grad-CAM | `04_cnn`, `06_cnn_lstm` |
| *to assign* | RNN, LSTM, GRU | `05_rnn_lstm_gru` |
| *to assign* | Attention, transfer learning, hyperparameter tuning | `07_attention_transfer` |
| *to assign* | Demo app, deployment, repository, experiment tracking | `app/` (Streamlit, deployed on Streamlit Community Cloud), README |
| Everyone | Report (≤ 10 pages) and slides (12–15) | `reports/` |

## Git workflow
1. Clone the repository; create your own branch: `git checkout -b member3-cnn`.
2. Commit small steps with clear messages (`Add 1-D CNN baseline`, `Tune CNN dropout`). The professor grades each member's commit history.
3. Push your branch and open a Pull Request; another member reviews and merges it into `main`.
4. Never commit the dataset or large model files (see `.gitignore`).

## Declaration of AI assistance

As required by the guide, the report must declare AI use. So far: Claude (Anthropic) helped write the shared `src/` code, the data packing script, notebooks `01_eda` and `02_baseline`, and this README; all code was run, checked and must be understood by the team. Add your own uses here as the project goes on.
Claude (Anthropic) helped write notebook 03_ann (MLP on the hand-crafted features and on the raw signal). All code was run and checked by the author.
## References
- Wagner P. et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data* 7, 154.
- Strodthoff N., Wagner P., Schaeffter T., Samek W. (2021). Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL. *IEEE JBHI* 25(5), 1519–1528.
- Goldberger A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23).
