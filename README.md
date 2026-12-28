## Live Demo

The ECG classification application is deployed on Streamlit Community Cloud.

**[Launch the ECG Classification App](https://ecg-ptbxl-classification-eexnrsf6bwehkeykbuhbmp.streamlit.app/)**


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

## Results

Test set = fold 10 (2,158 ECGs from patients never seen in training). Decision thresholds tuned on fold 9 (validation). 95 % intervals: bootstrap over the test ECGs (1,000 resamples). Full table: `reports/results/final_comparison.csv`.

| Model | Parameters | Test macro AUC [95 % CI] | Test macro F1 | Training time | Notebook |
|---|---|---|---|---|---|
| **1-D CNN + augmentation** | 238 k | **0.928 [0.921–0.934]** | 0.742 | 17 min | `04` |
| 1-D CNN | 238 k | 0.924 [0.917–0.931] | 0.744 | 22 min | `04` |
| CNN-BiLSTM + attention | 96 k | 0.917 [0.909–0.924] | 0.734 | 16 min | `07` |
| CNN-LSTM | 109 k | 0.913 [0.905–0.921] | 0.731 | 13 min | `06` |
| GRU | 44 k | 0.902 [0.893–0.910] | 0.712 | 19 min | `05` |
| ANN (features) | 85 k | 0.890 [0.882–0.898] | 0.684 | < 1 min | `03` |
| Logistic regression (features) | – | 0.864 [0.855–0.873] | 0.654 | < 1 min | `02` |
| Random forest (features) | – | 0.862 [0.852–0.872] | 0.643 | < 1 min | `02` |
| LSTM | 57 k | 0.842 [0.832–0.852] | 0.629 | 18 min | `05` |
| Simple RNN | 18 k | 0.769 [0.757–0.781] | 0.550 | 6 min | `05` |
| ANN (raw ECG) | 803 k | 0.758 [0.746–0.770] | 0.522 | < 1 min | `03` |
| *Literature: xresnet1d101 (Strodthoff et al., 2021)* | | *0.928* | | | |

- **Ensemble of the top 3** (CNN + augmentation, CNN, CNN-BiLSTM + attention): 0.929 [0.922–0.936], macro F1 0.747: a negligible gain over the single CNN.
- **Deep vs classical:** the best deep model (chosen on validation) beats the best classical model (random forest) by **+0.066** test macro AUC (paired bootstrap 95 % CI +0.058 to +0.074).
- **Single lead (smartwatch, lead I):** 0.838 from scratch vs 0.833 with transfer from the 12-lead CNN (20 % of the data: 0.823 vs 0.823): one lead loses about 0.09 AUC, and transfer learning does not help here.
- **Interpretability:** Grad-CAM (notebook 04) and attention weights (notebook 07) focus on the QRS complex and ST–T segment; 97 % of the attention falls on 10 % of the time steps.
- **Error analysis (notebook 08):** robust to noisy recordings; less accurate for patients aged 70+ and for women (especially MI).

**Demo app:** *link to add after deployment on Streamlit Community Cloud (steps in `app/README.md`).*
**Report and slides:** `reports/report.pdf`, `reports/slides.pdf`.

## Repository structure

```
├── README.md
├── requirements.txt
├── data/
│   ├── download_ptbxl.py         # downloads PTB-XL and builds data/processed/ (data itself is not in Git)
│   └── prepare_ptbxl_packed.py   # packs the raw data into 20 small archives (team sharing)
├── notebooks/
│   ├── 01_eda.ipynb              # exploratory data analysis
│   ├── 02_baseline.ipynb         # classical baseline: 196 hand-crafted features + logistic regression / random forest
│   ├── 03_ann.ipynb              # ANN (MLP) on features and on the raw signal
│   ├── 04_cnn.ipynb              # 1-D CNN: Keras Tuner search, data augmentation, Grad-CAM, app export
│   ├── 05_rnn_lstm_gru.ipynb     # Simple RNN, LSTM, GRU
│   ├── 06_cnn_lstm.ipynb         # CNN-LSTM hybrid
│   ├── 07_attention_transfer.ipynb  # CNN-BiLSTM with attention; transfer learning 12 leads -> 1 lead
│   └── 08_comparison.ipynb       # final comparison, bootstrap CIs, significance test, ensemble, error analysis
├── src/                          # shared code used by every notebook
│   ├── config.py                 # paths, classes, folds, seed, colours
│   ├── data.py                   # loading, labels, patient-wise split, standardisation
│   ├── features.py               # hand-crafted features (baseline)
│   ├── models.py                 # all architectures (ANN, CNN, RNN/LSTM/GRU, CNN-LSTM, attention)
│   ├── augment.py                # ECG data augmentation (scaling, noise, baseline wander, shift)
│   ├── train.py                  # compile, callbacks (early stopping, TensorBoard, checkpoint), fit + evaluate
│   ├── evaluate.py               # metrics, threshold tuning, plots, comparison table
│   ├── interpret.py              # Grad-CAM for 1-D signals
│   └── utils.py                  # set_seed
├── models/                       # trained models (.keras, all < 10 MB)
├── app/                          # Streamlit demo app (streamlit_app.py, model, examples)
└── reports/
    ├── report.pdf, slides.pdf
    ├── figures/                  # all figures of the report and slides
    └── results/                  # metrics (JSON), predictions (.npy), comparison tables (CSV)
```

## Reproduce

Every notebook can be run from top to bottom (**Runtime → Run all** on Colab). Order: `01` → `07` (any order after `02`), then `08`, which only reads the saved predictions in `reports/results/`. Total training time on a 2-core CPU: about 4 hours; much less on a Colab GPU. All runs use the seed 42 (`src.utils.set_seed`); TensorBoard logs are written to `logs/` (`tensorboard --logdir logs`).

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

As required by the project guide: Claude (Anthropic), an AI assistant, was used extensively in this project. Under Hazem Maalel's direction (choice of the topic and dataset, decisions at each step, data preparation on his computer, repository), Claude wrote most of the code (`src/`, the notebooks, the Streamlit app), ran the experiments in a cloud environment, and drafted the README, the report and the slides. The team reviewed the results and is responsible for understanding and defending all of the work. Each member adds their own use of AI tools here.

## References
- Wagner P. et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data* 7, 154.
- Strodthoff N., Wagner P., Schaeffter T., Samek W. (2021). Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL. *IEEE JBHI* 25(5), 1519–1528.
- Goldberger A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23).
