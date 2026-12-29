# Model card: 12-lead ECG classifier (1-D CNN + augmentation)

Format follows Mitchell et al., "Model Cards for Model Reporting", FAT* 2019.

> **This is a student research prototype. It is NOT a medical device and must not be used to diagnose, treat or triage anyone.**

## 1. Model details

| | |
|---|---|
| Developed by | Hazem Maalel, Farah Majed, Tasnim Baklouti, Nour Ghalleb, Eya Bouguerra, Malak Bennasr (Deep Learning final project, Prof. Aymen Ben Brik) |
| Model date | Trained December 2026 |
| Model file | `models/CNN_1D_augmented.keras` |
| Type | 1-D convolutional neural network, multi-label |
| Framework | TensorFlow / Keras |
| Input | 10 s, 12-lead ECG at 100 Hz (1000 × 12), in mV, standardised per lead with training-set mean and standard deviation |
| Output | 5 independent sigmoid probabilities: NORM, MI, STTC, CD, HYP |
| Architecture | 4 blocks Conv1D–BatchNorm–ReLU–MaxPool (48, 96, 192, 192 filters; kernels 7, 5, 5, 3), global average pooling, dropout 0.5, Dense 32, Dense 5 |
| Size | 238,277 parameters |
| Training | Binary cross-entropy, Adam (learning rate 0.003, reduced on plateau), batch 128; early stopping on validation macro AUC (17 epochs run, best: 11) |
| Hyperparameters | Keras Tuner random search, scored on the validation set |
| Augmentation (training only) | Per-lead amplitude scaling (±10 %), Gaussian noise, baseline wander, random time shift (up to 0.5 s) |
| Repository | https://github.com/HaZoZo/ecg-ptbxl-classification |
| Questions | Through the GitHub repository |

## 2. Intended use

**Intended uses**
- Coursework: comparing deep-learning architectures on ECG signals.
- Demonstration and teaching with the Streamlit app, including Grad-CAM maps.
- A research baseline on PTB-XL.

**Intended users:** students, teachers and machine-learning researchers.

**Out of scope**
- Any clinical use: diagnosis, screening, triage, monitoring or emergencies. It is **not a medical device** and has had no clinical validation or regulatory approval.
- Ruling out heart disease. A high NORM score does not mean the heart is healthy.
- Conditions outside the five superclasses. It gives no dedicated output for rhythm disorders such as atrial fibrillation.
- Smartwatch or single-lead recordings. This model needs all 12 leads.
- Other devices, hospitals or populations without new validation. Children were not evaluated separately.

## 3. Factors

Performance is reported by diagnostic class, age group, sex and recording quality (section 7). Other factors, such as ethnicity, body mass index, medication or recording device, were **not** evaluated.

## 4. Metrics

- **Main metric:** macro ROC-AUC (average of the five per-class AUCs), as in the PTB-XL benchmark.
- **Also reported:** F1, precision, sensitivity (recall) and specificity per class.
- **Decision thresholds:** one per class, chosen on the validation set to maximise F1.
- **Uncertainty:** 95 % bootstrap intervals over the test ECGs (1,000 resamples). Each model was trained once (seed 42), so variation between training runs is not measured.

## 5. Training data

- **Dataset:** PTB-XL 1.0.3 (Wagner et al., 2020; PhysioNet, CC BY 4.0): 21,799 clinical 12-lead ECGs from 18,869 patients, recorded in Germany between 1989 and 1996, annotated by up to two cardiologists.
- **Population (whole dataset):** 52 % male, median age 62.
- **Labels:** diagnostic SCP statements grouped into five superclasses. An ECG can have several. The 411 ECGs without a diagnostic superclass are excluded.
- **Split:** the authors' patient-wise folds. Folds 1–8 for training (17,084 ECGs), fold 9 for validation (2,146).
- **Imbalance (whole dataset):** NORM 44 %, MI 25 %, STTC 24 %, CD 22 %, HYP 12 %; 24 % of ECGs have two or more.

## 6. Evaluation data

Fold 10: 2,158 ECGs from patients never seen in training or validation. Same preprocessing as for training, without augmentation.

## 7. Quantitative analysis

### 7.1 Overall (test set)

| Metric | Value |
|---|---|
| Macro ROC-AUC | **0.928** (95 % CI 0.921–0.934) |
| Macro F1 | 0.742 |
| All five labels exactly right | 60.8 % |

The validation macro AUC is 0.931. The best classical model (random forest on 196 features) reaches 0.862 on the test set; the gain is +0.066 (paired bootstrap 95 % CI +0.058 to +0.074). Strodthoff et al. (2021) report 0.928 for their best model on this task.

### 7.2 Per class (test set)

| Class | ECGs | AUC | F1 | Precision | Sensitivity | Specificity | Threshold |
|---|---|---|---|---|---|---|---|
| NORM (normal) | 963 | 0.946 | 0.863 | 0.809 | 0.925 | 0.824 | 0.40 |
| MI (myocardial infarction) | 550 | 0.929 | 0.719 | 0.766 | 0.678 | 0.929 | 0.67 |
| STTC (ST/T change) | 521 | 0.935 | 0.772 | 0.792 | 0.752 | 0.937 | 0.34 |
| CD (conduction disturbance) | 496 | 0.922 | 0.757 | 0.811 | 0.710 | 0.951 | 0.42 |
| HYP (hypertrophy) | 262 | 0.909 | 0.598 | 0.518 | 0.706 | 0.909 | 0.15 |

At these thresholds the model **misses about 1 in 3 infarctions** (sensitivity 0.678), and about half of its HYP alerts are false (precision 0.518).

### 7.3 By age, sex and recording quality (test set)

| Group | ECGs | Macro AUC | NORM | MI | STTC | CD | HYP | Exact match |
|---|---|---|---|---|---|---|---|---|
| All | 2,158 | 0.928 | 0.946 | 0.929 | 0.935 | 0.922 | 0.909 | 60.8 % |
| Age < 50 | 521 | 0.925 | 0.902 | 0.961 | 0.962 | 0.870 | 0.933 | 77.9 % |
| Age 50–69 | 875 | 0.923 | 0.924 | 0.915 | 0.941 | 0.918 | 0.919 | 62.6 % |
| Age ≥ 70 | 762 | 0.910 | 0.954 | 0.897 | 0.893 | 0.929 | 0.877 | 47.1 % |
| Male | 1,110 | 0.935 | 0.953 | 0.941 | 0.945 | 0.927 | 0.910 | 63.2 % |
| Female | 1,048 | 0.921 | 0.939 | 0.914 | 0.923 | 0.917 | 0.910 | 58.3 % |
| Clean recording | 1,645 | 0.929 | 0.947 | 0.933 | 0.937 | 0.920 | 0.909 | 61.5 % |
| Noise / drift / electrode flag | 513 | 0.927 | 0.944 | 0.917 | 0.930 | 0.928 | 0.913 | 58.7 % |

- **Age:** patients aged 70+ have the lowest macro AUC, mainly for MI, STTC and HYP. The pattern is not the same for every class: CD and NORM score lowest under 50. The share of ECGs with all labels right falls from 77.9 % to 47.1 %.
- **Sex:** women score lower (0.921 vs 0.935), most clearly for MI (0.914 vs 0.941).
- **Noise:** the macro AUC is almost the same on flagged recordings, but MI drops from 0.933 to 0.917.

No confidence intervals were computed for subgroups, so small differences may be due to chance.

## 8. Ethical considerations

- **Risk of harm:** a missed infarction or a false "normal" could delay care if the output were trusted. This is why clinical use is excluded.
- **Fairness:** performance is lower for women and for patients aged 70+. Only 38 % of the MI ECGs in the dataset come from women; this may contribute to the gap, but we did not test it.
- **Automation bias:** probabilities and coloured maps can look more certain than they are. The probabilities were not calibrated.
- **Explanations:** Grad-CAM shows where the model looked, not why it decided, and does not prove the decision is correct.
- **Privacy:** PTB-XL is pseudonymised and its publication was approved by an ethics committee (PTB-2020-1). ECGs are still health data: do not upload identifiable patient recordings to the public demo.
- **Use of AI:** Claude (Anthropic) wrote most of the project code and was used extensively, as declared in the report.

## 9. Caveats and recommendations

- The data come from a single source, recorded 1989–1996, with no external validation.
- Only 100 Hz signals were used.
- Some labels are uncertain: several confident errors involve reports worded as "possible" or with subtle findings.
- One training run per model: differences of about 0.01 AUC between the best models should not be over-interpreted.
- Before any further use: validate on an external dataset, calibrate the probabilities, repeat training with several seeds, and study subgroups with confidence intervals.

## References

- Mitchell M. et al. (2019). Model Cards for Model Reporting. FAT* '19. https://arxiv.org/abs/1810.03993
- Wagner P. et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7, 154.
- Strodthoff N. et al. (2021). Deep learning for ECG analysis: benchmarks and insights from PTB-XL. *IEEE JBHI*, 25(5), 1519–1528.
