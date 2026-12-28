# Reports

| Path | Content |
|---|---|
| `report.pdf` / `report.docx` | final report (≤ 10 pages) |
| `slides.pdf` / `slides.pptx` | defence slides (15 slides) |
| `figures/` | every figure of the report and the slides, produced by the notebooks |
| `results/<model>.json` | all metrics of one model (validation and test, per class, thresholds, training time) |
| `results/preds_<model>_{val,test}.npy` | predicted probabilities, used by `08_comparison` (bootstrap, ensemble) without re-training |
| `results/comparison.csv` | one line per model, updated by `src.evaluate.save_results` |
| `results/final_comparison.csv` | final table with 95 % bootstrap intervals (notebook 08) |
| `results/cnn_tuning_trials.csv` | Keras Tuner trials (notebook 04) |
| `results/transfer_learning_single_lead.csv` | single-lead / transfer-learning experiment (notebook 07) |
| `results/error_analysis_subgroups.csv` | best model by noise, age and sex (notebook 08) |
