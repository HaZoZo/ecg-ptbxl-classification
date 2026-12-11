"""Project-wide constants: paths, classes, split, seed.

Every notebook and script imports from here so that the whole team uses
exactly the same classes, folds and random seed.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                # downloaded PTB-XL zip goes here (git-ignored)
PROCESSED_DIR = DATA_DIR / "processed"    # X100.npy + metadata CSVs (git-ignored)
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"     # one JSON per model + comparison.csv

# ---------------------------------------------------------------- data
SAMPLING_RATE = 100          # Hz (we use the 100 Hz version of PTB-XL)
N_SAMPLES = 1000             # 10 s x 100 Hz
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
ADC_GAIN = 1000.0            # raw int16 units per mV (same for every record)

# Diagnostic superclasses (multi-label: an ECG can have several)
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
CLASS_NAMES = {
    "NORM": "Normal ECG",
    "MI": "Myocardial infarction",
    "STTC": "ST/T change",
    "CD": "Conduction disturbance",
    "HYP": "Hypertrophy",
}

# One fixed colour per class, used in every figure of the project
CLASS_COLORS = {"NORM": "#2a78d6", "MI": "#eb6834", "STTC": "#1baf7a", "CD": "#eda100", "HYP": "#e87ba4"}

# Official patient-wise split recommended by the dataset authors
TRAIN_FOLDS = list(range(1, 9))   # folds 1-8
VAL_FOLD = 9
TEST_FOLD = 10                    # never used for training or tuning

SEED = 42

for _d in (PROCESSED_DIR, RAW_DIR, MODELS_DIR, FIG_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
