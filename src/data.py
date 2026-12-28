"""Data loading for PTB-XL: raw files -> cached numpy array -> labels -> splits.

Typical use in a notebook:

    from src.data import load_splits
    data = load_splits()                 # dict with "train", "val", "test"
    X_train, Y_train = data["train"]["X"], data["train"]["Y"]

X has shape (n_ecgs, 1000, 12): 10 s at 100 Hz, 12 leads, in millivolts,
standardised per lead with statistics computed on the training set only.
Y has shape (n_ecgs, 5): one 0/1 column per superclass (multi-label).
"""
import ast
import glob
import io
import json
import lzma
import os
import re
import zipfile

import numpy as np
import pandas as pd

from .config import (ADC_GAIN, PROCESSED_DIR, SUPERCLASSES, TEST_FOLD,
                     TRAIN_FOLDS, VAL_FOLD)

X_FILE = "X100.npy"
DB_FILE = "ptbxl_database.csv"
SCP_FILE = "scp_statements.csv"


# =====================================================================
# 1. Building the cache (run once): raw PTB-XL -> data/processed/X100.npy
# =====================================================================
class _Source:
    """Reads PTB-XL files from the official .zip or from an extracted folder."""

    def __init__(self, path):
        path = str(path)
        if path.lower().endswith(".zip"):
            self.zip = zipfile.ZipFile(path)
            hits = [n for n in self.zip.namelist() if n.endswith(DB_FILE)]
            if not hits:
                raise FileNotFoundError(f"{DB_FILE} not found inside {path}")
            self.prefix = hits[0][: -len(DB_FILE)]
        else:
            self.zip = None
            for dirpath, dirnames, filenames in os.walk(path):
                if DB_FILE in filenames and "records100" in dirnames:
                    self.root = dirpath
                    break
            else:
                raise FileNotFoundError(f"{DB_FILE} + records100/ not found under {path}")

    def read(self, rel):
        if self.zip:
            return self.zip.read(self.prefix + rel.replace("\\", "/"))
        with open(os.path.join(self.root, rel), "rb") as f:
            return f.read()


def _read_wfdb_record(src, base):
    """Read one WFDB record stored in format 16 (no wfdb package needed)."""
    header = src.read(base + ".hea").decode("utf-8", errors="replace")
    lines = [l.strip() for l in header.splitlines() if l.strip() and not l.startswith("#")]
    nsig, nsamp = int(lines[0].split()[1]), int(lines[0].split()[3])
    for line in lines[1:1 + nsig]:
        parts = line.split()
        if parts[1] != "16":
            raise ValueError(f"unexpected WFDB format {parts[1]} in {base}")
        gain = float(re.match(r"([-\d.eE+]+)", parts[2]).group(1))
        if gain != ADC_GAIN:
            raise ValueError(f"unexpected gain {gain} in {base}")
    raw = np.frombuffer(src.read(base + ".dat"), dtype="<i2")[: nsamp * nsig]
    return raw.reshape(nsamp, nsig)


def build_cache(source, out_dir=PROCESSED_DIR, verbose=True):
    """Create data/processed/ from the official PTB-XL zip or an extracted folder.

    Stores the 100 Hz ECGs as int16 (raw units, 1000 = 1 mV) in X100.npy,
    in the same row order as ptbxl_database.csv.
    """
    out_dir = os.fspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    src = _Source(source)
    db_bytes = src.read(DB_FILE)
    db = pd.read_csv(io.BytesIO(db_bytes), index_col="ecg_id")
    X = np.zeros((len(db), 1000, 12), dtype=np.int16)
    for i, fname in enumerate(db["filename_lr"]):
        X[i] = _read_wfdb_record(src, fname)
        if verbose and (i + 1) % 5000 == 0:
            print(f"  read {i + 1}/{len(db)} records")
    np.save(os.path.join(out_dir, X_FILE), X)
    with open(os.path.join(out_dir, DB_FILE), "wb") as f:
        f.write(db_bytes)
    with open(os.path.join(out_dir, SCP_FILE), "wb") as f:
        f.write(src.read(SCP_FILE))
    if verbose:
        print(f"Cache ready in {out_dir}: {X.shape}")


def unpack_packed(packed_dir, out_dir=PROCESSED_DIR):
    """Rebuild data/processed/ from the 'ptbxl_packed' folder
    (output of prepare_ptbxl_for_claude.py: X100.npy.xz.part001..., CSVs)."""
    out_dir = os.fspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    parts = sorted(glob.glob(os.path.join(packed_dir, "X100.npy.xz.part*")))
    if not parts:
        raise FileNotFoundError(f"no X100.npy.xz.part* files in {packed_dir}")
    dec = lzma.LZMADecompressor()
    print(f"Unpacking {len(parts)} parts (1-3 minutes, progress below)...", flush=True)
    with open(os.path.join(out_dir, X_FILE), "wb") as out:
        for i, p in enumerate(parts, 1):
            with open(p, "rb") as f:
                out.write(dec.decompress(f.read()))
            print(f"  part {i}/{len(parts)} done", flush=True)
    for name in (DB_FILE, SCP_FILE):
        with open(os.path.join(packed_dir, name), "rb") as f_in, \
                open(os.path.join(out_dir, name), "wb") as f_out:
            f_out.write(f_in.read())
    meta = os.path.join(packed_dir, "X100_meta.json")
    if os.path.exists(meta):
        n = json.load(open(meta))["n_records"]
        X = np.load(os.path.join(out_dir, X_FILE), mmap_mode="r")
        assert X.shape[0] == n, "unpacked array has the wrong number of records"
    print(f"Cache ready in {out_dir}")


def cache_exists(processed_dir=PROCESSED_DIR):
    return all(os.path.exists(os.path.join(processed_dir, f)) for f in (X_FILE, DB_FILE, SCP_FILE))


# =====================================================================
# 2. Metadata and labels
# =====================================================================
def load_metadata(processed_dir=PROCESSED_DIR):
    """ptbxl_database.csv with scp_codes parsed and superclass labels added."""
    db = pd.read_csv(os.path.join(processed_dir, DB_FILE), index_col="ecg_id")
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)
    scp = pd.read_csv(os.path.join(processed_dir, SCP_FILE), index_col=0)
    diag = scp[scp["diagnostic"] == 1]
    code_to_class = diag["diagnostic_class"].to_dict()

    # A record gets a superclass if ANY of its diagnostic statements belongs to it
    # (same aggregation as the PTB-XL benchmark of Strodthoff et al., 2021).
    db["superclasses"] = db["scp_codes"].apply(
        lambda codes: sorted({code_to_class[c] for c in codes if c in code_to_class}))
    db["n_labels"] = db["superclasses"].str.len()
    return db


def multi_hot(db, classes=SUPERCLASSES):
    """(n, 5) 0/1 matrix in the order of `classes`."""
    Y = np.zeros((len(db), len(classes)), dtype=np.float32)
    for j, c in enumerate(classes):
        Y[:, j] = db["superclasses"].apply(lambda s: c in s).values
    return Y


def load_signals(processed_dir=PROCESSED_DIR, mmap=False):
    """Raw int16 array (n, 1000, 12) in the row order of ptbxl_database.csv."""
    return np.load(os.path.join(processed_dir, X_FILE), mmap_mode="r" if mmap else None)


# =====================================================================
# 3. Pre-processing
# =====================================================================
class LeadStandardizer:
    """Zero mean / unit variance per lead, fitted on training data only."""

    def fit(self, X):
        # One lead at a time, accumulated in float64 (float32 loses precision over
        # ~17 million values per lead; a full float64 copy would need ~1.6 GB).
        c = X.shape[-1]
        mean, std = np.zeros(c), np.zeros(c)
        for j in range(c):
            lead = X[..., j].astype(np.float64)
            mean[j], std[j] = lead.mean(), lead.std()
        self.mean_ = mean.reshape(1, 1, c).astype(np.float32)
        self.std_ = (std + 1e-6).reshape(1, 1, c).astype(np.float32)
        return self

    def transform(self, X, inplace=False):
        out = X if inplace else X.astype(np.float32, copy=True)
        out -= self.mean_
        out /= self.std_
        return out

    def to_dict(self):
        """Save these numbers with a model: the app must use the same scaling."""
        return {"mean": self.mean_.ravel().tolist(), "std": self.std_.ravel().tolist()}


# =====================================================================
# 4. One call to get train / val / test
# =====================================================================
def load_splits(processed_dir=PROCESSED_DIR, drop_unlabeled=True, standardize=True):
    """Return {"train","val","test"} -> {"X","Y","meta"} plus the fitted scaler.

    - Official patient-wise split: folds 1-8 train, 9 validation, 10 test.
    - drop_unlabeled: remove the ECGs without any diagnostic superclass
      (411 records), as in the PTB-XL benchmark.
    - X is converted to millivolts, then standardised per lead with
      training-set statistics (no information from val/test is used).
    """
    db = load_metadata(processed_dir)
    X_all = load_signals(processed_dir, mmap=True)   # read from disk split by split (low memory)
    Y_all = multi_hot(db)

    keep = (db["n_labels"] > 0).values if drop_unlabeled else np.ones(len(db), bool)
    folds = db["strat_fold"].values
    masks = {
        "train": keep & np.isin(folds, TRAIN_FOLDS),
        "val": keep & (folds == VAL_FOLD),
        "test": keep & (folds == TEST_FOLD),
    }
    out = {}
    for name, m in masks.items():
        X = X_all[np.where(m)[0]].astype(np.float32)
        X *= 1.0 / ADC_GAIN                                  # in place: raw units -> millivolts
        out[name] = {"X": X, "Y": Y_all[m], "meta": db[m].copy()}
    scaler = None
    if standardize:
        scaler = LeadStandardizer().fit(out["train"]["X"])
        for name in ("train", "val", "test"):
            scaler.transform(out[name]["X"], inplace=True)
    out["scaler"] = scaler

    # Safety check: no patient may appear in two splits
    pats = {k: set(out[k]["meta"]["patient_id"]) for k in ("train", "val", "test")}
    assert not (pats["train"] & pats["test"]) and not (pats["train"] & pats["val"]), \
        "patient overlap between splits"
    return out
