"""
prepare_ptbxl_packed.py
---------------------------------------------------------------
Packs the PTB-XL dataset (100 Hz version) into a few compressed
parts (~12 MB each) so it can be shared (e.g. copied to Google Drive).

Needs only numpy and pandas (both included in Anaconda).

HOW TO USE (Anaconda Prompt):
    1. Download and unzip PTB-XL 1.0.3:
       https://physionet.org/content/ptb-xl/1.0.3/  ("Download the ZIP file")
    2. Run (works with the .zip itself, no need to extract it):
       python prepare_ptbxl_packed.py "C:\\path\\to\\ptb-xl-1.0.3.zip"
       or with an extracted folder:
       python prepare_ptbxl_packed.py "C:\\path\\to\\the\\unzipped\\folder"
    3. A folder "ptbxl_packed" is created next to this script.
       Share that folder (e.g. on Google Drive).

What it does:
    - reads ptbxl_database.csv and every record in records100/
      (21,799 ECGs x 1000 time steps x 12 leads, stored as int16)
    - saves them as one array, compresses it (xz) and splits it into parts
    - copies the two metadata CSV files
    - writes checksums so the copy can be verified
"""
import hashlib
import json
import lzma
import os
import re
import shutil
import sys
import time
import zipfile

import numpy as np
import pandas as pd

PART_SIZE = 12 * 1024 * 1024      # 12 MB per part
READ_CHUNK = 8 * 1024 * 1024


def find_root(path):
    """Find the folder that contains ptbxl_database.csv and records100/."""
    for dirpath, dirnames, filenames in os.walk(path):
        if "ptbxl_database.csv" in filenames and "records100" in dirnames:
            return dirpath
    sys.exit(f"ERROR: could not find ptbxl_database.csv and records100/ under {path}")


class Source:
    """Reads files either from an extracted folder or directly from the .zip."""

    def __init__(self, path):
        if path.lower().endswith(".zip"):
            self.zip = zipfile.ZipFile(path)
            names = self.zip.namelist()
            hits = [n for n in names if n.endswith("ptbxl_database.csv")]
            if not hits:
                sys.exit(f"ERROR: ptbxl_database.csv not found inside {path}")
            self.prefix = hits[0][: -len("ptbxl_database.csv")]
            self.root = path
        else:
            self.zip = None
            self.root = find_root(path)

    def read_bytes(self, rel):
        if self.zip:
            return self.zip.read(self.prefix + rel.replace("\\", "/"))
        with open(os.path.join(self.root, rel), "rb") as f:
            return f.read()

    def open_csv(self, rel):
        import io
        return io.BytesIO(self.read_bytes(rel))


def read_record(src, base):
    """Read one WFDB record (format 16) without the wfdb package."""
    text = src.read_bytes(base + ".hea").decode("utf-8", errors="replace")
    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.startswith("#")]
    first = lines[0].split()
    nsig, fs, nsamp = int(first[1]), float(first[2]), int(first[3])
    gains, baselines, leads = [], [], []
    for line in lines[1:1 + nsig]:
        parts = line.split()
        if parts[1] != "16":
            raise ValueError(f"Unexpected storage format {parts[1]} in {base}.hea")
        m = re.match(r"([-\d.eE+]+)(?:\((-?\d+)\))?", parts[2])
        gains.append(float(m.group(1)))
        adc_zero = int(parts[4]) if len(parts) > 4 else 0
        baselines.append(int(m.group(2)) if m.group(2) is not None else adc_zero)
        leads.append(parts[-1])
    raw = np.frombuffer(src.read_bytes(base + ".dat"), dtype="<i2")
    if raw.size < nsamp * nsig:
        raise ValueError(f"{base}.dat is shorter than expected")
    raw = raw[: nsamp * nsig].reshape(nsamp, nsig)
    return raw, gains, baselines, leads, fs


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(READ_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Source(sys.argv[1])
    root = src.root
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ptbxl_packed")
    os.makedirs(out, exist_ok=True)
    print(f"Dataset folder : {root}")
    print(f"Output folder  : {out}")

    db = pd.read_csv(src.open_csv("ptbxl_database.csv"), index_col="ecg_id")
    n = len(db)
    print(f"Records in ptbxl_database.csv: {n}")

    X = None
    gains_all, base_all, leads_ref, fs_ref = [], [], None, None
    t0 = time.time()
    for i, (ecg_id, fname) in enumerate(db["filename_lr"].items()):
        try:
            raw, gains, baselines, leads, fs = read_record(src, fname)
        except (FileNotFoundError, KeyError):
            sys.exit(f"ERROR: record {fname} is missing. If you used an extracted folder, the "
                     f"extraction is incomplete: run the script on the .zip file instead.")
        if X is None:
            X = np.zeros((n, raw.shape[0], raw.shape[1]), dtype=np.int16)
            leads_ref, fs_ref = leads, fs
        if raw.shape != X.shape[1:]:
            raise ValueError(f"Record {fname} has shape {raw.shape}, expected {X.shape[1:]}")
        X[i] = raw
        gains_all.append(gains)
        base_all.append(baselines)
        if (i + 1) % 2000 == 0 or i + 1 == n:
            print(f"  read {i + 1:>6}/{n} records  ({time.time() - t0:.0f}s)")

    gains_all = np.array(gains_all, dtype=np.float32)
    base_all = np.array(base_all, dtype=np.int32)
    uniform = bool((gains_all == gains_all[0, 0]).all() and (base_all == base_all[0, 0]).all())

    # 1) save the array, 2) compress it into parts
    npy_path = os.path.join(out, "X100.npy")
    np.save(npy_path, X)
    npy_sha = sha256_file(npy_path)
    del X

    for old in os.listdir(out):
        if old.startswith("X100.npy.xz.part"):
            os.remove(os.path.join(out, old))
    print("Compressing (this can take a few minutes)...")
    comp = lzma.LZMACompressor(preset=6)
    part_idx, part_file, part_written, parts = 0, None, 0, []

    def write(data):
        nonlocal part_idx, part_file, part_written
        while data:
            if part_file is None or part_written >= PART_SIZE:
                if part_file:
                    part_file.close()
                part_idx += 1
                name = f"X100.npy.xz.part{part_idx:03d}"
                parts.append(name)
                part_file = open(os.path.join(out, name), "wb")
                part_written = 0
            room = PART_SIZE - part_written
            part_file.write(data[:room])
            part_written += len(data[:room])
            data = data[room:]

    with open(npy_path, "rb") as f:
        for chunk in iter(lambda: f.read(READ_CHUNK), b""):
            write(comp.compress(chunk))
    write(comp.flush())
    part_file.close()
    os.remove(npy_path)

    np.save(os.path.join(out, "gains_baselines.npy"),
            np.stack([gains_all, base_all.astype(np.float32)], axis=-1))
    for csv in ["ptbxl_database.csv", "scp_statements.csv"]:
        with open(os.path.join(out, csv), "wb") as f:
            f.write(src.read_bytes(csv))

    meta = {
        "dataset": "PTB-XL",
        "source": os.path.basename(os.path.normpath(root)),
        "n_records": n,
        "shape": [n, 1000, 12],
        "dtype": "int16 (raw ADC units)",
        "sampling_rate_hz": fs_ref,
        "leads": leads_ref,
        "uniform_gain_and_baseline": uniform,
        "gain_adc_per_mV": float(gains_all[0, 0]) if uniform else "see gains_baselines.npy",
        "baseline": int(base_all[0, 0]) if uniform else "see gains_baselines.npy",
        "row_order": "same order as ptbxl_database.csv (ecg_id ascending)",
        "X100_npy_sha256": npy_sha,
        "parts": {p: sha256_file(os.path.join(out, p)) for p in parts},
    }
    with open(os.path.join(out, "X100_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    total = sum(os.path.getsize(os.path.join(out, p)) for p in parts)
    print(f"\nDone in {time.time() - t0:.0f}s: {len(parts)} parts, {total / 1e6:.0f} MB in total.")
    print(f"Share this folder: {out}")


if __name__ == "__main__":
    main()
