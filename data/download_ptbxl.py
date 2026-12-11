"""Download PTB-XL 1.0.3 and build the cache used by every notebook.

Run once, from the repository root:

    # Google Colab / Linux / Mac: download from PhysioNet (1.7 GB) and build the cache
    python data/download_ptbxl.py

    # You already have the official zip (e.g. downloaded in a browser)
    python data/download_ptbxl.py --zip "path/to/ptb-xl-1.0.3.zip"

    # You have the 'ptbxl_packed' folder made by prepare_ptbxl_for_claude.py
    # (e.g. copied to Google Drive)
    python data/download_ptbxl.py --packed "path/to/ptbxl_packed"

Result: data/processed/X100.npy (21,799 x 1000 x 12, int16) + metadata CSVs.
The raw data is NOT stored in Git (it is listed in .gitignore).
"""
import argparse
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import PROCESSED_DIR, RAW_DIR  # noqa: E402
from src.data import build_cache, cache_exists, unpack_packed  # noqa: E402

# "Download the ZIP file" link on https://physionet.org/content/ptb-xl/1.0.3/
ZIP_URLS = [
    "https://physionet.org/content/ptb-xl/get-zip/1.0.3/",
    "https://physionet.org/static/published-projects/ptb-xl/"
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip",
]


def download(dest):
    for url in ZIP_URLS:
        try:
            print(f"Downloading {url}\n  -> {dest} (about 1.7 GB, a few minutes)")

            def progress(blocks, block_size, total):
                if total > 0 and blocks % 2000 == 0:
                    print(f"  {blocks * block_size / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)

            urllib.request.urlretrieve(url, dest, reporthook=progress)
            return dest
        except Exception as e:  # try the next URL
            print(f"  failed: {e}")
    sys.exit("Download failed. Download the zip in a browser from "
             "https://physionet.org/content/ptb-xl/1.0.3/ and use --zip.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip", help="path to an already downloaded PTB-XL zip")
    p.add_argument("--packed", help="path to a 'ptbxl_packed' folder")
    p.add_argument("--force", action="store_true", help="rebuild even if the cache exists")
    args = p.parse_args()

    if cache_exists() and not args.force:
        print(f"Cache already present in {PROCESSED_DIR}. Use --force to rebuild.")
        return
    if args.packed:
        unpack_packed(args.packed)
        return
    zip_path = args.zip or os.path.join(RAW_DIR, "ptb-xl-1.0.3.zip")
    if not os.path.exists(zip_path):
        download(zip_path)
    build_cache(zip_path)


if __name__ == "__main__":
    main()
