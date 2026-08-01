"""
Full Setup & Run Pipeline
==========================
Runs after YOLO.zip is downloaded.

Steps:
  1. Unzip YOLO.zip  →  data/yolo_unified/
  2. Verify expected directory structure
  3. Create classification dataset (crop bounding boxes)
  4. Run 5-seed experiment

Usage:
    python setup_and_run.py
"""

import os
import sys
import json
import time
import shutil
import zipfile
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
DATA_RAW     = PROJECT_ROOT / 'data' / 'raw'
YOLO_ZIP     = DATA_RAW / 'YOLO.zip'
YOLO_DIR     = PROJECT_ROOT / 'data' / 'yolo_unified'
CLASS_DIR    = PROJECT_ROOT / 'data' / 'classification'


# ── helpers ────────────────────────────────────────────────────────────────

def banner(msg: str):
    print("\n" + "=" * 60, flush=True)
    print(f"  {msg}", flush=True)
    print("=" * 60, flush=True)


def run(cmd, **kw):
    """Run a subprocess command, stream output."""
    print(f"  $ {' '.join(str(c) for c in cmd)}", flush=True)
    result = subprocess.run(cmd, **kw)
    if result.returncode != 0:
        print(f"  ERROR: command failed with exit code {result.returncode}", flush=True)
        sys.exit(1)
    return result


# ── step 1 : unzip ──────────────────────────────────────────────────────────

def unzip_dataset():
    banner("Step 1 — Unzip YOLO.zip")

    if not YOLO_ZIP.exists():
        # Also check the HuggingFace local_dir location (flat)
        alt = DATA_RAW / 'YOLO.zip'
        if not alt.exists():
            print(f"ERROR: {YOLO_ZIP} not found.", flush=True)
            print("Make sure the download finished successfully.", flush=True)
            sys.exit(1)

    zip_size = YOLO_ZIP.stat().st_size / (1024 ** 3)
    print(f"  Zip size: {zip_size:.2f} GB", flush=True)

    if YOLO_DIR.exists():
        print(f"  {YOLO_DIR} already exists — skipping unzip.", flush=True)
        return

    print(f"  Extracting to {YOLO_DIR} …", flush=True)
    t0 = time.time()

    with zipfile.ZipFile(YOLO_ZIP, 'r') as zf:
        members = zf.namelist()
        # Detect top-level directory inside zip
        top_dirs = set(m.split('/')[0] for m in members if '/' in m)
        print(f"  Top-level entries: {list(top_dirs)[:5]}", flush=True)

        # Extract everything to a temp location first
        tmp_dir = PROJECT_ROOT / 'data' / '_unzip_tmp'
        zf.extractall(tmp_dir)

    # Find the directory that contains images/ and labels/
    yolo_src = _find_yolo_root(tmp_dir)
    if yolo_src is None:
        print(f"ERROR: Could not find images/ + labels/ inside the zip.", flush=True)
        print(f"  Contents of {tmp_dir}:", flush=True)
        for p in tmp_dir.rglob('*'):
            if p.is_dir():
                print(f"    {p.relative_to(tmp_dir)}/", flush=True)
        sys.exit(1)

    # Move to final location
    shutil.move(str(yolo_src), str(YOLO_DIR))
    shutil.rmtree(tmp_dir, ignore_errors=True)

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s  →  {YOLO_DIR}", flush=True)


def _find_yolo_root(base: Path) -> Path:
    """Walk base to find a directory containing both images/ and labels/."""
    # Check base itself
    if (base / 'images').is_dir() and (base / 'labels').is_dir():
        return base
    # Check one level deep
    for child in base.iterdir():
        if child.is_dir():
            if (child / 'images').is_dir() and (child / 'labels').is_dir():
                return child
    return None


# ── step 2 : verify structure ───────────────────────────────────────────────

def verify_structure():
    banner("Step 2 — Verify dataset structure")

    for split in ['train', 'val']:
        img_dir = YOLO_DIR / 'images' / split
        lbl_dir = YOLO_DIR / 'labels' / split
        if not img_dir.is_dir():
            print(f"ERROR: {img_dir} not found!", flush=True)
            sys.exit(1)
        if not lbl_dir.is_dir():
            print(f"ERROR: {lbl_dir} not found!", flush=True)
            sys.exit(1)
        n_imgs  = len(list(img_dir.glob('*.*')))
        n_lbls  = len(list(lbl_dir.glob('*.txt')))
        print(f"  {split}: {n_imgs} images, {n_lbls} label files", flush=True)

    print("  Structure OK.", flush=True)


# ── step 3 : create classification dataset ──────────────────────────────────

def create_classification_dataset():
    banner("Step 3 — Create classification dataset")

    if CLASS_DIR.exists() and any(CLASS_DIR.rglob('*.jpg')):
        n = len(list(CLASS_DIR.rglob('*.jpg')))
        print(f"  Already exists ({n:,} jpg files) — skipping.", flush=True)
        return

    # Patch the script's src path and call it
    script = PROJECT_ROOT / 'experiments' / 'create_classification_dataset.py'
    run([sys.executable, str(script)],
        env={**os.environ, 'PYTHONPATH': str(PROJECT_ROOT)},
        cwd=str(PROJECT_ROOT))


# ── step 4 : run 5-seed experiment ──────────────────────────────────────────

def run_seed_experiment():
    banner("Step 4 — Run 5-seed experiment")

    script = PROJECT_ROOT / 'experiments' / 'seed_experiment.py'
    run([sys.executable, str(script)],
        env={**os.environ, 'PYTHONPATH': str(PROJECT_ROOT)},
        cwd=str(PROJECT_ROOT))


# ── main ────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    t_start = time.time()

    unzip_dataset()
    verify_structure()
    create_classification_dataset()
    run_seed_experiment()

    total = (time.time() - t_start) / 3600
    banner(f"ALL DONE — Total elapsed: {total:.2f} hours")
