"""
Build Unified Classification Dataset from Local SCB-Dataset Sub-Datasets
=========================================================================

Source: /Users/shawon/Downloads/Tinmaj Paper/SCB-Dataset/
Output: data/classification/{train,val}/{class_name}/

Sub-dataset → class mapping (verified from YAML files and annotation counts):
  SCB5-Handrise-Read-write-2024-9-17  : [hand-raising, read, write]
  SCB5-Stand-2024-9-17                : [stand]            → student_stand
  SCB5-Talk-2024-9-17                 : [talk]             → student_talk
  SCB5-Discuss-2024-9-17              : [discuss]          → student_discuss
  SCB5-Talk-Teacher-Behavior-2024-9-17: [talk, guide, answer, On-stage interaction, blackboard-writing]
  SCB5-Teacher-2024-9-17              : [teacher]          → teacher_teacher
  SCB5-Teacher-Behavior-2024-9-17     : [guide, answer, On-stage interaction, blackboard-writing]
  SCB5-BlackBoard-Sreen-Teacher       : class 2 only       → teacher_screen-writing
  SCB5-BlackBoard-Screen              : skip (environment)

Usage:
    python experiments/build_unified_dataset.py
"""

import sys
from pathlib import Path
from PIL import Image
from collections import defaultdict

PROJECT_ROOT = Path(__file__).parent.parent
LOCAL_DATA   = Path('/Users/shawon/Downloads/Tinmaj Paper/SCB-Dataset')
CLASS_DIR    = PROJECT_ROOT / 'data' / 'classification'

# The 12 target classes
VALID_CLASSES = {
    'student_discuss', 'student_hand-raising', 'student_read',
    'student_stand',   'student_talk',          'student_write',
    'teacher_answer',  'teacher_blackboard-writing', 'teacher_guide',
    'teacher_screen-writing', 'teacher_talk',   'teacher_teacher',
}

# Each entry: (sub_dataset_dir, {class_id: canonical_name, ...})
# class_id = None means skip
SUB_DATASETS = [
    ('SCB5-Handrise-Read-write-2024-9-17', {
        0: 'student_hand-raising',
        1: 'student_read',
        2: 'student_write',
    }),
    ('SCB5-Stand-2024-9-17', {
        0: 'student_stand',
    }),
    ('SCB5-Talk-2024-9-17', {
        0: 'student_talk',
    }),
    ('SCB5-Discuss-2024-9-17', {
        0: 'student_discuss',
    }),
    ('SCB5-Talk-Teacher-Behavior-2024-9-17', {
        0: 'teacher_talk',
        1: 'teacher_guide',
        2: 'teacher_answer',
        3: 'teacher_teacher',      # On-stage interaction
        4: 'teacher_blackboard-writing',
    }),
    ('SCB5-Teacher-2024-9-17', {
        0: 'teacher_teacher',
    }),
    ('SCB5-Teacher-Behavior-2024-9-17', {
        0: 'teacher_guide',
        1: 'teacher_answer',
        2: 'teacher_teacher',      # On-stage interaction
        3: 'teacher_blackboard-writing',
    }),
    ('SCB5-BlackBoard-Sreen-Teacher', {
        # 0, 1 are environment/unknown — skip
        2: 'teacher_screen-writing',  # confirmed: ~4,011 crops matches paper
    }),
    # SCB5-BlackBoard-Screen: all environment classes, skip entirely
]


def crop_bbox(image, bbox, padding=0.1, min_size=32):
    """Crop bounding box with padding. Returns None if invalid."""
    img_w, img_h = image.size
    x_c, y_c, w, h = bbox

    if w <= 0 or h <= 0:
        return None

    x_c, y_c, w, h = x_c * img_w, y_c * img_h, w * img_w, h * img_h
    if w < 1 or h < 1:
        return None

    pw, ph = w * padding, h * padding
    x1 = max(0, int(x_c - w/2 - pw))
    y1 = max(0, int(y_c - h/2 - ph))
    x2 = min(img_w, int(x_c + w/2 + pw))
    y2 = min(img_h, int(y_c + h/2 + ph))

    if x2 <= x1 or y2 <= y1:
        return None

    cropped = image.crop((x1, y1, x2, y2))
    if cropped.width < min_size or cropped.height < min_size:
        return None
    return cropped


def process_sub_dataset(dataset_dir, class_map, out_base):
    """
    Crop bounding boxes from one sub-dataset and save to class folders.

    dataset_dir : Path to sub-dataset root (contains images/ and labels/)
    class_map   : {int class_id -> canonical class name}
    out_base    : data/classification/
    """
    stats = defaultdict(int)

    for split in ['train', 'val']:
        img_dir = dataset_dir / 'images' / split
        lbl_dir = dataset_dir / 'labels' / split

        if not img_dir.is_dir() or not lbl_dir.is_dir():
            print(f"    WARNING: missing {split} split in {dataset_dir.name}", flush=True)
            continue

        label_files = sorted(lbl_dir.glob('*.txt'))
        print(f"    {split}: {len(label_files)} label files", flush=True)

        for lbl_file in label_files:
            # Find corresponding image
            img_path = None
            for ext in ['.jpg', '.png', '.jpeg']:
                candidate = img_dir / f"{lbl_file.stem}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break
            if img_path is None:
                continue

            try:
                image = Image.open(img_path).convert('RGB')
            except Exception:
                continue

            with open(lbl_file) as f:
                lines = f.readlines()

            for box_idx, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                cls_id = int(parts[0])
                canonical = class_map.get(cls_id)
                if canonical is None:
                    continue  # skip unmapped / environment class

                bbox = tuple(map(float, parts[1:5]))
                cropped = crop_bbox(image, bbox)
                if cropped is None:
                    continue

                out_path = out_base / split / canonical
                out_path.mkdir(parents=True, exist_ok=True)
                out_file = out_path / f"{lbl_file.stem}_box{box_idx}.jpg"
                cropped.save(out_file, quality=95)
                stats[f"{split}/{canonical}"] += 1

    return stats


def main():
    print("=" * 60, flush=True)
    print("  BUILD UNIFIED CLASSIFICATION DATASET", flush=True)
    print("=" * 60, flush=True)

    # Skip if already built
    if CLASS_DIR.exists():
        n = len(list(CLASS_DIR.rglob('*.jpg')))
        if n > 10000:
            print(f"Classification dataset already exists ({n:,} images). Skipping.", flush=True)
            return

    CLASS_DIR.mkdir(parents=True, exist_ok=True)
    all_stats = defaultdict(int)

    for ds_name, class_map in SUB_DATASETS:
        ds_dir = LOCAL_DATA / ds_name
        if not ds_dir.is_dir():
            print(f"\nWARNING: sub-dataset not found: {ds_dir}", flush=True)
            continue

        print(f"\n[{ds_name}]", flush=True)
        print(f"  Class map: {class_map}", flush=True)

        stats = process_sub_dataset(ds_dir, class_map, CLASS_DIR)
        total = sum(stats.values())
        print(f"  Cropped {total:,} images.", flush=True)
        for k, v in stats.items():
            all_stats[k] += v

    # Summary
    print("\n" + "=" * 60, flush=True)
    print("DATASET BUILT — Summary", flush=True)
    print("=" * 60, flush=True)

    class_totals = defaultdict(lambda: defaultdict(int))
    for key, count in all_stats.items():
        split, cls = key.split('/', 1)
        class_totals[cls][split] += count

    print(f"{'Class':<35} {'Train':>8} {'Val':>8} {'Total':>8}", flush=True)
    print("-" * 60, flush=True)
    grand_train = grand_val = 0
    for cls in sorted(class_totals.keys()):
        tr = class_totals[cls]['train']
        va = class_totals[cls]['val']
        grand_train += tr
        grand_val   += va
        print(f"{cls:<35} {tr:>8,} {va:>8,} {tr+va:>8,}", flush=True)
    print("-" * 60, flush=True)
    print(f"{'TOTAL':<35} {grand_train:>8,} {grand_val:>8,} {grand_train+grand_val:>8,}", flush=True)

    missing = VALID_CLASSES - set(class_totals.keys())
    if missing:
        print(f"\nWARNING: Missing classes: {sorted(missing)}", flush=True)
    else:
        print(f"\nAll 12 target classes present.", flush=True)

    print(f"\nDataset saved to: {CLASS_DIR}", flush=True)


if __name__ == '__main__':
    main()
