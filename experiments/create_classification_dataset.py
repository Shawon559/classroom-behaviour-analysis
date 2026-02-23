"""
Create Classification Dataset from YOLO Bounding Boxes
======================================================

Crops each bounding box from images to create individual samples
for image classification (flat and hierarchical).

Output structure:
- data/classification/train/{class_name}/image_001.jpg
- data/classification/val/{class_name}/image_001.jpg
"""

import os
import shutil
from pathlib import Path
from PIL import Image
import json
from collections import defaultdict

# Class mapping from YOLO unified dataset
YOLO_CLASSES = {
    0: 'student_hand-raising',
    1: 'student_read',
    2: 'student_write',
    3: 'student_stand',
    4: 'student_talk',
    5: 'student_discuss',
    6: 'teacher_talk',
    7: 'teacher_guide',
    8: 'teacher_answer',
    9: 'teacher_blackboard-writing',
    10: 'teacher_teacher',
    11: 'environment_blackboard',
    12: 'environment_screen',
    13: 'teacher_screen-writing',
}

# Paper classes only (for fair comparison)
PAPER_CLASSES = {
    0: 'student_hand-raising',
    1: 'student_read',
    2: 'student_write',
    6: 'teacher_talk',
    7: 'teacher_guide',
    8: 'teacher_answer',
    9: 'teacher_blackboard-writing',
    11: 'environment_blackboard',
    12: 'environment_screen',
}

# Hierarchy mapping
HIERARCHY = {
    'student_hand-raising': {'role': 'student', 'action': 'hand-raising'},
    'student_read': {'role': 'student', 'action': 'read'},
    'student_write': {'role': 'student', 'action': 'write'},
    'student_stand': {'role': 'student', 'action': 'stand'},
    'student_talk': {'role': 'student', 'action': 'talk'},
    'student_discuss': {'role': 'student', 'action': 'discuss'},
    'teacher_talk': {'role': 'teacher', 'action': 'talk'},
    'teacher_guide': {'role': 'teacher', 'action': 'guide'},
    'teacher_answer': {'role': 'teacher', 'action': 'answer'},
    'teacher_blackboard-writing': {'role': 'teacher', 'action': 'blackboard-writing'},
    'teacher_teacher': {'role': 'teacher', 'action': 'teacher'},
    'teacher_screen-writing': {'role': 'teacher', 'action': 'screen-writing'},
    'environment_blackboard': {'role': 'environment', 'action': 'blackboard'},
    'environment_screen': {'role': 'environment', 'action': 'screen'},
}


def crop_bbox(image, bbox, padding=0.1):
    """
    Crop bounding box from image with optional padding.

    Args:
        image: PIL Image
        bbox: (x_center, y_center, width, height) in normalized coords
        padding: Extra padding around bbox (fraction of bbox size)

    Returns:
        Cropped PIL Image or None if invalid
    """
    img_w, img_h = image.size
    x_center, y_center, w, h = bbox

    # Skip invalid bboxes
    if w <= 0 or h <= 0 or x_center < 0 or y_center < 0:
        return None

    # Convert to pixel coordinates
    x_center *= img_w
    y_center *= img_h
    w *= img_w
    h *= img_h

    # Skip if bbox is too small
    if w < 1 or h < 1:
        return None

    # Add padding
    pad_w = w * padding
    pad_h = h * padding

    # Calculate box coordinates
    x1 = max(0, int(x_center - w/2 - pad_w))
    y1 = max(0, int(y_center - h/2 - pad_h))
    x2 = min(img_w, int(x_center + w/2 + pad_w))
    y2 = min(img_h, int(y_center + h/2 + pad_h))

    # Ensure valid crop region
    if x2 <= x1 or y2 <= y1:
        print(f"    WARNING: Invalid crop region x1={x1}, x2={x2}, y1={y1}, y2={y2} from bbox={bbox}")
        return None

    # Crop
    cropped = image.crop((x1, y1, x2, y2))
    return cropped


def create_classification_dataset(src_base, dst_base, use_paper_classes=True, min_size=32):
    """
    Create classification dataset from YOLO detection dataset.

    Args:
        src_base: Path to yolo_unified dataset
        dst_base: Output path for classification dataset
        use_paper_classes: Only use classes from the paper (9 classes)
        min_size: Minimum crop size (skip tiny boxes)
    """

    src_base = Path(src_base)
    dst_base = Path(dst_base)

    # Choose class mapping
    class_map = PAPER_CLASSES if use_paper_classes else YOLO_CLASSES
    valid_classes = set(class_map.keys())

    print(f"Creating classification dataset...")
    print(f"  Source: {src_base}")
    print(f"  Output: {dst_base}")
    print(f"  Classes: {len(class_map)} ({'paper' if use_paper_classes else 'all'})")

    # Clean output directory
    if dst_base.exists():
        shutil.rmtree(dst_base)

    stats = defaultdict(lambda: defaultdict(int))
    total_crops = 0
    skipped_tiny = 0
    skipped_class = 0

    for split in ['train', 'val']:
        print(f"\nProcessing {split}...")

        img_dir = src_base / 'images' / split
        lbl_dir = src_base / 'labels' / split

        # Create output directories for each class
        for class_name in class_map.values():
            (dst_base / split / class_name).mkdir(parents=True, exist_ok=True)

        # Process each label file
        label_files = list(lbl_dir.glob('*.txt'))

        for i, lbl_file in enumerate(label_files):
            if (i + 1) % 500 == 0:
                print(f"  Processed {i+1}/{len(label_files)} images...")

            # Find corresponding image
            img_name = lbl_file.stem
            img_path = None
            for ext in ['.jpg', '.png', '.jpeg']:
                candidate = img_dir / f"{img_name}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break

            if img_path is None:
                continue

            # Load image
            try:
                image = Image.open(img_path).convert('RGB')
            except Exception as e:
                print(f"  Error loading {img_path}: {e}")
                continue

            # Read bounding boxes
            with open(lbl_file, 'r') as f:
                lines = f.readlines()

            for box_idx, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                class_id = int(parts[0])

                # Skip if not in our class set
                if class_id not in valid_classes:
                    skipped_class += 1
                    continue

                # Parse bbox
                bbox = tuple(map(float, parts[1:5]))

                # Crop
                cropped = crop_bbox(image, bbox, padding=0.1)

                # Skip invalid crops
                if cropped is None:
                    skipped_tiny += 1
                    continue

                # Skip tiny crops
                if cropped.width < min_size or cropped.height < min_size:
                    skipped_tiny += 1
                    continue

                # Get class name
                class_name = class_map[class_id]

                # Save cropped image
                out_name = f"{img_name}_box{box_idx}.jpg"
                out_path = dst_base / split / class_name / out_name
                cropped.save(out_path, quality=95)

                stats[split][class_name] += 1
                total_crops += 1

    # Print statistics
    print("\n" + "="*60)
    print("DATASET CREATED")
    print("="*60)

    print(f"\nTotal cropped samples: {total_crops:,}")
    print(f"Skipped (too small): {skipped_tiny:,}")
    print(f"Skipped (wrong class): {skipped_class:,}")

    print("\nPer-class distribution:")
    print(f"{'Class':<30} {'Train':>8} {'Val':>8} {'Total':>8}")
    print("-"*60)

    all_classes = sorted(set(list(stats['train'].keys()) + list(stats['val'].keys())))
    for class_name in all_classes:
        train_n = stats['train'][class_name]
        val_n = stats['val'][class_name]
        print(f"{class_name:<30} {train_n:>8,} {val_n:>8,} {train_n+val_n:>8,}")

    print("-"*60)
    train_total = sum(stats['train'].values())
    val_total = sum(stats['val'].values())
    print(f"{'TOTAL':<30} {train_total:>8,} {val_total:>8,} {train_total+val_total:>8,}")

    # Save metadata
    metadata = {
        'classes': list(class_map.values()),
        'num_classes': len(class_map),
        'hierarchy': {k: v for k, v in HIERARCHY.items() if k in class_map.values()},
        'stats': {
            'train': dict(stats['train']),
            'val': dict(stats['val']),
        },
        'roles': ['student', 'teacher', 'environment'],
        'actions_per_role': {
            'student': [a for c, h in HIERARCHY.items() if h['role'] == 'student' and c in class_map.values() for a in [h['action']]],
            'teacher': [a for c, h in HIERARCHY.items() if h['role'] == 'teacher' and c in class_map.values() for a in [h['action']]],
            'environment': [a for c, h in HIERARCHY.items() if h['role'] == 'environment' and c in class_map.values() for a in [h['action']]],
        }
    }

    with open(dst_base / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nMetadata saved to: {dst_base / 'metadata.json'}")
    print("="*60)

    return stats


if __name__ == '__main__':
    project_root = Path(__file__).parent.parent

    src = project_root / 'data' / 'yolo_unified'
    dst = project_root / 'data' / 'classification'

    print("="*60)
    print("CREATE CLASSIFICATION DATASET")
    print("="*60)
    print("\nThis will crop bounding boxes from the YOLO dataset")
    print("to create individual samples for classification.")
    print(f"\nSource: {src}")
    print(f"Output: {dst}")
    print("="*60)

    # Use ALL 14 classes (not just paper's 9)
    # This is our own experiment, not a paper replication
    create_classification_dataset(src, dst, use_paper_classes=False)

    print("\nDone! You can now train classification models on this dataset.")
