"""
Prepare Hierarchical Dataset from YOLO Unified Dataset

Converts 14-class flat labels to hierarchical structure:
- Stage 1: Role detection (student=0, teacher=1, environment=2)
- Stage 2: Behavior classification per role

Original classes:
  0: student_hand-raising  → role=0 (student), behavior=0
  1: student_read          → role=0 (student), behavior=1
  2: student_write         → role=0 (student), behavior=2
  3: student_stand         → role=0 (student), behavior=3
  4: student_talk          → role=0 (student), behavior=4
  5: student_discuss       → role=0 (student), behavior=5
  6: teacher_talk          → role=1 (teacher), behavior=0
  7: teacher_guide         → role=1 (teacher), behavior=1
  8: teacher_answer        → role=1 (teacher), behavior=2
  9: teacher_blackboard-writing → role=1 (teacher), behavior=3
  10: teacher_teacher      → role=1 (teacher), behavior=4
  13: teacher_screen-writing → role=1 (teacher), behavior=5
  11: environment_blackboard → role=2 (environment), behavior=0
  12: environment_screen   → role=2 (environment), behavior=1
"""

import os
import shutil
from pathlib import Path

# Mapping from original class to (role, behavior)
CLASS_TO_HIERARCHY = {
    0: (0, 0),   # student_hand-raising
    1: (0, 1),   # student_read
    2: (0, 2),   # student_write
    3: (0, 3),   # student_stand
    4: (0, 4),   # student_talk
    5: (0, 5),   # student_discuss
    6: (1, 0),   # teacher_talk
    7: (1, 1),   # teacher_guide
    8: (1, 2),   # teacher_answer
    9: (1, 3),   # teacher_blackboard-writing
    10: (1, 4),  # teacher_teacher
    13: (1, 5),  # teacher_screen-writing
    11: (2, 0),  # environment_blackboard
    12: (2, 1),  # environment_screen
}

ROLE_NAMES = ['student', 'teacher', 'environment']

BEHAVIOR_NAMES = {
    0: ['hand-raising', 'read', 'write', 'stand', 'talk', 'discuss'],  # student behaviors
    1: ['talk', 'guide', 'answer', 'blackboard-writing', 'teacher', 'screen-writing'],  # teacher behaviors
    2: ['blackboard', 'screen'],  # environment
}


def create_role_detection_dataset(src_base, dst_base):
    """
    Create Stage 1 dataset: Role Detection (3 classes)
    Converts all 14 classes to just: student(0), teacher(1), environment(2)
    """
    print("="*60)
    print("Creating ROLE DETECTION dataset (3 classes)")
    print("="*60)

    if os.path.exists(dst_base):
        shutil.rmtree(dst_base)

    stats = {'student': 0, 'teacher': 0, 'environment': 0}

    for split in ['train', 'val']:
        src_img_dir = Path(src_base) / 'images' / split
        src_lbl_dir = Path(src_base) / 'labels' / split
        dst_img_dir = Path(dst_base) / 'images' / split
        dst_lbl_dir = Path(dst_base) / 'labels' / split

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        label_files = list(src_lbl_dir.glob('*.txt'))
        print(f"\nProcessing {split}: {len(label_files)} files...")

        for lbl_file in label_files:
            # Read original labels
            with open(lbl_file, 'r') as f:
                lines = f.readlines()

            # Convert to role-only labels
            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    orig_class = int(parts[0])
                    if orig_class in CLASS_TO_HIERARCHY:
                        role, _ = CLASS_TO_HIERARCHY[orig_class]
                        # Keep same bbox, just change class to role
                        new_line = f"{role} {' '.join(parts[1:])}\n"
                        new_lines.append(new_line)
                        stats[ROLE_NAMES[role]] += 1

            if new_lines:
                # Write new label file
                dst_lbl_file = dst_lbl_dir / lbl_file.name
                with open(dst_lbl_file, 'w') as f:
                    f.writelines(new_lines)

                # Copy corresponding image
                img_name = lbl_file.stem
                for ext in ['.jpg', '.png', '.jpeg']:
                    src_img = src_img_dir / f"{img_name}{ext}"
                    if src_img.exists():
                        shutil.copy(src_img, dst_img_dir / f"{img_name}{ext}")
                        break

    # Create data.yaml
    yaml_content = f"""names:
  0: student
  1: teacher
  2: environment
nc: 3
path: {os.path.abspath(dst_base)}
train: images/train
val: images/val
"""
    with open(Path(dst_base) / 'data.yaml', 'w') as f:
        f.write(yaml_content)

    print(f"\nRole Detection Dataset created at: {dst_base}")
    print(f"Class distribution:")
    for role, count in stats.items():
        print(f"  {role}: {count:,} boxes")

    return Path(dst_base) / 'data.yaml'


def create_behavior_classification_crops(src_base, dst_base):
    """
    Create Stage 2 dataset: Cropped images for behavior classification
    This extracts bounding box crops and saves them with behavior labels
    """
    print("\n" + "="*60)
    print("Creating BEHAVIOR CLASSIFICATION dataset (crops)")
    print("="*60)

    # This would require actually cropping images based on bboxes
    # For now, we'll use the detection approach for behavior too
    # (detect specific behaviors within each role)

    print("Note: For quick experiment, we'll use detection-based approach")
    print("Full crop-based classification can be implemented later")


def create_flat_comparison_dataset(src_base, dst_base, use_mini=False, mini_size=2000):
    """
    Create flat 14-class dataset (or mini version for quick testing)
    """
    print("\n" + "="*60)
    print(f"Creating FLAT 14-CLASS dataset {'(MINI)' if use_mini else ''}")
    print("="*60)

    if os.path.exists(dst_base):
        shutil.rmtree(dst_base)

    import random

    for split in ['train', 'val']:
        src_img_dir = Path(src_base) / 'images' / split
        src_lbl_dir = Path(src_base) / 'labels' / split
        dst_img_dir = Path(dst_base) / 'images' / split
        dst_lbl_dir = Path(dst_base) / 'labels' / split

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        label_files = list(src_lbl_dir.glob('*.txt'))

        if use_mini:
            n_samples = mini_size if split == 'train' else mini_size // 4
            label_files = random.sample(label_files, min(n_samples, len(label_files)))

        print(f"Processing {split}: {len(label_files)} files...")

        for lbl_file in label_files:
            # Copy label
            shutil.copy(lbl_file, dst_lbl_dir / lbl_file.name)

            # Copy image
            img_name = lbl_file.stem
            for ext in ['.jpg', '.png', '.jpeg']:
                src_img = src_img_dir / f"{img_name}{ext}"
                if src_img.exists():
                    shutil.copy(src_img, dst_img_dir / f"{img_name}{ext}")
                    break

    # Create data.yaml
    yaml_content = f"""names:
  0: student_hand-raising
  1: student_read
  2: student_write
  3: student_stand
  4: student_talk
  5: student_discuss
  6: teacher_talk
  7: teacher_guide
  8: teacher_answer
  9: teacher_blackboard-writing
  10: teacher_teacher
  11: environment_blackboard
  12: environment_screen
  13: teacher_screen-writing
nc: 14
path: {os.path.abspath(dst_base)}
train: images/train
val: images/val
"""
    with open(Path(dst_base) / 'data.yaml', 'w') as f:
        f.write(yaml_content)

    print(f"Flat dataset created at: {dst_base}")
    return Path(dst_base) / 'data.yaml'


def create_role_mini_dataset(src_base, dst_base, mini_size=2000):
    """
    Create mini version of role detection dataset for quick testing
    """
    print("\n" + "="*60)
    print("Creating MINI ROLE DETECTION dataset")
    print("="*60)

    if os.path.exists(dst_base):
        shutil.rmtree(dst_base)

    import random
    stats = {'student': 0, 'teacher': 0, 'environment': 0}

    for split in ['train', 'val']:
        src_img_dir = Path(src_base) / 'images' / split
        src_lbl_dir = Path(src_base) / 'labels' / split
        dst_img_dir = Path(dst_base) / 'images' / split
        dst_lbl_dir = Path(dst_base) / 'labels' / split

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        label_files = list(src_lbl_dir.glob('*.txt'))

        n_samples = mini_size if split == 'train' else mini_size // 4
        label_files = random.sample(label_files, min(n_samples, len(label_files)))

        print(f"Processing {split}: {len(label_files)} files...")

        for lbl_file in label_files:
            with open(lbl_file, 'r') as f:
                lines = f.readlines()

            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    orig_class = int(parts[0])
                    if orig_class in CLASS_TO_HIERARCHY:
                        role, _ = CLASS_TO_HIERARCHY[orig_class]
                        new_line = f"{role} {' '.join(parts[1:])}\n"
                        new_lines.append(new_line)
                        stats[ROLE_NAMES[role]] += 1

            if new_lines:
                dst_lbl_file = dst_lbl_dir / lbl_file.name
                with open(dst_lbl_file, 'w') as f:
                    f.writelines(new_lines)

                img_name = lbl_file.stem
                for ext in ['.jpg', '.png', '.jpeg']:
                    src_img = src_img_dir / f"{img_name}{ext}"
                    if src_img.exists():
                        shutil.copy(src_img, dst_img_dir / f"{img_name}{ext}")
                        break

    yaml_content = f"""names:
  0: student
  1: teacher
  2: environment
nc: 3
path: {os.path.abspath(dst_base)}
train: images/train
val: images/val
"""
    with open(Path(dst_base) / 'data.yaml', 'w') as f:
        f.write(yaml_content)

    print(f"\nMini Role Detection Dataset created at: {dst_base}")
    print(f"Class distribution:")
    for role, count in stats.items():
        print(f"  {role}: {count:,} boxes")

    return Path(dst_base) / 'data.yaml'


if __name__ == '__main__':
    src_base = './data/yolo_unified'

    # Create all datasets
    print("\n" + "="*70)
    print("PREPARING ALL DATASETS FOR EXPERIMENTS")
    print("="*70)

    # 1. Mini datasets for quick experiments
    print("\n[1/4] Creating mini flat dataset...")
    create_flat_comparison_dataset(src_base, './data/flat_mini', use_mini=True, mini_size=2000)

    print("\n[2/4] Creating mini role detection dataset...")
    create_role_mini_dataset(src_base, './data/role_mini', mini_size=2000)

    # 3. Full datasets for final training
    print("\n[3/4] Creating full role detection dataset...")
    create_role_detection_dataset(src_base, './data/role_full')

    print("\n[4/4] Full flat dataset already exists at ./data/yolo_unified")

    print("\n" + "="*70)
    print("ALL DATASETS PREPARED!")
    print("="*70)
    print("\nDatasets created:")
    print("  ./data/flat_mini     - Mini 14-class for quick test")
    print("  ./data/role_mini     - Mini 3-class role detection for quick test")
    print("  ./data/role_full     - Full 3-class role detection")
    print("  ./data/yolo_unified  - Full 14-class (existing)")
    print("="*70)
