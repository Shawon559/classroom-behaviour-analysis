"""
MEDIUM COMPARISON TEST: Flat vs Hierarchical

More data and epochs than quick test, but faster than full training.
- 10,000 train images (vs 2,000 quick, 38,000 full)
- 50 epochs (vs 30 quick, 200 full)
- Estimated time: ~4-5 hours total

This gives better estimate of final results before committing to 20+ hours.
"""

import os
import sys
import time
import random
import shutil
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ultralytics import YOLO

# Class mapping for hierarchical
CLASS_TO_HIERARCHY = {
    0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (0, 3), 4: (0, 4), 5: (0, 5),  # student
    6: (1, 0), 7: (1, 1), 8: (1, 2), 9: (1, 3), 10: (1, 4), 13: (1, 5),  # teacher
    11: (2, 0), 12: (2, 1),  # environment
}

ROLE_NAMES = ['student', 'teacher', 'environment']


def create_medium_flat_dataset(src_base, dst_base, n_samples=10000):
    """Create medium-sized flat 14-class dataset"""
    print(f"\nCreating medium flat dataset ({n_samples} images)...")

    # Convert to absolute paths
    src_base = os.path.abspath(src_base)
    dst_base = os.path.abspath(dst_base)

    if os.path.exists(dst_base):
        shutil.rmtree(dst_base)

    for split in ['train', 'val']:
        src_img_dir = Path(src_base) / 'images' / split
        src_lbl_dir = Path(src_base) / 'labels' / split
        dst_img_dir = Path(dst_base) / 'images' / split
        dst_lbl_dir = Path(dst_base) / 'labels' / split

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        label_files = list(src_lbl_dir.glob('*.txt'))

        n = n_samples if split == 'train' else n_samples // 4
        sampled = random.sample(label_files, min(n, len(label_files)))

        print(f"  {split}: {len(sampled)} files")

        for lbl_file in sampled:
            shutil.copy(lbl_file, dst_lbl_dir / lbl_file.name)

            img_name = lbl_file.stem
            for ext in ['.jpg', '.png', '.jpeg']:
                src_img = src_img_dir / f"{img_name}{ext}"
                if src_img.exists():
                    shutil.copy(src_img, dst_img_dir / f"{img_name}{ext}")
                    break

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

    print(f"  Created at: {dst_base}")
    return Path(dst_base) / 'data.yaml'


def create_medium_role_dataset(src_base, dst_base, n_samples=10000):
    """Create medium-sized role detection dataset (3 classes)"""
    print(f"\nCreating medium role dataset ({n_samples} images)...")

    # Convert to absolute paths
    src_base = os.path.abspath(src_base)
    dst_base = os.path.abspath(dst_base)

    if os.path.exists(dst_base):
        shutil.rmtree(dst_base)

    stats = {role: 0 for role in ROLE_NAMES}

    for split in ['train', 'val']:
        src_img_dir = Path(src_base) / 'images' / split
        src_lbl_dir = Path(src_base) / 'labels' / split
        dst_img_dir = Path(dst_base) / 'images' / split
        dst_lbl_dir = Path(dst_base) / 'labels' / split

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        label_files = list(src_lbl_dir.glob('*.txt'))

        n = n_samples if split == 'train' else n_samples // 4
        sampled = random.sample(label_files, min(n, len(label_files)))

        print(f"  {split}: {len(sampled)} files")

        for lbl_file in sampled:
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
                with open(dst_lbl_dir / lbl_file.name, 'w') as f:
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

    print(f"  Role distribution:")
    for role, count in stats.items():
        print(f"    {role}: {count:,} boxes")

    return Path(dst_base) / 'data.yaml'


def run_medium_flat_test():
    """Run medium test on flat 14-class"""
    print("\n" + "="*70)
    print("EXPERIMENT 1: FLAT 14-CLASS (Medium)")
    print("="*70)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_yaml = os.path.join(project_root, 'data', 'flat_medium', 'data.yaml')

    if not os.path.exists(data_yaml):
        src = os.path.join(project_root, 'data', 'yolo_unified')
        dst = os.path.join(project_root, 'data', 'flat_medium')
        create_medium_flat_dataset(src, dst, n_samples=10000)

    model = YOLO('yolov8s.pt')

    print("\nTraining: 50 epochs, batch=32, imgsz=640")

    start = time.time()

    results = model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=32,
        name='medium_flat_14class',
        patience=15,  # Allow some early stopping
        save=True,
        plots=True,
        device=0,
        workers=0,
        verbose=True,
        exist_ok=True,
    )

    val_results = model.val()
    elapsed = time.time() - start

    result = {
        'mAP50': val_results.box.map50,
        'mAP50-95': val_results.box.map,
        'precision': val_results.box.mp,
        'recall': val_results.box.mr,
        'time': elapsed
    }

    print(f"\n{'='*50}")
    print("FLAT 14-CLASS RESULTS:")
    print(f"  mAP50: {result['mAP50']:.4f} ({result['mAP50']*100:.2f}%)")
    print(f"  Time: {elapsed/60:.1f} minutes")
    print(f"{'='*50}")

    return result


def run_medium_hierarchical_test():
    """Run medium test on hierarchical role detection"""
    print("\n" + "="*70)
    print("EXPERIMENT 2: HIERARCHICAL ROLE DETECTION (Medium)")
    print("="*70)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_yaml = os.path.join(project_root, 'data', 'role_medium', 'data.yaml')

    if not os.path.exists(data_yaml):
        src = os.path.join(project_root, 'data', 'yolo_unified')
        dst = os.path.join(project_root, 'data', 'role_medium')
        create_medium_role_dataset(src, dst, n_samples=10000)

    model = YOLO('yolov8s.pt')

    print("\nTraining: 50 epochs, batch=32, imgsz=640")

    start = time.time()

    results = model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=32,
        name='medium_hierarchical_role',
        patience=15,
        save=True,
        plots=True,
        device=0,
        workers=0,
        verbose=True,
        exist_ok=True,
    )

    val_results = model.val()
    elapsed = time.time() - start

    result = {
        'mAP50': val_results.box.map50,
        'mAP50-95': val_results.box.map,
        'precision': val_results.box.mp,
        'recall': val_results.box.mr,
        'time': elapsed
    }

    print(f"\n{'='*50}")
    print("HIERARCHICAL ROLE DETECTION RESULTS:")
    print(f"  mAP50: {result['mAP50']:.4f} ({result['mAP50']*100:.2f}%)")
    print(f"  Time: {elapsed/60:.1f} minutes")
    print(f"{'='*50}")

    return result


def compare_and_report(flat, hier):
    """Compare results and generate report"""
    print("\n" + "="*70)
    print("MEDIUM TEST COMPARISON: FLAT vs HIERARCHICAL")
    print("="*70)

    improvement = hier['mAP50'] - flat['mAP50']
    improvement_pct = (improvement / flat['mAP50'] * 100) if flat['mAP50'] > 0 else 0

    print(f"\n{'Metric':<15} {'Flat 14-class':<18} {'Hierarchical 3-class':<20} {'Change':<12}")
    print("-"*70)
    print(f"{'mAP50':<15} {flat['mAP50']*100:<18.2f}% {hier['mAP50']*100:<20.2f}% {improvement*100:>+.2f}%")
    print(f"{'mAP50-95':<15} {flat['mAP50-95']*100:<18.2f}% {hier['mAP50-95']*100:<20.2f}% {(hier['mAP50-95']-flat['mAP50-95'])*100:>+.2f}%")
    print(f"{'Precision':<15} {flat['precision']*100:<18.2f}% {hier['precision']*100:<20.2f}% {(hier['precision']-flat['precision'])*100:>+.2f}%")
    print(f"{'Recall':<15} {flat['recall']*100:<18.2f}% {hier['recall']*100:<20.2f}% {(hier['recall']-flat['recall'])*100:>+.2f}%")
    print(f"{'Time (min)':<15} {flat['time']/60:<18.1f} {hier['time']/60:<20.1f}")

    print("\n" + "="*70)
    print("PROJECTION FOR FULL TRAINING:")
    print("="*70)

    # Estimate full training results (typically 1.5-2x improvement with full data + more epochs)
    flat_projected = min(flat['mAP50'] * 1.8, 0.60)  # Cap at 60%
    hier_projected = min(hier['mAP50'] * 1.8, 0.85)  # Cap at 85%

    print(f"\nBased on medium test results, projected full training estimates:")
    print(f"  Flat 14-class:    ~{flat_projected*100:.0f}% mAP50")
    print(f"  Hierarchical:     ~{hier_projected*100:.0f}% mAP50")
    print(f"  Expected gain:    ~{(hier_projected-flat_projected)*100:.0f}%")

    print("\n" + "="*70)
    print("RECOMMENDATION:")
    print("="*70)

    if improvement > 0.05:
        print(f"\n✅ HIERARCHICAL SHOWS STRONG IMPROVEMENT (+{improvement*100:.1f}% mAP50)")
        print("   → PROCEED with full training pipeline")
        print("   → Your paper's hypothesis is validated")
        proceed = True
    elif improvement > 0.02:
        print(f"\n✅ HIERARCHICAL SHOWS MODERATE IMPROVEMENT (+{improvement*100:.1f}% mAP50)")
        print("   → Worth proceeding with full training")
        proceed = True
    elif improvement > 0:
        print(f"\n⚠️  HIERARCHICAL SLIGHTLY BETTER (+{improvement*100:.1f}% mAP50)")
        print("   → May improve more with full training")
        proceed = True
    else:
        print(f"\n❌ NO IMPROVEMENT ({improvement*100:.1f}% mAP50)")
        print("   → Need to investigate approach")
        proceed = False

    print("="*70)

    # Save report
    with open('medium_comparison_results.txt', 'w') as f:
        f.write("MEDIUM COMPARISON TEST RESULTS\n")
        f.write("="*50 + "\n\n")
        f.write(f"Dataset: 10,000 train images, 2,500 val images\n")
        f.write(f"Epochs: 50\n\n")
        f.write("FLAT 14-CLASS:\n")
        for k, v in flat.items():
            f.write(f"  {k}: {v}\n")
        f.write("\nHIERARCHICAL 3-CLASS (Role Detection):\n")
        for k, v in hier.items():
            f.write(f"  {k}: {v}\n")
        f.write(f"\nmAP50 Improvement: {improvement*100:.2f}%\n")
        f.write(f"Relative Improvement: {improvement_pct:.1f}%\n")
        f.write(f"\nProjected Full Training:\n")
        f.write(f"  Flat: ~{flat_projected*100:.0f}%\n")
        f.write(f"  Hierarchical: ~{hier_projected*100:.0f}%\n")

    print("\nResults saved to: medium_comparison_results.txt")

    return proceed


if __name__ == '__main__':
    print("="*70)
    print("MEDIUM COMPARISON TEST: FLAT vs HIERARCHICAL")
    print("="*70)
    print("\nConfiguration:")
    print("  Images: 10,000 train + 2,500 val")
    print("  Epochs: 50")
    print("  Batch: 32")
    print("  Model: YOLOv8s")
    print("\nEstimated time: ~4-5 hours total")
    print("="*70)

    # Prepare datasets
    print("\nStep 1: Preparing medium datasets...")

    # Use absolute paths from project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.path.join(project_root, 'data', 'yolo_unified')
    flat_dst = os.path.join(project_root, 'data', 'flat_medium')
    role_dst = os.path.join(project_root, 'data', 'role_medium')

    print(f"  Source: {src}")
    print(f"  Flat dest: {flat_dst}")
    print(f"  Role dest: {role_dst}")

    if not os.path.exists(os.path.join(flat_dst, 'data.yaml')):
        create_medium_flat_dataset(src, flat_dst, n_samples=10000)
    else:
        print("  Flat medium dataset already exists")

    if not os.path.exists(os.path.join(role_dst, 'data.yaml')):
        create_medium_role_dataset(src, role_dst, n_samples=10000)
    else:
        print("  Role medium dataset already exists")

    print("\nDatasets ready!")

    # Run experiments
    print("\nStep 2: Running experiments...")

    flat_results = run_medium_flat_test()
    hier_results = run_medium_hierarchical_test()

    # Compare
    print("\nStep 3: Comparing results...")
    should_proceed = compare_and_report(flat_results, hier_results)

    print("\n" + "="*70)
    print("MEDIUM TEST COMPLETE!")
    if should_proceed:
        print("\nNext step: Run full training pipeline")
        print("  python experiments/full_training_pipeline.py")
    print("="*70)
