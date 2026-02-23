"""
PHASE 2: FAIR COMPARISON - Hierarchy with Paper Classes
========================================================

This creates a fair comparison by using the SAME classes as Phase 1:
- Student: hand-raising, read, write (3 classes) - same as SCB5_A
- Teacher: talk, guide, answer, blackboard-writing (4 classes) - same as SCB5_teacher
- Environment: blackboard, screen (2 classes) - same as SCB5_B

The hierarchy approach:
1. Stage 1: Role Detection (student/teacher/environment) - 3 classes
2. Stage 2: Behavior Detection per role (using paper's class subsets)

This allows direct comparison with Phase 1 results.
"""

import os
import sys
import time
import shutil
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ultralytics import YOLO

# =============================================================================
# CONFIGURATION - Match Paper Setup
# =============================================================================

PAPER_CONFIG = {
    'epochs': 300,
    'batch': 8,
    'imgsz': 640,
    'lr0': 0.01,
    'momentum': 0.937,
    'weight_decay': 0.0005,
    'patience': 50,
    'optimizer': 'SGD',
}

# Paper class mappings (same as Phase 1)
# Student: 0=hand-raising, 1=read, 2=write (original classes 0,1,2)
# Teacher: 6=talk, 7=guide, 8=answer, 9=blackboard-writing (original classes 6,7,8,9)
# Environment: 11=blackboard, 12=screen (original classes 11,12)

PAPER_STUDENT_CLASSES = [0, 1, 2]  # hand-raising, read, write
PAPER_TEACHER_CLASSES = [6, 7, 8, 9]  # talk, guide, answer, blackboard-writing
PAPER_ENVIRONMENT_CLASSES = [11, 12]  # blackboard, screen

STUDENT_NAMES = ['hand-raising', 'read', 'write']
TEACHER_NAMES = ['talk', 'guide', 'answer', 'blackboard-writing']
ENVIRONMENT_NAMES = ['blackboard', 'screen']


def create_role_dataset_paper_classes(src_base, dst_base):
    """Create role dataset using ONLY paper's classes"""

    print(f"\nCreating Role Dataset (Paper Classes Only)...")

    src_base = os.path.abspath(src_base)
    dst_base = os.path.abspath(dst_base)

    if os.path.exists(dst_base):
        shutil.rmtree(dst_base)

    # Map original classes to roles (only paper classes)
    class_to_role = {}
    for c in PAPER_STUDENT_CLASSES:
        class_to_role[c] = 0  # student
    for c in PAPER_TEACHER_CLASSES:
        class_to_role[c] = 1  # teacher
    for c in PAPER_ENVIRONMENT_CLASSES:
        class_to_role[c] = 2  # environment

    stats = {'student': 0, 'teacher': 0, 'environment': 0}
    files_count = 0

    for split in ['train', 'val']:
        src_img_dir = Path(src_base) / 'images' / split
        src_lbl_dir = Path(src_base) / 'labels' / split
        dst_img_dir = Path(dst_base) / 'images' / split
        dst_lbl_dir = Path(dst_base) / 'labels' / split

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for lbl_file in src_lbl_dir.glob('*.txt'):
            with open(lbl_file, 'r') as f:
                lines = f.readlines()

            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    orig_class = int(parts[0])
                    if orig_class in class_to_role:
                        role = class_to_role[orig_class]
                        new_line = f"{role} {' '.join(parts[1:])}\n"
                        new_lines.append(new_line)
                        stats[['student', 'teacher', 'environment'][role]] += 1

            if new_lines:
                files_count += 1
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
path: {dst_base}
train: images/train
val: images/val
"""
    with open(Path(dst_base) / 'data.yaml', 'w') as f:
        f.write(yaml_content)

    print(f"  Files: {files_count}")
    print(f"  Distribution:")
    for name, count in stats.items():
        print(f"    {name}: {count:,}")

    return Path(dst_base) / 'data.yaml'


def create_behavior_dataset_paper_classes(src_base, dst_base, role_name, original_classes, class_names):
    """Create behavior dataset using paper's exact classes"""

    print(f"\nCreating {role_name} Behavior Dataset (Paper Classes)...")

    src_base = os.path.abspath(src_base)
    dst_base = os.path.abspath(dst_base)

    if os.path.exists(dst_base):
        shutil.rmtree(dst_base)

    # Map original classes to new indices
    class_mapping = {orig: new for new, orig in enumerate(original_classes)}

    stats = {name: 0 for name in class_names}
    files_count = 0

    for split in ['train', 'val']:
        src_img_dir = Path(src_base) / 'images' / split
        src_lbl_dir = Path(src_base) / 'labels' / split
        dst_img_dir = Path(dst_base) / 'images' / split
        dst_lbl_dir = Path(dst_base) / 'labels' / split

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for lbl_file in src_lbl_dir.glob('*.txt'):
            with open(lbl_file, 'r') as f:
                lines = f.readlines()

            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    orig_class = int(parts[0])
                    if orig_class in class_mapping:
                        new_class = class_mapping[orig_class]
                        new_line = f"{new_class} {' '.join(parts[1:])}\n"
                        new_lines.append(new_line)
                        stats[class_names[new_class]] += 1

            if new_lines:
                files_count += 1
                with open(dst_lbl_dir / lbl_file.name, 'w') as f:
                    f.writelines(new_lines)

                img_name = lbl_file.stem
                for ext in ['.jpg', '.png', '.jpeg']:
                    src_img = src_img_dir / f"{img_name}{ext}"
                    if src_img.exists():
                        shutil.copy(src_img, dst_img_dir / f"{img_name}{ext}")
                        break

    names_yaml = '\n'.join(f'  {i}: {name}' for i, name in enumerate(class_names))
    yaml_content = f"""names:
{names_yaml}
nc: {len(class_names)}
path: {dst_base}
train: images/train
val: images/val
"""
    with open(Path(dst_base) / 'data.yaml', 'w') as f:
        f.write(yaml_content)

    print(f"  Files: {files_count}")
    print(f"  Distribution:")
    for name, count in stats.items():
        print(f"    {name}: {count:,}")

    return Path(dst_base) / 'data.yaml'


def train_model(data_yaml, name, config=PAPER_CONFIG):
    """Train model with paper configuration"""

    model = YOLO('yolov8s.pt')

    start = time.time()

    results = model.train(
        data=data_yaml,
        epochs=config['epochs'],
        imgsz=config['imgsz'],
        batch=config['batch'],
        name=name,
        patience=config['patience'],
        lr0=config['lr0'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay'],
        optimizer=config['optimizer'],
        save=True,
        plots=True,
        device=0,
        workers=0,
        verbose=True,
        exist_ok=True,
    )

    val_results = model.val()
    elapsed = time.time() - start

    return {
        'mAP50': float(val_results.box.map50),
        'mAP50_95': float(val_results.box.map),
        'precision': float(val_results.box.mp),
        'recall': float(val_results.box.mr),
        'time_hours': float(elapsed / 3600),
    }


def run_fair_comparison():
    """Run Phase 2 with paper's exact classes for fair comparison"""

    print("="*70)
    print("PHASE 2: FAIR COMPARISON - Hierarchy with Paper Classes")
    print("="*70)
    print("\nThis uses the SAME classes as Phase 1 for fair comparison:")
    print("  - Student: hand-raising, read, write (3 classes)")
    print("  - Teacher: talk, guide, answer, blackboard-writing (4 classes)")
    print("  - Environment: blackboard, screen (2 classes)")

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.path.join(project_root, 'data', 'yolo_unified')

    results = {}
    total_start = time.time()

    # Stage 1: Role Detection (with paper classes only)
    print("\n" + "#"*70)
    print("# STAGE 1: ROLE DETECTION (Paper Classes Only)")
    print("#"*70)

    role_dst = os.path.join(project_root, 'data', 'hierarchy_role_paper')
    role_yaml = os.path.join(role_dst, 'data.yaml')

    if not os.path.exists(role_yaml):
        role_yaml = str(create_role_dataset_paper_classes(src, role_dst))
    else:
        print(f"  Dataset exists at {role_dst}")

    role_result = train_model(role_yaml, 'phase2_fair_role')
    results['stage1_role'] = role_result

    print(f"\nRole Detection: mAP50 = {role_result['mAP50']*100:.1f}%")

    # Stage 2: Behavior Detection per Role
    behaviors = [
        ('student', PAPER_STUDENT_CLASSES, STUDENT_NAMES),
        ('teacher', PAPER_TEACHER_CLASSES, TEACHER_NAMES),
        ('environment', PAPER_ENVIRONMENT_CLASSES, ENVIRONMENT_NAMES),
    ]

    for role_name, orig_classes, class_names in behaviors:
        print("\n" + "#"*70)
        print(f"# STAGE 2: {role_name.upper()} BEHAVIOR (Paper Classes)")
        print("#"*70)

        behavior_dst = os.path.join(project_root, 'data', f'hierarchy_behavior_{role_name}_paper')
        behavior_yaml = os.path.join(behavior_dst, 'data.yaml')

        if not os.path.exists(behavior_yaml):
            behavior_yaml = str(create_behavior_dataset_paper_classes(
                src, behavior_dst, role_name, orig_classes, class_names
            ))
        else:
            print(f"  Dataset exists at {behavior_dst}")

        behavior_result = train_model(behavior_yaml, f'phase2_fair_{role_name}')
        results[f'stage2_{role_name}'] = behavior_result

        print(f"\n{role_name} Behavior: mAP50 = {behavior_result['mAP50']*100:.1f}%")

    total_time = time.time() - total_start

    # Summary
    print("\n" + "="*70)
    print("PHASE 2 FAIR COMPARISON - SUMMARY")
    print("="*70)

    print(f"\n{'Stage':<25} {'mAP50':<12} {'Time':<12}")
    print("-"*50)

    for key, res in results.items():
        print(f"{key:<25} {res['mAP50']*100:<12.1f}% {res['time_hours']:<12.2f}h")

    print("-"*50)
    print(f"Total time: {total_time/3600:.2f} hours")

    results['_summary'] = {
        'total_time_hours': float(total_time / 3600),
    }

    # Save results
    with open('phase2_fair_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to: phase2_fair_results.json")

    # Compare with Phase 1
    print("\n" + "="*70)
    print("COMPARISON: PHASE 1 vs PHASE 2 (Fair)")
    print("="*70)

    try:
        with open('paper_replica_results.json', 'r') as f:
            phase1 = json.load(f)

        print(f"\n{'Category':<20} {'Phase 1 (Flat)':<18} {'Phase 2 (Hierarchy)':<18} {'Change':<12}")
        print("-"*70)

        comparisons = [
            ('Student', 'SCB5_A', 'stage2_student'),
            ('Teacher', 'SCB5_teacher', 'stage2_teacher'),
            ('Environment', 'SCB5_B', 'stage2_environment'),
        ]

        for name, p1_key, p2_key in comparisons:
            p1_map = phase1.get(p1_key, {}).get('achieved_mAP50', 0) * 100
            p2_map = results.get(p2_key, {}).get('mAP50', 0) * 100
            change = p2_map - p1_map
            print(f"{name:<20} {p1_map:<18.1f}% {p2_map:<18.1f}% {change:>+.1f}%")

        print("-"*70)

    except FileNotFoundError:
        print("Phase 1 results not found for comparison.")

    print("="*70)

    return results


if __name__ == '__main__':
    print("="*70)
    print("PHASE 2: FAIR COMPARISON")
    print("="*70)
    print("\nThis experiment uses the SAME classes as the paper for fair comparison.")
    print("\nEstimated time: ~15-20 hours")
    print("="*70)

    input("\nPress ENTER to start Phase 2 Fair Comparison...")

    results = run_fair_comparison()

    print("\n" + "="*70)
    print("PHASE 2 FAIR COMPARISON COMPLETE!")
    print("="*70)
