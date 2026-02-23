"""
PAPER + HIERARCHY EXPERIMENT
============================

Same subsets as paper, but with hierarchical approach:
- First detect ROLE (student/teacher/environment)
- Then detect BEHAVIOR within each role

Compare directly with paper replica to show hierarchy improvement.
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
# CONFIGURATION (Same as paper)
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

# Class mappings
# Original: 0-5 student, 6-10+13 teacher, 11-12 environment
ROLE_MAPPING = {
    0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0,  # student behaviors → role 0
    6: 1, 7: 1, 8: 1, 9: 1, 10: 1, 13: 1,  # teacher behaviors → role 1
    11: 2, 12: 2,  # environment → role 2
}

ROLE_NAMES = ['student', 'teacher', 'environment']

# Behavior mappings within each role
STUDENT_BEHAVIORS = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
STUDENT_BEHAVIOR_NAMES = ['hand-raising', 'read', 'write', 'stand', 'talk', 'discuss']

TEACHER_BEHAVIORS = {6: 0, 7: 1, 8: 2, 9: 3, 10: 4, 13: 5}
TEACHER_BEHAVIOR_NAMES = ['talk', 'guide', 'answer', 'blackboard-writing', 'teacher', 'screen-writing']

ENVIRONMENT_BEHAVIORS = {11: 0, 12: 1}
ENVIRONMENT_BEHAVIOR_NAMES = ['blackboard', 'screen']


def create_role_dataset(src_base, dst_base):
    """Create role detection dataset (3 classes)"""

    print(f"\nCreating Role Detection dataset...")

    src_base = os.path.abspath(src_base)
    dst_base = os.path.abspath(dst_base)

    if os.path.exists(dst_base):
        shutil.rmtree(dst_base)

    stats = {name: 0 for name in ROLE_NAMES}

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
                    if orig_class in ROLE_MAPPING:
                        role = ROLE_MAPPING[orig_class]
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
path: {dst_base}
train: images/train
val: images/val
"""
    with open(Path(dst_base) / 'data.yaml', 'w') as f:
        f.write(yaml_content)

    print(f"  Created at: {dst_base}")
    print(f"  Role distribution:")
    for name, count in stats.items():
        print(f"    {name}: {count:,}")

    return Path(dst_base) / 'data.yaml'


def create_behavior_dataset(src_base, dst_base, role_name, behavior_mapping, behavior_names):
    """Create behavior dataset for specific role"""

    print(f"\nCreating {role_name} Behavior dataset...")

    src_base = os.path.abspath(src_base)
    dst_base = os.path.abspath(dst_base)

    if os.path.exists(dst_base):
        shutil.rmtree(dst_base)

    stats = {name: 0 for name in behavior_names}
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
                    if orig_class in behavior_mapping:
                        new_class = behavior_mapping[orig_class]
                        new_line = f"{new_class} {' '.join(parts[1:])}\n"
                        new_lines.append(new_line)
                        stats[behavior_names[new_class]] += 1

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

    names_yaml = '\n'.join(f'  {i}: {name}' for i, name in enumerate(behavior_names))
    yaml_content = f"""names:
{names_yaml}
nc: {len(behavior_names)}
path: {dst_base}
train: images/train
val: images/val
"""
    with open(Path(dst_base) / 'data.yaml', 'w') as f:
        f.write(yaml_content)

    print(f"  Created at: {dst_base}")
    print(f"  Files: {files_count}")
    print(f"  Behavior distribution:")
    for name, count in stats.items():
        print(f"    {name}: {count:,}")

    return Path(dst_base) / 'data.yaml'


def train_model(data_yaml, name, config=PAPER_CONFIG):
    """Train a model with paper configuration"""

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


def run_hierarchical_experiment():
    """Run full hierarchical experiment"""

    print("="*70)
    print("PHASE 2: PAPER + HIERARCHY EXPERIMENT")
    print("="*70)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.path.join(project_root, 'data', 'yolo_unified')

    results = {}
    total_start = time.time()

    # Stage 1: Role Detection
    print("\n" + "#"*70)
    print("# STAGE 1: ROLE DETECTION (student/teacher/environment)")
    print("#"*70)

    role_dst = os.path.join(project_root, 'data', 'hierarchy_role')
    role_yaml = os.path.join(role_dst, 'data.yaml')

    if not os.path.exists(role_yaml):
        role_yaml = str(create_role_dataset(src, role_dst))
    else:
        print(f"  Role dataset already exists")

    role_result = train_model(role_yaml, 'hierarchy_stage1_role')
    results['stage1_role'] = role_result

    print(f"\nRole Detection Results:")
    print(f"  mAP50: {role_result['mAP50']*100:.1f}%")
    print(f"  Time: {role_result['time_hours']:.2f} hours")

    # Stage 2: Behavior Detection per Role
    behaviors = [
        ('student', STUDENT_BEHAVIORS, STUDENT_BEHAVIOR_NAMES),
        ('teacher', TEACHER_BEHAVIORS, TEACHER_BEHAVIOR_NAMES),
        ('environment', ENVIRONMENT_BEHAVIORS, ENVIRONMENT_BEHAVIOR_NAMES),
    ]

    for role_name, behavior_mapping, behavior_names in behaviors:
        print("\n" + "#"*70)
        print(f"# STAGE 2: {role_name.upper()} BEHAVIOR DETECTION")
        print("#"*70)

        behavior_dst = os.path.join(project_root, 'data', f'hierarchy_behavior_{role_name}')
        behavior_yaml = os.path.join(behavior_dst, 'data.yaml')

        if not os.path.exists(behavior_yaml):
            behavior_yaml = str(create_behavior_dataset(src, behavior_dst, role_name, behavior_mapping, behavior_names))
        else:
            print(f"  {role_name} behavior dataset already exists")

        behavior_result = train_model(behavior_yaml, f'hierarchy_stage2_{role_name}')
        results[f'stage2_{role_name}'] = behavior_result

        print(f"\n{role_name} Behavior Results:")
        print(f"  mAP50: {behavior_result['mAP50']*100:.1f}%")
        print(f"  Time: {behavior_result['time_hours']:.2f} hours")

    total_time = time.time() - total_start

    # Summary
    print("\n" + "="*70)
    print("HIERARCHICAL EXPERIMENT - SUMMARY")
    print("="*70)

    print(f"\n{'Stage':<30} {'mAP50':<12} {'Time':<12}")
    print("-"*60)

    total_mAP = 0
    count = 0
    for key, res in results.items():
        print(f"{key:<30} {res['mAP50']*100:<12.1f}% {res['time_hours']:<12.2f}h")
        total_mAP += res['mAP50']
        count += 1

    avg_mAP = total_mAP / count
    print("-"*60)
    print(f"{'Average':<30} {avg_mAP*100:<12.1f}%")
    print(f"{'Total Time':<30} {'':<12} {total_time/3600:<12.2f}h")

    results['_summary'] = {
        'average_mAP50': avg_mAP,
        'total_time_hours': total_time / 3600,
    }

    with open('paper_hierarchy_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "="*70)
    print("Results saved to: paper_hierarchy_results.json")
    print("="*70)

    return results


def compare_with_paper_replica():
    """Compare hierarchy results with paper replica"""

    print("\n" + "="*70)
    print("COMPARISON: PAPER REPLICA vs HIERARCHY")
    print("="*70)

    # Load results
    try:
        with open('paper_replica_results.json', 'r') as f:
            paper_results = json.load(f)
    except FileNotFoundError:
        print("Paper replica results not found. Run paper_replica_experiment.py first.")
        return

    try:
        with open('paper_hierarchy_results.json', 'r') as f:
            hier_results = json.load(f)
    except FileNotFoundError:
        print("Hierarchy results not found. Run this script first.")
        return

    # Compare
    print(f"\n{'Comparison':<30} {'Paper Replica':<15} {'Hierarchy':<15} {'Improvement':<15}")
    print("-"*75)

    # Student behaviors
    paper_student = paper_results.get('SCB5_A', {}).get('achieved_mAP50', 0)
    hier_student = hier_results.get('stage2_student', {}).get('mAP50', 0)
    print(f"{'Student Behaviors':<30} {paper_student*100:<15.1f}% {hier_student*100:<15.1f}% {(hier_student-paper_student)*100:>+.1f}%")

    # Environment
    paper_env = paper_results.get('SCB5_B', {}).get('achieved_mAP50', 0)
    hier_env = hier_results.get('stage2_environment', {}).get('mAP50', 0)
    print(f"{'Environment':<30} {paper_env*100:<15.1f}% {hier_env*100:<15.1f}% {(hier_env-paper_env)*100:>+.1f}%")

    # Teacher behaviors
    paper_teacher = paper_results.get('SCB5_teacher', {}).get('achieved_mAP50', 0)
    hier_teacher = hier_results.get('stage2_teacher', {}).get('mAP50', 0)
    print(f"{'Teacher Behaviors':<30} {paper_teacher*100:<15.1f}% {hier_teacher*100:<15.1f}% {(hier_teacher-paper_teacher)*100:>+.1f}%")

    # Role detection (hierarchy only)
    hier_role = hier_results.get('stage1_role', {}).get('mAP50', 0)
    print(f"{'Role Detection (Stage 1)':<30} {'N/A':<15} {hier_role*100:<15.1f}%")

    print("-"*75)

    avg_paper = (paper_student + paper_env + paper_teacher) / 3
    avg_hier = (hier_student + hier_env + hier_teacher) / 3

    print(f"{'Average Behavior mAP50':<30} {avg_paper*100:<15.1f}% {avg_hier*100:<15.1f}% {(avg_hier-avg_paper)*100:>+.1f}%")
    print("="*75)


if __name__ == '__main__':
    print("="*70)
    print("PAPER + HIERARCHY EXPERIMENT")
    print("="*70)
    print("\nThis adds hierarchical approach to the paper's setup:")
    print("  Stage 1: Role Detection (student/teacher/environment)")
    print("  Stage 2: Behavior Detection per role")
    print("\nEstimated time: ~10-15 hours")
    print("="*70)

    input("\nPress ENTER to start Hierarchical experiment...")

    results = run_hierarchical_experiment()

    # Compare if paper replica exists
    if os.path.exists('paper_replica_results.json'):
        compare_with_paper_replica()

    print("\n" + "="*70)
    print("HIERARCHY EXPERIMENT COMPLETE!")
    print("="*70)
