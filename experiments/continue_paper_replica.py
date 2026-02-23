"""
CONTINUE PAPER REPLICA EXPERIMENT
=================================

SCB5_A already completed. This continues with SCB5_B and SCB5_teacher.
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
# PAPER CONFIGURATION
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

# Remaining subsets
SUBSETS = {
    'SCB5_B': {
        'name': 'Environment (Paper SCB5-B)',
        'original_classes': [11, 12],  # blackboard, screen
        'new_names': ['blackboard', 'screen'],
        'target_mAP': 0.987,  # Paper achieved 98.7%
    },
    'SCB5_teacher': {
        'name': 'Teacher Behaviors',
        'original_classes': [6, 7, 8, 9],  # talk, guide, answer, blackboard-writing
        'new_names': ['talk', 'guide', 'answer', 'blackboard-writing'],
        'target_mAP': 0.86,  # Paper achieved 86.4% on similar
    },
}


def create_subset_dataset(src_base, dst_base, subset_config):
    """Create a subset dataset matching paper's approach"""

    print(f"\nCreating subset: {subset_config['name']}")
    print(f"  Classes: {subset_config['new_names']}")

    src_base = os.path.abspath(src_base)
    dst_base = os.path.abspath(dst_base)

    if os.path.exists(dst_base):
        shutil.rmtree(dst_base)

    original_classes = subset_config['original_classes']
    class_mapping = {orig: new for new, orig in enumerate(original_classes)}

    stats = {name: 0 for name in subset_config['new_names']}
    files_with_labels = 0

    for split in ['train', 'val']:
        src_img_dir = Path(src_base) / 'images' / split
        src_lbl_dir = Path(src_base) / 'labels' / split
        dst_img_dir = Path(dst_base) / 'images' / split
        dst_lbl_dir = Path(dst_base) / 'labels' / split

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        label_files = list(src_lbl_dir.glob('*.txt'))

        for lbl_file in label_files:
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
                        stats[subset_config['new_names'][new_class]] += 1

            # Only copy if image has relevant labels
            if new_lines:
                files_with_labels += 1
                with open(dst_lbl_dir / lbl_file.name, 'w') as f:
                    f.writelines(new_lines)

                img_name = lbl_file.stem
                for ext in ['.jpg', '.png', '.jpeg']:
                    src_img = src_img_dir / f"{img_name}{ext}"
                    if src_img.exists():
                        shutil.copy(src_img, dst_img_dir / f"{img_name}{ext}")
                        break

    # Create data.yaml
    names_yaml = '\n'.join(f'  {i}: {name}' for i, name in enumerate(subset_config['new_names']))
    yaml_content = f"""names:
{names_yaml}
nc: {len(subset_config['new_names'])}
path: {dst_base}
train: images/train
val: images/val
"""
    with open(Path(dst_base) / 'data.yaml', 'w') as f:
        f.write(yaml_content)

    print(f"  Created at: {dst_base}")
    print(f"  Images with labels: {files_with_labels}")
    print(f"  Class distribution:")
    for name, count in stats.items():
        print(f"    {name}: {count:,}")

    return Path(dst_base) / 'data.yaml'


def run_paper_replica(subset_key, model_name='yolov8s.pt'):
    """Run training exactly as paper described"""

    subset = SUBSETS[subset_key]

    print("\n" + "="*70)
    print(f"PAPER REPLICA: {subset['name']}")
    print("="*70)
    print(f"Target mAP50: {subset['target_mAP']*100:.1f}%")
    print(f"Model: {model_name}")
    print(f"Config: epochs={PAPER_CONFIG['epochs']}, batch={PAPER_CONFIG['batch']}")

    # Prepare dataset
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.path.join(project_root, 'data', 'yolo_unified')
    dst = os.path.join(project_root, 'data', f'paper_{subset_key}')

    data_yaml = os.path.join(dst, 'data.yaml')
    if not os.path.exists(data_yaml):
        data_yaml = str(create_subset_dataset(src, dst, subset))
    else:
        print(f"  Dataset already exists at {dst}")

    # Train
    model = YOLO(model_name)

    start = time.time()

    results = model.train(
        data=data_yaml,
        epochs=PAPER_CONFIG['epochs'],
        imgsz=PAPER_CONFIG['imgsz'],
        batch=PAPER_CONFIG['batch'],
        name=f'paper_replica_{subset_key}',
        patience=PAPER_CONFIG['patience'],
        lr0=PAPER_CONFIG['lr0'],
        momentum=PAPER_CONFIG['momentum'],
        weight_decay=PAPER_CONFIG['weight_decay'],
        optimizer=PAPER_CONFIG['optimizer'],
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
        'subset': subset_key,
        'name': subset['name'],
        'model': model_name,
        'classes': len(subset['new_names']),
        'class_names': subset['new_names'],
        'target_mAP50': float(subset['target_mAP']),
        'achieved_mAP50': float(val_results.box.map50),
        'achieved_mAP50_95': float(val_results.box.map),
        'precision': float(val_results.box.mp),
        'recall': float(val_results.box.mr),
        'time_hours': float(elapsed / 3600),
        'matched_paper': bool(val_results.box.map50 >= subset['target_mAP'] * 0.9),  # Within 90% of target
    }

    print("\n" + "="*70)
    print(f"RESULTS: {subset['name']}")
    print("="*70)
    print(f"Target mAP50:   {result['target_mAP50']*100:.1f}%")
    print(f"Achieved mAP50: {result['achieved_mAP50']*100:.1f}%")
    print(f"Gap:            {(result['target_mAP50'] - result['achieved_mAP50'])*100:.1f}%")
    print(f"Precision:      {result['precision']*100:.1f}%")
    print(f"Recall:         {result['recall']*100:.1f}%")
    print(f"Time:           {result['time_hours']:.2f} hours")

    if result['matched_paper']:
        print("\n✓ MATCHED PAPER RESULTS (within 90%)")
    else:
        print(f"\n! Below paper results by {(result['target_mAP50'] - result['achieved_mAP50'])*100:.1f}%")
    print("="*70)

    return result


def continue_experiments():
    """Continue with remaining experiments"""

    print("="*70)
    print("CONTINUING PAPER REPLICA EXPERIMENTS")
    print("="*70)
    print("\nSCB5_A already completed (69.6% mAP50)")
    print("Continuing with SCB5_B and SCB5_teacher...")

    # Load existing results
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_file = os.path.join(project_root, 'paper_replica_results.json')

    try:
        with open(results_file, 'r') as f:
            results = json.load(f)
    except:
        results = {}

    total_start = time.time()

    for i, (subset_key, subset) in enumerate(SUBSETS.items(), 1):
        if subset_key in results:
            print(f"\n{subset_key} already completed, skipping...")
            continue

        print(f"\n\n{'#'*70}")
        print(f"# EXPERIMENT: {subset_key}")
        print(f"{'#'*70}")

        result = run_paper_replica(subset_key)
        results[subset_key] = result

        # Save after each experiment
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {results_file}")

    total_time = time.time() - total_start

    # Final summary
    print("\n\n" + "="*70)
    print("PAPER REPLICA - FINAL SUMMARY")
    print("="*70)

    print(f"\n{'Subset':<20} {'Target':<12} {'Achieved':<12} {'Gap':<12} {'Status':<15}")
    print("-"*70)

    all_matched = True
    for key, res in results.items():
        target = res['target_mAP50'] * 100
        achieved = res['achieved_mAP50'] * 100
        gap = target - achieved
        status = "✓ MATCHED" if res['matched_paper'] else "! BELOW"
        print(f"{key:<20} {target:<12.1f}% {achieved:<12.1f}% {gap:<12.1f}% {status:<15}")
        if not res['matched_paper']:
            all_matched = False

    print("-"*70)
    print(f"New experiments time: {total_time/3600:.2f} hours")

    if all_matched:
        print("\n✓ ALL EXPERIMENTS MATCHED PAPER RESULTS!")
        print("   -> Proceed with Phase 2 (Paper + Hierarchy)")
    else:
        print("\n! Some experiments below paper results")
        print("   -> May need attention modules to match paper exactly")

    print("="*70)

    # Save final results
    results['_summary'] = {
        'all_matched': bool(all_matched),
    }
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == '__main__':
    print("="*70)
    print("CONTINUE PAPER REPLICA EXPERIMENT")
    print("="*70)
    print("\nSCB5_A completed: 69.6% mAP50 (target 74%)")
    print("\nRemaining:")
    print("  1. SCB5_B: blackboard, screen (Target: 98.7%)")
    print("  2. SCB5_teacher: talk, guide, answer, blackboard-writing (Target: 86%)")
    print("\nEstimated time: ~8-10 hours")
    print("="*70)

    input("\nPress ENTER to continue Paper Replica experiments...")

    results = continue_experiments()

    print("\n" + "="*70)
    print("PAPER REPLICA COMPLETE!")
    print("Results saved to: paper_replica_results.json")
    print("="*70)
