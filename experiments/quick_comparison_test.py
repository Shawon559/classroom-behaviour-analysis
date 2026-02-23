"""
QUICK COMPARISON TEST: Flat vs Hierarchical

This runs a quick experiment (~2-3 hours total) to compare:
1. Flat 14-class detection (baseline)
2. Hierarchical role detection (3 classes)

Both use same:
- Mini dataset (2000 train, 500 val)
- Same model (YOLOv8s)
- Same epochs (30)
- Same batch size (32)

Expected results:
- Flat 14-class: ~10-20% mAP50 (hard task)
- Role 3-class: ~50-70% mAP50 (easier task)

If hierarchical shows clear improvement → proceed with full training
"""

import os
import sys
import time

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ultralytics import YOLO
from prepare_hierarchical_data import (
    create_flat_comparison_dataset,
    create_role_mini_dataset
)


def run_quick_flat_test():
    """Run quick test on flat 14-class detection"""
    print("\n" + "="*70)
    print("EXPERIMENT 1: FLAT 14-CLASS DETECTION")
    print("="*70)

    data_yaml = './data/flat_mini/data.yaml'

    if not os.path.exists(data_yaml):
        print("Creating mini flat dataset...")
        create_flat_comparison_dataset(
            './data/yolo_unified',
            './data/flat_mini',
            use_mini=True,
            mini_size=2000
        )

    model = YOLO('yolov8s.pt')

    print("\nTraining flat 14-class model...")
    print("Config: 30 epochs, batch=32, imgsz=640")

    start_time = time.time()

    results = model.train(
        data=data_yaml,
        epochs=30,
        imgsz=640,
        batch=32,
        name='quick_flat_14class',
        patience=0,  # No early stopping for fair comparison
        save=True,
        plots=True,
        device=0,
        workers=0,
        verbose=True,
        exist_ok=True,
    )

    val_results = model.val()
    elapsed = time.time() - start_time

    print("\n" + "-"*50)
    print("FLAT 14-CLASS RESULTS:")
    print("-"*50)
    print(f"mAP50:     {val_results.box.map50:.4f} ({val_results.box.map50*100:.2f}%)")
    print(f"mAP50-95:  {val_results.box.map:.4f}")
    print(f"Precision: {val_results.box.mp:.4f}")
    print(f"Recall:    {val_results.box.mr:.4f}")
    print(f"Time:      {elapsed/60:.1f} minutes")
    print("-"*50)

    return {
        'mAP50': val_results.box.map50,
        'mAP50-95': val_results.box.map,
        'precision': val_results.box.mp,
        'recall': val_results.box.mr,
        'time': elapsed
    }


def run_quick_hierarchical_test():
    """Run quick test on hierarchical role detection (3 classes)"""
    print("\n" + "="*70)
    print("EXPERIMENT 2: HIERARCHICAL ROLE DETECTION (3 classes)")
    print("="*70)

    data_yaml = './data/role_mini/data.yaml'

    if not os.path.exists(data_yaml):
        print("Creating mini role dataset...")
        create_role_mini_dataset(
            './data/yolo_unified',
            './data/role_mini',
            mini_size=2000
        )

    model = YOLO('yolov8s.pt')

    print("\nTraining role detection model (student/teacher/environment)...")
    print("Config: 30 epochs, batch=32, imgsz=640")

    start_time = time.time()

    results = model.train(
        data=data_yaml,
        epochs=30,
        imgsz=640,
        batch=32,
        name='quick_hierarchical_role',
        patience=0,
        save=True,
        plots=True,
        device=0,
        workers=0,
        verbose=True,
        exist_ok=True,
    )

    val_results = model.val()
    elapsed = time.time() - start_time

    print("\n" + "-"*50)
    print("HIERARCHICAL ROLE DETECTION RESULTS:")
    print("-"*50)
    print(f"mAP50:     {val_results.box.map50:.4f} ({val_results.box.map50*100:.2f}%)")
    print(f"mAP50-95:  {val_results.box.map:.4f}")
    print(f"Precision: {val_results.box.mp:.4f}")
    print(f"Recall:    {val_results.box.mr:.4f}")
    print(f"Time:      {elapsed/60:.1f} minutes")
    print("-"*50)

    return {
        'mAP50': val_results.box.map50,
        'mAP50-95': val_results.box.map,
        'precision': val_results.box.mp,
        'recall': val_results.box.mr,
        'time': elapsed
    }


def compare_results(flat_results, hierarchical_results):
    """Compare and display results"""
    print("\n" + "="*70)
    print("COMPARISON: FLAT vs HIERARCHICAL")
    print("="*70)

    print(f"\n{'Metric':<15} {'Flat 14-class':<20} {'Hierarchical 3-class':<20} {'Improvement':<15}")
    print("-"*70)

    metrics = ['mAP50', 'mAP50-95', 'precision', 'recall']
    for metric in metrics:
        flat_val = flat_results[metric]
        hier_val = hierarchical_results[metric]
        improvement = ((hier_val - flat_val) / flat_val * 100) if flat_val > 0 else 0

        print(f"{metric:<15} {flat_val:<20.4f} {hier_val:<20.4f} {improvement:>+.1f}%")

    flat_time = flat_results['time'] / 60
    hier_time = hierarchical_results['time'] / 60
    print(f"{'Time (min)':<15} {flat_time:<20.1f} {hier_time:<20.1f}")

    print("\n" + "="*70)
    print("ANALYSIS:")
    print("="*70)

    mAP_improvement = hierarchical_results['mAP50'] - flat_results['mAP50']

    if mAP_improvement > 0.1:  # >10% improvement
        print(f"✅ HIERARCHICAL IS SIGNIFICANTLY BETTER (+{mAP_improvement*100:.1f}% mAP50)")
        print("   → Proceed with full hierarchical training!")
        print("   → This validates your paper's hypothesis")
    elif mAP_improvement > 0.05:  # 5-10% improvement
        print(f"✅ HIERARCHICAL SHOWS IMPROVEMENT (+{mAP_improvement*100:.1f}% mAP50)")
        print("   → Worth investigating further with full training")
    elif mAP_improvement > 0:
        print(f"⚠️  HIERARCHICAL SLIGHTLY BETTER (+{mAP_improvement*100:.1f}% mAP50)")
        print("   → May need more epochs or tuning")
    else:
        print(f"❌ NO IMPROVEMENT ({mAP_improvement*100:.1f}% mAP50)")
        print("   → Need to investigate the approach")

    print("="*70)

    # Save results to file
    with open('quick_comparison_results.txt', 'w') as f:
        f.write("QUICK COMPARISON TEST RESULTS\n")
        f.write("="*50 + "\n\n")
        f.write("FLAT 14-CLASS:\n")
        for k, v in flat_results.items():
            f.write(f"  {k}: {v}\n")
        f.write("\nHIERARCHICAL 3-CLASS:\n")
        for k, v in hierarchical_results.items():
            f.write(f"  {k}: {v}\n")
        f.write(f"\nmAP50 Improvement: {mAP_improvement*100:.2f}%\n")

    print("\nResults saved to: quick_comparison_results.txt")


if __name__ == '__main__':
    print("="*70)
    print("QUICK COMPARISON TEST: FLAT vs HIERARCHICAL")
    print("="*70)
    print("\nThis test will run two experiments:")
    print("1. Flat 14-class detection (baseline)")
    print("2. Hierarchical role detection (3 classes)")
    print("\nEstimated time: ~2-3 hours total")
    print("="*70)

    # Prepare datasets first
    print("\nStep 1: Preparing datasets...")

    src_base = './data/yolo_unified'

    if not os.path.exists('./data/flat_mini/data.yaml'):
        create_flat_comparison_dataset(src_base, './data/flat_mini', use_mini=True, mini_size=2000)

    if not os.path.exists('./data/role_mini/data.yaml'):
        create_role_mini_dataset(src_base, './data/role_mini', mini_size=2000)

    print("\nDatasets ready!")

    # Run experiments
    print("\nStep 2: Running experiments...")

    flat_results = run_quick_flat_test()
    hierarchical_results = run_quick_hierarchical_test()

    # Compare
    print("\nStep 3: Comparing results...")
    compare_results(flat_results, hierarchical_results)

    print("\n" + "="*70)
    print("QUICK COMPARISON TEST COMPLETE!")
    print("="*70)
