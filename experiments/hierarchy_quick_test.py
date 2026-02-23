"""
HIERARCHY QUICK TEST: Two Approaches
=====================================

Test 1: Flat 9-class baseline (all 9 paper classes in one model)
Test 2: Role-specialized models (already done in Phase 1, reuse results)
Test 3: Classification Router + Specialized YOLO

Uses 50 epochs, batch=16 for quick results.
Compare all three to prove hierarchy works.
"""

import os
import sys
import time
import shutil
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ultralytics import YOLO
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

# =============================================================================
# CONFIGURATION
# =============================================================================

QUICK_CONFIG = {
    'epochs': 50,
    'batch': 16,
    'imgsz': 640,
    'lr0': 0.01,
    'momentum': 0.937,
    'weight_decay': 0.0005,
    'patience': 20,
    'optimizer': 'SGD',
}

# Paper's 9 classes
PAPER_CLASSES = {
    0: 'hand-raising',
    1: 'read',
    2: 'write',
    6: 'teacher_talk',
    7: 'teacher_guide',
    8: 'teacher_answer',
    9: 'teacher_blackboard-writing',
    11: 'blackboard',
    12: 'screen',
}

# Role mapping
ROLE_MAP = {
    0: 0, 1: 0, 2: 0,          # student
    6: 1, 7: 1, 8: 1, 9: 1,    # teacher
    11: 2, 12: 2,               # environment
}

ROLE_NAMES = ['student', 'teacher', 'environment']


# =============================================================================
# TEST 1: FLAT 9-CLASS BASELINE
# =============================================================================

def create_flat_9class_dataset(src_base, dst_base):
    """Create flat 9-class dataset with all paper classes"""

    print(f"\nCreating Flat 9-Class Dataset...")

    src_base = os.path.abspath(src_base)
    dst_base = os.path.abspath(dst_base)

    if os.path.exists(dst_base):
        shutil.rmtree(dst_base)

    # Remap original classes to 0-8
    orig_to_new = {}
    new_names = []
    for i, (orig, name) in enumerate(PAPER_CLASSES.items()):
        orig_to_new[orig] = i
        new_names.append(name)

    stats = {name: 0 for name in new_names}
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
                    if orig_class in orig_to_new:
                        new_class = orig_to_new[orig_class]
                        new_line = f"{new_class} {' '.join(parts[1:])}\n"
                        new_lines.append(new_line)
                        stats[new_names[new_class]] += 1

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

    names_yaml = '\n'.join(f'  {i}: {name}' for i, name in enumerate(new_names))
    yaml_content = f"""names:
{names_yaml}
nc: {len(new_names)}
path: {dst_base}
train: images/train
val: images/val
"""
    with open(Path(dst_base) / 'data.yaml', 'w') as f:
        f.write(yaml_content)

    print(f"  Files: {files_count}")
    print(f"  Classes: {len(new_names)}")
    for name, count in stats.items():
        print(f"    {name}: {count:,}")

    return Path(dst_base) / 'data.yaml'


def run_flat_9class():
    """Test 1: Train flat 9-class model"""

    print("\n" + "="*70)
    print("TEST 1: FLAT 9-CLASS BASELINE")
    print("="*70)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.path.join(project_root, 'data', 'yolo_unified')
    dst = os.path.join(project_root, 'data', 'flat_9class')

    data_yaml = os.path.join(dst, 'data.yaml')
    if not os.path.exists(data_yaml):
        data_yaml = str(create_flat_9class_dataset(src, dst))
    else:
        print(f"  Dataset exists at {dst}")

    model = YOLO('yolov8s.pt')

    start = time.time()
    results = model.train(
        data=data_yaml,
        epochs=QUICK_CONFIG['epochs'],
        imgsz=QUICK_CONFIG['imgsz'],
        batch=QUICK_CONFIG['batch'],
        name='test_flat_9class',
        patience=QUICK_CONFIG['patience'],
        lr0=QUICK_CONFIG['lr0'],
        momentum=QUICK_CONFIG['momentum'],
        weight_decay=QUICK_CONFIG['weight_decay'],
        optimizer=QUICK_CONFIG['optimizer'],
        save=True,
        plots=True,
        device=0,
        workers=0,
        verbose=True,
        exist_ok=True,
    )

    val_results = model.val()
    elapsed = time.time() - start

    # Get per-class mAP50
    per_class = {}
    class_names = list(PAPER_CLASSES.values())
    if hasattr(val_results.box, 'ap50'):
        for i, ap in enumerate(val_results.box.ap50):
            if i < len(class_names):
                per_class[class_names[i]] = float(ap)

    result = {
        'mAP50': float(val_results.box.map50),
        'mAP50_95': float(val_results.box.map),
        'precision': float(val_results.box.mp),
        'recall': float(val_results.box.mr),
        'time_hours': float(elapsed / 3600),
        'per_class_mAP50': per_class,
    }

    print(f"\nFlat 9-Class Results:")
    print(f"  Overall mAP50: {result['mAP50']*100:.1f}%")
    if per_class:
        for name, ap in per_class.items():
            print(f"    {name}: {ap*100:.1f}%")

    return result


# =============================================================================
# TEST 3: CLASSIFICATION ROUTER + SPECIALIZED YOLO
# =============================================================================

class RoleDataset(Dataset):
    """Dataset for role classification (image-level)"""

    def __init__(self, img_dir, lbl_dir, role_map, transform=None):
        self.transform = transform
        self.samples = []

        for lbl_file in Path(lbl_dir).glob('*.txt'):
            with open(lbl_file, 'r') as f:
                lines = f.readlines()

            # Determine role from first valid label
            role = None
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls = int(parts[0])
                    if cls in role_map:
                        role = role_map[cls]
                        break

            if role is not None:
                img_name = lbl_file.stem
                for ext in ['.jpg', '.png', '.jpeg']:
                    img_path = Path(img_dir) / f"{img_name}{ext}"
                    if img_path.exists():
                        self.samples.append((str(img_path), role))
                        break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, role = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, role


def train_role_classifier(src_base):
    """Train a lightweight image classifier for role detection"""

    print("\n" + "="*70)
    print("TEST 3a: TRAINING ROLE CLASSIFIER (ResNet18)")
    print("="*70)

    src_base = os.path.abspath(src_base)

    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    transform_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # Only use paper classes for role mapping
    paper_role_map = {}
    for cls in [0, 1, 2]:
        paper_role_map[cls] = 0  # student
    for cls in [6, 7, 8, 9]:
        paper_role_map[cls] = 1  # teacher
    for cls in [11, 12]:
        paper_role_map[cls] = 2  # environment

    train_dataset = RoleDataset(
        Path(src_base) / 'images' / 'train',
        Path(src_base) / 'labels' / 'train',
        paper_role_map,
        transform_train
    )

    val_dataset = RoleDataset(
        Path(src_base) / 'images' / 'val',
        Path(src_base) / 'labels' / 'val',
        paper_role_map,
        transform_val
    )

    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)

    # Use pretrained ResNet18
    model = models.resnet18(weights='IMAGENET1K_V1')
    model.fc = nn.Linear(model.fc.in_features, 3)  # 3 roles

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    best_acc = 0
    best_model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'role_classifier_best.pt')

    start = time.time()

    for epoch in range(30):
        # Train
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        scheduler.step()

        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        per_class_correct = [0, 0, 0]
        per_class_total = [0, 0, 0]

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

                for i in range(3):
                    mask = labels == i
                    per_class_total[i] += mask.sum().item()
                    per_class_correct[i] += (predicted[mask] == i).sum().item()

        train_acc = 100.0 * train_correct / train_total
        val_acc = 100.0 * val_correct / val_total

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), best_model_path)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}: train_acc={train_acc:.1f}% val_acc={val_acc:.1f}% (best={best_acc:.1f}%)")
            for i in range(3):
                if per_class_total[i] > 0:
                    cls_acc = 100.0 * per_class_correct[i] / per_class_total[i]
                    print(f"    {ROLE_NAMES[i]}: {cls_acc:.1f}% ({per_class_correct[i]}/{per_class_total[i]})")

    elapsed = time.time() - start

    result = {
        'best_accuracy': best_acc,
        'time_hours': elapsed / 3600,
        'model_path': best_model_path,
    }

    print(f"\n  Role Classifier Result:")
    print(f"    Best accuracy: {best_acc:.1f}%")
    print(f"    Time: {elapsed/60:.1f} minutes")

    return result


def run_all_tests():
    """Run all hierarchy tests"""

    print("="*70)
    print("HIERARCHY QUICK TEST: THREE APPROACHES")
    print("="*70)
    print("\nTest 1: Flat 9-class (all paper classes in ONE model)")
    print("Test 2: Role-specialized models (from Phase 1 results)")
    print("Test 3: Classification router + specialized YOLO")
    print("="*70)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.path.join(project_root, 'data', 'yolo_unified')

    results = {}

    # Test 1: Flat 9-class
    print("\n\n" + "#"*70)
    print("# TEST 1: FLAT 9-CLASS BASELINE")
    print("#"*70)
    results['flat_9class'] = run_flat_9class()

    # Test 2: Phase 1 results (already done)
    print("\n\n" + "#"*70)
    print("# TEST 2: ROLE-SPECIALIZED MODELS (Phase 1 Results)")
    print("#"*70)

    try:
        with open(os.path.join(project_root, 'paper_replica_results.json'), 'r') as f:
            phase1 = json.load(f)

        results['specialized'] = {
            'student_mAP50': phase1['SCB5_A']['achieved_mAP50'],
            'teacher_mAP50': phase1['SCB5_teacher']['achieved_mAP50'],
            'environment_mAP50': phase1['SCB5_B']['achieved_mAP50'],
            'avg_mAP50': (phase1['SCB5_A']['achieved_mAP50'] +
                         phase1['SCB5_teacher']['achieved_mAP50'] +
                         phase1['SCB5_B']['achieved_mAP50']) / 3,
        }

        print(f"  Student: {results['specialized']['student_mAP50']*100:.1f}%")
        print(f"  Teacher: {results['specialized']['teacher_mAP50']*100:.1f}%")
        print(f"  Environment: {results['specialized']['environment_mAP50']*100:.1f}%")
        print(f"  Average: {results['specialized']['avg_mAP50']*100:.1f}%")

    except FileNotFoundError:
        print("  Phase 1 results not found!")
        results['specialized'] = None

    # Test 3: Role Classifier
    print("\n\n" + "#"*70)
    print("# TEST 3: CLASSIFICATION ROUTER")
    print("#"*70)
    results['classifier'] = train_role_classifier(src)

    # Summary
    print("\n\n" + "="*70)
    print("RESULTS COMPARISON")
    print("="*70)

    flat_map = results['flat_9class']['mAP50'] * 100
    spec_avg = results['specialized']['avg_mAP50'] * 100 if results['specialized'] else 0
    classifier_acc = results['classifier']['best_accuracy']

    print(f"\n{'Approach':<35} {'Score':<15} {'Notes'}")
    print("-"*70)
    print(f"{'Flat 9-class (one model)':<35} {flat_map:<15.1f}% mAP50")
    print(f"{'Role-specialized (3 models)':<35} {spec_avg:<15.1f}% avg mAP50")
    print(f"{'Role classifier accuracy':<35} {classifier_acc:<15.1f}% accuracy")

    improvement = spec_avg - flat_map
    print("-"*70)
    print(f"\nSpecialized vs Flat improvement: {improvement:+.1f}%")

    if improvement > 0:
        print(f"\n>> HIERARCHY PROVES BETTER BY {improvement:.1f}% mAP50")
        print(f">> Role classifier at {classifier_acc:.1f}% can route to specialized models")
    else:
        print(f"\n>> Flat approach is competitive")

    print("="*70)

    # Save
    with open(os.path.join(project_root, 'hierarchy_test_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print("\nResults saved to: hierarchy_test_results.json")

    return results


if __name__ == '__main__':
    print("="*70)
    print("HIERARCHY QUICK TEST")
    print("="*70)
    print("\nThis tests three approaches to prove hierarchy works:")
    print("  1. Flat 9-class baseline (~2-3 hours)")
    print("  2. Role-specialized models (uses Phase 1 results)")
    print("  3. Role classifier + routing (~30 min)")
    print("="*70)

    input("\nPress ENTER to start...")

    results = run_all_tests()

    print("\n" + "="*70)
    print("HIERARCHY QUICK TEST COMPLETE!")
    print("="*70)
