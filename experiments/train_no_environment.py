"""
Train Classifiers WITHOUT Environment Classes
==============================================

Only Student (6 classes) and Teacher (6 classes) = 12 total classes
This removes the problematic environment_blackboard/screen confusion.
"""

import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
from collections import defaultdict

from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from torchvision import datasets, transforms, models

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    'epochs': 150,
    'batch_size': 32,
    'lr': 0.001,
    'weight_decay': 1e-4,
    'img_size': 224,
    'patience': 30,
    'num_workers': 0,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}

# Only student and teacher classes (no environment)
VALID_CLASSES = [
    'student_discuss',
    'student_hand-raising',
    'student_read',
    'student_stand',
    'student_talk',
    'student_write',
    'teacher_answer',
    'teacher_blackboard-writing',
    'teacher_guide',
    'teacher_screen-writing',
    'teacher_talk',
    'teacher_teacher',
]

HIERARCHY = {
    'student_discuss': ('student', 'discuss'),
    'student_hand-raising': ('student', 'hand-raising'),
    'student_read': ('student', 'read'),
    'student_stand': ('student', 'stand'),
    'student_talk': ('student', 'talk'),
    'student_write': ('student', 'write'),
    'teacher_answer': ('teacher', 'answer'),
    'teacher_blackboard-writing': ('teacher', 'blackboard-writing'),
    'teacher_guide': ('teacher', 'guide'),
    'teacher_screen-writing': ('teacher', 'screen-writing'),
    'teacher_talk': ('teacher', 'talk'),
    'teacher_teacher': ('teacher', 'teacher'),
}

ROLES = ['student', 'teacher']


# =============================================================================
# MODELS
# =============================================================================

class FlatClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)


class HierarchicalClassifier(nn.Module):
    def __init__(self, num_classes, num_roles=2):
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.shared = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.role_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_roles)
        )

        self.action_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

        self.role_weight = 0.3
        self.action_weight = 0.7

    def forward(self, x):
        features = self.backbone(x)
        shared = self.shared(features)
        return self.role_head(shared), self.action_head(shared)


# =============================================================================
# DATA
# =============================================================================

def get_transforms(img_size, is_train=True):
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def filter_dataset(dataset, valid_classes):
    """Filter dataset to only include valid classes."""

    # Find indices of valid classes
    valid_class_indices = [dataset.class_to_idx[c] for c in valid_classes if c in dataset.class_to_idx]

    # Create new class mapping (reindex from 0)
    old_to_new = {old: new for new, old in enumerate(valid_class_indices)}
    new_class_names = [dataset.classes[i] for i in valid_class_indices]

    # Filter samples
    filtered_samples = []
    for path, label in dataset.samples:
        if label in old_to_new:
            filtered_samples.append((path, old_to_new[label]))

    # Update dataset
    dataset.samples = filtered_samples
    dataset.targets = [s[1] for s in filtered_samples]
    dataset.classes = new_class_names
    dataset.class_to_idx = {c: i for i, c in enumerate(new_class_names)}

    return dataset


def get_class_weights(dataset):
    class_counts = defaultdict(int)
    for _, label in dataset.samples:
        class_counts[label] += 1

    total = sum(class_counts.values())
    num_classes = len(class_counts)

    weights = []
    for i in range(num_classes):
        count = class_counts.get(i, 1)
        weights.append(total / (num_classes * count))

    return torch.FloatTensor(weights)


def get_sample_weights(dataset):
    class_counts = defaultdict(int)
    for _, label in dataset.samples:
        class_counts[label] += 1

    total = sum(class_counts.values())
    class_weights = {c: total / count for c, count in class_counts.items()}

    return [class_weights[label] for _, label in dataset.samples]


# =============================================================================
# TRAINING
# =============================================================================

def train_flat(model, train_loader, val_loader, config, save_path):
    device = config['device']
    model = model.to(device)

    class_weights = get_class_weights(train_loader.dataset).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=10, factor=0.5)

    best_acc = 0.0
    patience_counter = 0

    print("\nTraining Flat Classifier (No Environment)...")

    for epoch in range(config['epochs']):
        model.train()
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        train_acc = 100.0 * train_correct / train_total

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = 100.0 * val_correct / val_total
        scheduler.step(val_acc)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}: Train {train_acc:.2f}%, Val {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save({'model_state_dict': model.state_dict(), 'val_acc': val_acc}, save_path)
        else:
            patience_counter += 1

        if patience_counter >= config['patience']:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    print(f"  Best accuracy: {best_acc:.2f}%")
    return best_acc


def train_hierarchical(model, train_loader, val_loader, class_names, config, save_path):
    device = config['device']
    model = model.to(device)

    # Build class -> role mapping
    role_to_idx = {r: i for i, r in enumerate(ROLES)}
    class_to_role = {}
    for idx, name in enumerate(class_names):
        if name in HIERARCHY:
            class_to_role[idx] = role_to_idx[HIERARCHY[name][0]]

    class_weights = get_class_weights(train_loader.dataset).to(device)
    action_criterion = nn.CrossEntropyLoss(weight=class_weights)
    role_criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=10, factor=0.5)

    best_acc = 0.0
    patience_counter = 0

    print("\nTraining Hierarchical Classifier (No Environment)...")

    for epoch in range(config['epochs']):
        model.train()
        train_correct = 0
        train_role_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            role_labels = torch.tensor([class_to_role[l.item()] for l in labels], device=device)

            optimizer.zero_grad()
            role_out, action_out = model(images)

            role_loss = role_criterion(role_out, role_labels)
            action_loss = action_criterion(action_out, labels)
            loss = model.role_weight * role_loss + model.action_weight * action_loss

            loss.backward()
            optimizer.step()

            _, action_pred = action_out.max(1)
            _, role_pred = role_out.max(1)
            train_total += labels.size(0)
            train_correct += action_pred.eq(labels).sum().item()
            train_role_correct += role_pred.eq(role_labels).sum().item()

        train_acc = 100.0 * train_correct / train_total
        train_role_acc = 100.0 * train_role_correct / train_total

        # Validation
        model.eval()
        val_correct = 0
        val_role_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                role_labels = torch.tensor([class_to_role[l.item()] for l in labels], device=device)

                role_out, action_out = model(images)
                _, action_pred = action_out.max(1)
                _, role_pred = role_out.max(1)

                val_total += labels.size(0)
                val_correct += action_pred.eq(labels).sum().item()
                val_role_correct += role_pred.eq(role_labels).sum().item()

        val_acc = 100.0 * val_correct / val_total
        val_role_acc = 100.0 * val_role_correct / val_total
        scheduler.step(val_acc)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}: Train {train_acc:.2f}%, Val {val_acc:.2f}%, Role {val_role_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'val_role_acc': val_role_acc
            }, save_path)
        else:
            patience_counter += 1

        if patience_counter >= config['patience']:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    print(f"  Best accuracy: {best_acc:.2f}%")
    return best_acc


# =============================================================================
# MAIN
# =============================================================================

def main():
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'data' / 'classification'
    save_dir = project_root / 'models'
    save_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print("TRAINING WITHOUT ENVIRONMENT CLASSES")
    print("=" * 60)
    print(f"Device: {CONFIG['device']}")
    print(f"Classes: {len(VALID_CLASSES)} (6 student + 6 teacher)")
    print("=" * 60)

    # Load and filter data
    train_transform = get_transforms(CONFIG['img_size'], is_train=True)
    val_transform = get_transforms(CONFIG['img_size'], is_train=False)

    train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=train_transform)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=val_transform)

    print(f"\nOriginal: {len(train_dataset)} train, {len(val_dataset)} val")

    train_dataset = filter_dataset(train_dataset, VALID_CLASSES)
    val_dataset = filter_dataset(val_dataset, VALID_CLASSES)

    print(f"Filtered: {len(train_dataset)} train, {len(val_dataset)} val")
    print(f"Classes: {train_dataset.classes}")

    # Create loaders
    sample_weights = get_sample_weights(train_dataset)
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'],
                              sampler=sampler, num_workers=CONFIG['num_workers'])
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'],
                            shuffle=False, num_workers=CONFIG['num_workers'])

    num_classes = len(train_dataset.classes)
    class_names = train_dataset.classes

    results = {}
    start_time = time.time()

    # Train Flat
    flat_model = FlatClassifier(num_classes)
    flat_acc = train_flat(flat_model, train_loader, val_loader, CONFIG,
                          save_dir / 'flat_no_env_best.pt')
    results['flat'] = {'accuracy': flat_acc}

    # Train Hierarchical
    hier_model = HierarchicalClassifier(num_classes, num_roles=2)
    hier_acc = train_hierarchical(hier_model, train_loader, val_loader, class_names,
                                   CONFIG, save_dir / 'hierarchical_no_env_best.pt')
    results['hierarchical'] = {'accuracy': hier_acc}

    total_time = time.time() - start_time

    # Summary
    print("\n" + "=" * 60)
    print("RESULTS (WITHOUT ENVIRONMENT)")
    print("=" * 60)
    print(f"\nFlat Classifier:         {flat_acc:.2f}%")
    print(f"Hierarchical Classifier: {hier_acc:.2f}%")
    print(f"Difference:              {hier_acc - flat_acc:+.2f}%")
    print(f"\nTotal time: {total_time/3600:.2f} hours")

    # Compare with previous results
    prev_results = project_root / 'classification_results.json'
    if prev_results.exists():
        with open(prev_results) as f:
            prev = json.load(f)

        print("\n" + "-" * 60)
        print("COMPARISON WITH PREVIOUS (14 classes vs 12 classes)")
        print("-" * 60)
        print(f"{'Model':<25} {'14 classes':>15} {'12 classes':>15} {'Improvement':>15}")
        print("-" * 60)
        print(f"{'Flat':<25} {prev['flat']['accuracy']:>14.2f}% {flat_acc:>14.2f}% {flat_acc - prev['flat']['accuracy']:>+14.2f}%")
        print(f"{'Hierarchical':<25} {prev['hierarchical']['accuracy']:>14.2f}% {hier_acc:>14.2f}% {hier_acc - prev['hierarchical']['accuracy']:>+14.2f}%")

    # Save results
    results['total_time_hours'] = total_time / 3600
    results['classes'] = VALID_CLASSES

    with open(project_root / 'no_environment_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: no_environment_results.json")
    print("=" * 60)


if __name__ == '__main__':
    main()
