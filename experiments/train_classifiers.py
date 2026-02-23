"""
Train Flat and Hierarchical Classifiers
========================================

Trains both models on the cropped classification dataset
for direct comparison.

Usage:
    python experiments/train_classifiers.py --model flat
    python experiments/train_classifiers.py --model hierarchical
    python experiments/train_classifiers.py --model both
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    'epochs': 300,           # Train longer
    'batch_size': 32,
    'lr': 0.001,
    'weight_decay': 1e-4,
    'img_size': 224,
    'backbone': 'resnet50',
    'patience': 50,          # Stop if no improvement for 50 epochs
    'num_workers': 4,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}

# Hierarchy mapping: class_name -> (role, action)
HIERARCHY = {
    'student_hand-raising': ('student', 'hand-raising'),
    'student_read': ('student', 'read'),
    'student_write': ('student', 'write'),
    'student_stand': ('student', 'stand'),
    'student_talk': ('student', 'talk'),
    'student_discuss': ('student', 'discuss'),
    'teacher_talk': ('teacher', 'talk'),
    'teacher_guide': ('teacher', 'guide'),
    'teacher_answer': ('teacher', 'answer'),
    'teacher_blackboard-writing': ('teacher', 'blackboard-writing'),
    'teacher_teacher': ('teacher', 'teacher'),
    'teacher_screen-writing': ('teacher', 'screen-writing'),
    'environment_blackboard': ('environment', 'blackboard'),
    'environment_screen': ('environment', 'screen'),
}

ROLES = ['student', 'teacher', 'environment']
ROLE_TO_IDX = {r: i for i, r in enumerate(ROLES)}


# =============================================================================
# DATA LOADING
# =============================================================================

def get_transforms(img_size, is_train=True):
    """Get image transforms for training/validation."""
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])


def get_class_weights(dataset):
    """Calculate class weights for imbalanced data."""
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
    """Get per-sample weights for WeightedRandomSampler."""
    class_counts = defaultdict(int)
    for _, label in dataset.samples:
        class_counts[label] += 1

    total = sum(class_counts.values())
    class_weights = {c: total / count for c, count in class_counts.items()}

    sample_weights = [class_weights[label] for _, label in dataset.samples]
    return sample_weights


def load_data(data_dir, config):
    """Load training and validation datasets."""

    train_transform = get_transforms(config['img_size'], is_train=True)
    val_transform = get_transforms(config['img_size'], is_train=False)

    train_dataset = datasets.ImageFolder(
        os.path.join(data_dir, 'train'),
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        os.path.join(data_dir, 'val'),
        transform=val_transform
    )

    # Weighted sampler for class imbalance
    sample_weights = get_sample_weights(train_dataset)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        sampler=sampler,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    # Class info
    class_names = train_dataset.classes
    class_to_idx = train_dataset.class_to_idx

    print(f"Loaded {len(train_dataset):,} training samples")
    print(f"Loaded {len(val_dataset):,} validation samples")
    print(f"Classes: {len(class_names)}")

    return train_loader, val_loader, class_names, class_to_idx


# =============================================================================
# MODELS
# =============================================================================

class FlatClassifier(nn.Module):
    """Flat classification - all classes treated independently."""

    def __init__(self, num_classes, backbone='resnet50'):
        super().__init__()

        if backbone == 'resnet50':
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif backbone == 'resnet18':
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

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
    """
    Hierarchical classification with two heads:
    - Role head: student/teacher/environment (3 classes)
    - Action head: specific behavior (14 classes)

    Loss = alpha * L_role + beta * L_action
    """

    def __init__(self, num_classes, num_roles=3, backbone='resnet50',
                 role_weight=0.3, action_weight=0.7):
        super().__init__()

        self.num_classes = num_classes
        self.num_roles = num_roles
        self.role_weight = role_weight
        self.action_weight = action_weight

        if backbone == 'resnet50':
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif backbone == 'resnet18':
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # Shared feature layer
        self.shared = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # Role head (coarse classification)
        self.role_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_roles)
        )

        # Action head (fine classification)
        self.action_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        shared = self.shared(features)

        role_out = self.role_head(shared)
        action_out = self.action_head(shared)

        return role_out, action_out


# =============================================================================
# TRAINING
# =============================================================================

def train_flat(model, train_loader, val_loader, class_names, config, save_dir):
    """Train flat classifier."""

    device = config['device']
    model = model.to(device)

    # Class weights for imbalanced data
    class_weights = get_class_weights(train_loader.dataset).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.AdamW(model.parameters(), lr=config['lr'],
                           weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
                                                      patience=5, factor=0.5)

    best_acc = 0.0
    patience_counter = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    print(f"\nTraining Flat Classifier ({len(class_names)} classes)")
    print("="*60)

    for epoch in range(config['epochs']):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        train_loss /= train_total
        train_acc = 100.0 * train_correct / train_total

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss /= val_total
        val_acc = 100.0 * val_correct / val_total

        scheduler.step(val_acc)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch+1:3d}/{config['epochs']} | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'class_names': class_names,
            }, os.path.join(save_dir, 'flat_best.pt'))
        else:
            patience_counter += 1

        if patience_counter >= config['patience']:
            print(f"Early stopping at epoch {epoch+1}")
            break

    print(f"\nBest Validation Accuracy: {best_acc:.2f}%")

    return best_acc, history


def train_hierarchical(model, train_loader, val_loader, class_names, class_to_idx,
                       config, save_dir):
    """Train hierarchical classifier."""

    device = config['device']
    model = model.to(device)

    # Build class -> role mapping
    class_to_role = {}
    for class_name, (role, action) in HIERARCHY.items():
        if class_name in class_to_idx:
            class_to_role[class_to_idx[class_name]] = ROLE_TO_IDX[role]

    # Class weights
    class_weights = get_class_weights(train_loader.dataset).to(device)
    action_criterion = nn.CrossEntropyLoss(weight=class_weights)
    role_criterion = nn.CrossEntropyLoss()  # Roles are more balanced

    optimizer = optim.AdamW(model.parameters(), lr=config['lr'],
                           weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
                                                      patience=5, factor=0.5)

    best_acc = 0.0
    patience_counter = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [],
               'train_role_acc': [], 'val_role_acc': []}

    print(f"\nTraining Hierarchical Classifier")
    print(f"  Roles: {len(ROLES)}, Actions: {len(class_names)}")
    print(f"  Loss weights: role={model.role_weight}, action={model.action_weight}")
    print("="*60)

    for epoch in range(config['epochs']):
        # Training
        model.train()
        train_loss = 0.0
        train_action_correct = 0
        train_role_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # Get role labels from action labels
            role_labels = torch.tensor([class_to_role[l.item()] for l in labels],
                                       device=device)

            optimizer.zero_grad()
            role_out, action_out = model(images)

            role_loss = role_criterion(role_out, role_labels)
            action_loss = action_criterion(action_out, labels)
            loss = model.role_weight * role_loss + model.action_weight * action_loss

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, action_pred = action_out.max(1)
            _, role_pred = role_out.max(1)
            train_total += labels.size(0)
            train_action_correct += action_pred.eq(labels).sum().item()
            train_role_correct += role_pred.eq(role_labels).sum().item()

        train_loss /= train_total
        train_acc = 100.0 * train_action_correct / train_total
        train_role_acc = 100.0 * train_role_correct / train_total

        # Validation
        model.eval()
        val_loss = 0.0
        val_action_correct = 0
        val_role_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                role_labels = torch.tensor([class_to_role[l.item()] for l in labels],
                                          device=device)

                role_out, action_out = model(images)

                role_loss = role_criterion(role_out, role_labels)
                action_loss = action_criterion(action_out, labels)
                loss = model.role_weight * role_loss + model.action_weight * action_loss

                val_loss += loss.item() * images.size(0)
                _, action_pred = action_out.max(1)
                _, role_pred = role_out.max(1)
                val_total += labels.size(0)
                val_action_correct += action_pred.eq(labels).sum().item()
                val_role_correct += role_pred.eq(role_labels).sum().item()

        val_loss /= val_total
        val_acc = 100.0 * val_action_correct / val_total
        val_role_acc = 100.0 * val_role_correct / val_total

        scheduler.step(val_acc)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['train_role_acc'].append(train_role_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_role_acc'].append(val_role_acc)

        print(f"Epoch {epoch+1:3d}/{config['epochs']} | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%, Role: {train_role_acc:.2f}% | "
              f"Val Acc: {val_acc:.2f}%, Role: {val_role_acc:.2f}%")

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_role_acc': val_role_acc,
                'class_names': class_names,
            }, os.path.join(save_dir, 'hierarchical_best.pt'))
        else:
            patience_counter += 1

        if patience_counter >= config['patience']:
            print(f"Early stopping at epoch {epoch+1}")
            break

    print(f"\nBest Validation Accuracy: {best_acc:.2f}%")

    return best_acc, history


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Train classifiers')
    parser.add_argument('--model', type=str, default='both',
                       choices=['flat', 'hierarchical', 'both'],
                       help='Which model to train')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--backbone', type=str, default='resnet50',
                       choices=['resnet18', 'resnet50'])
    args = parser.parse_args()

    # Update config
    CONFIG['epochs'] = args.epochs
    CONFIG['batch_size'] = args.batch_size
    CONFIG['lr'] = args.lr
    CONFIG['backbone'] = args.backbone

    # Paths
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'data' / 'classification'
    save_dir = project_root / 'models'
    save_dir.mkdir(exist_ok=True)

    print("="*60)
    print("CLASSIFIER TRAINING")
    print("="*60)
    print(f"Data: {data_dir}")
    print(f"Device: {CONFIG['device']}")
    print(f"Backbone: {CONFIG['backbone']}")
    print(f"Epochs: {CONFIG['epochs']}")
    print(f"Batch size: {CONFIG['batch_size']}")
    print("="*60)

    # Check data exists
    if not data_dir.exists():
        print(f"\nERROR: Data directory not found: {data_dir}")
        print("Run create_classification_dataset.py first!")
        return

    # Load data
    train_loader, val_loader, class_names, class_to_idx = load_data(data_dir, CONFIG)
    num_classes = len(class_names)

    results = {}

    # Train Flat Classifier
    if args.model in ['flat', 'both']:
        print("\n" + "="*60)
        print("TRAINING FLAT CLASSIFIER")
        print("="*60)

        flat_model = FlatClassifier(num_classes, backbone=CONFIG['backbone'])
        start_time = time.time()
        flat_acc, flat_history = train_flat(
            flat_model, train_loader, val_loader, class_names, CONFIG, save_dir
        )
        flat_time = time.time() - start_time

        results['flat'] = {
            'accuracy': flat_acc,
            'time_hours': flat_time / 3600,
            'history': flat_history,
        }

    # Train Hierarchical Classifier
    if args.model in ['hierarchical', 'both']:
        print("\n" + "="*60)
        print("TRAINING HIERARCHICAL CLASSIFIER")
        print("="*60)

        hier_model = HierarchicalClassifier(num_classes, num_roles=len(ROLES),
                                            backbone=CONFIG['backbone'])
        start_time = time.time()
        hier_acc, hier_history = train_hierarchical(
            hier_model, train_loader, val_loader, class_names, class_to_idx,
            CONFIG, save_dir
        )
        hier_time = time.time() - start_time

        results['hierarchical'] = {
            'accuracy': hier_acc,
            'time_hours': hier_time / 3600,
            'history': hier_history,
        }

    # Summary
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)

    for model_name, res in results.items():
        print(f"\n{model_name.upper()}:")
        print(f"  Best Accuracy: {res['accuracy']:.2f}%")
        print(f"  Training Time: {res['time_hours']:.2f} hours")

    if 'flat' in results and 'hierarchical' in results:
        diff = results['hierarchical']['accuracy'] - results['flat']['accuracy']
        print(f"\nDifference (Hierarchical - Flat): {diff:+.2f}%")

    # Save results
    results_file = project_root / 'classification_results.json'

    # Convert history lists for JSON
    json_results = {}
    for model_name, res in results.items():
        json_results[model_name] = {
            'accuracy': res['accuracy'],
            'time_hours': res['time_hours'],
        }

    with open(results_file, 'w') as f:
        json.dump(json_results, f, indent=2)

    print(f"\nResults saved to: {results_file}")
    print("="*60)


if __name__ == '__main__':
    main()
