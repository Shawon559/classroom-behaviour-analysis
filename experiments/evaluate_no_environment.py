"""
Evaluate Models Without Environment
====================================

Detailed evaluation of 12-class models (no environment)
"""

import os
import sys
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import confusion_matrix, classification_report

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# =============================================================================
# CONFIG
# =============================================================================

VALID_CLASSES = [
    'student_discuss', 'student_hand-raising', 'student_read',
    'student_stand', 'student_talk', 'student_write',
    'teacher_answer', 'teacher_blackboard-writing', 'teacher_guide',
    'teacher_screen-writing', 'teacher_talk', 'teacher_teacher',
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
        self.backbone = models.resnet50(weights=None)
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
        self.backbone = models.resnet50(weights=None)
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

    def forward(self, x):
        features = self.backbone(x)
        shared = self.shared(features)
        return self.role_head(shared), self.action_head(shared)


# =============================================================================
# UTILS
# =============================================================================

def filter_dataset(dataset, valid_classes):
    valid_class_indices = [dataset.class_to_idx[c] for c in valid_classes if c in dataset.class_to_idx]
    old_to_new = {old: new for new, old in enumerate(valid_class_indices)}
    new_class_names = [dataset.classes[i] for i in valid_class_indices]

    filtered_samples = [(path, old_to_new[label]) for path, label in dataset.samples if label in old_to_new]

    dataset.samples = filtered_samples
    dataset.targets = [s[1] for s in filtered_samples]
    dataset.classes = new_class_names
    dataset.class_to_idx = {c: i for i, c in enumerate(new_class_names)}

    return dataset


def get_predictions(model, loader, device, is_hierarchical=False):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            if is_hierarchical:
                _, action_out = model(images)
                preds = action_out.argmax(dim=1).cpu().numpy()
            else:
                outputs = model(images)
                preds = outputs.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)


def analyze_error_severity(preds, labels, class_names):
    class_to_role = {}
    for i, name in enumerate(class_names):
        if name in HIERARCHY:
            class_to_role[i] = HIERARCHY[name][0]

    errors = {
        'total': 0,
        'same_role': 0,
        'cross_role': 0,
    }

    for pred, label in zip(preds, labels):
        if pred != label:
            errors['total'] += 1
            pred_role = class_to_role.get(pred, 'unknown')
            label_role = class_to_role.get(label, 'unknown')

            if pred_role == label_role:
                errors['same_role'] += 1
            else:
                errors['cross_role'] += 1

    return errors


def analyze_role_accuracy(preds, labels, class_names):
    role_to_idx = {r: i for i, r in enumerate(ROLES)}
    class_to_role = {}

    for i, name in enumerate(class_names):
        if name in HIERARCHY:
            class_to_role[i] = role_to_idx[HIERARCHY[name][0]]

    pred_roles = np.array([class_to_role.get(p, 0) for p in preds])
    true_roles = np.array([class_to_role.get(l, 0) for l in labels])

    role_accuracy = (pred_roles == true_roles).mean() * 100

    per_role = {}
    for role_name, role_idx in role_to_idx.items():
        mask = true_roles == role_idx
        if mask.sum() > 0:
            per_role[role_name] = (pred_roles[mask] == true_roles[mask]).mean() * 100

    return role_accuracy, per_role


def plot_confusion_matrix(cm, class_names, title, save_path):
    plt.figure(figsize=(12, 10))
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)

    plt.title(title, fontsize=14)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# =============================================================================
# MAIN
# =============================================================================

def main():
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'data' / 'classification'
    models_dir = project_root / 'models'
    output_dir = project_root / 'results' / 'no_environment_eval'
    output_dir.mkdir(parents=True, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("=" * 60)
    print("EVALUATING MODELS WITHOUT ENVIRONMENT")
    print("=" * 60)

    # Load data
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=transform)
    val_dataset = filter_dataset(val_dataset, VALID_CLASSES)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)

    class_names = val_dataset.classes
    num_classes = len(class_names)

    print(f"Classes: {num_classes}")
    print(f"Validation samples: {len(val_dataset)}")

    results = {}

    # Evaluate Flat
    print("\n" + "=" * 60)
    print("FLAT MODEL")
    print("=" * 60)

    flat_path = models_dir / 'flat_no_env_best.pt'
    flat_model = FlatClassifier(num_classes)
    checkpoint = torch.load(flat_path, map_location=device)
    flat_model.load_state_dict(checkpoint['model_state_dict'])
    flat_model = flat_model.to(device)

    flat_preds, flat_labels = get_predictions(flat_model, val_loader, device, is_hierarchical=False)
    flat_acc = (flat_preds == flat_labels).mean() * 100

    flat_role_acc, flat_per_role = analyze_role_accuracy(flat_preds, flat_labels, class_names)
    flat_errors = analyze_error_severity(flat_preds, flat_labels, class_names)

    print(f"Accuracy: {flat_acc:.2f}%")
    print(f"Role Accuracy: {flat_role_acc:.2f}%")
    print(f"Same-role errors: {flat_errors['same_role']} ({100*flat_errors['same_role']/max(1,flat_errors['total']):.1f}%)")
    print(f"Cross-role errors: {flat_errors['cross_role']} ({100*flat_errors['cross_role']/max(1,flat_errors['total']):.1f}%)")

    flat_cm = confusion_matrix(flat_labels, flat_preds)
    plot_confusion_matrix(flat_cm, class_names, 'Flat Classifier (No Environment)',
                         output_dir / 'flat_confusion_matrix.png')

    flat_report = classification_report(flat_labels, flat_preds, target_names=class_names, output_dict=True)

    results['flat'] = {
        'accuracy': flat_acc,
        'role_accuracy': flat_role_acc,
        'per_role_accuracy': flat_per_role,
        'error_severity': {
            'total_errors': flat_errors['total'],
            'same_role_errors': flat_errors['same_role'],
            'cross_role_errors': flat_errors['cross_role'],
            'same_role_pct': 100 * flat_errors['same_role'] / max(1, flat_errors['total']),
            'cross_role_pct': 100 * flat_errors['cross_role'] / max(1, flat_errors['total']),
        },
        'classification_report': flat_report,
    }

    # Evaluate Hierarchical
    print("\n" + "=" * 60)
    print("HIERARCHICAL MODEL")
    print("=" * 60)

    hier_path = models_dir / 'hierarchical_no_env_best.pt'
    hier_model = HierarchicalClassifier(num_classes, num_roles=2)
    checkpoint = torch.load(hier_path, map_location=device)
    hier_model.load_state_dict(checkpoint['model_state_dict'])
    hier_model = hier_model.to(device)

    hier_preds, hier_labels = get_predictions(hier_model, val_loader, device, is_hierarchical=True)
    hier_acc = (hier_preds == hier_labels).mean() * 100

    hier_role_acc, hier_per_role = analyze_role_accuracy(hier_preds, hier_labels, class_names)
    hier_errors = analyze_error_severity(hier_preds, hier_labels, class_names)

    print(f"Accuracy: {hier_acc:.2f}%")
    print(f"Role Accuracy: {hier_role_acc:.2f}%")
    print(f"Same-role errors: {hier_errors['same_role']} ({100*hier_errors['same_role']/max(1,hier_errors['total']):.1f}%)")
    print(f"Cross-role errors: {hier_errors['cross_role']} ({100*hier_errors['cross_role']/max(1,hier_errors['total']):.1f}%)")

    hier_cm = confusion_matrix(hier_labels, hier_preds)
    plot_confusion_matrix(hier_cm, class_names, 'Hierarchical Classifier (No Environment)',
                         output_dir / 'hierarchical_confusion_matrix.png')

    hier_report = classification_report(hier_labels, hier_preds, target_names=class_names, output_dict=True)

    results['hierarchical'] = {
        'accuracy': hier_acc,
        'role_accuracy': hier_role_acc,
        'per_role_accuracy': hier_per_role,
        'error_severity': {
            'total_errors': hier_errors['total'],
            'same_role_errors': hier_errors['same_role'],
            'cross_role_errors': hier_errors['cross_role'],
            'same_role_pct': 100 * hier_errors['same_role'] / max(1, hier_errors['total']),
            'cross_role_pct': 100 * hier_errors['cross_role'] / max(1, hier_errors['total']),
        },
        'classification_report': hier_report,
    }

    # Summary
    print("\n" + "=" * 60)
    print("COMPARISON")
    print("=" * 60)
    print(f"\n{'Metric':<35} {'Flat':>12} {'Hierarchical':>12} {'Diff':>12}")
    print("-" * 75)
    print(f"{'Accuracy':<35} {flat_acc:>12.2f}% {hier_acc:>12.2f}% {hier_acc-flat_acc:>+12.2f}%")
    print(f"{'Role Accuracy':<35} {flat_role_acc:>12.2f}% {hier_role_acc:>12.2f}% {hier_role_acc-flat_role_acc:>+12.2f}%")
    print(f"{'Same-role errors':<35} {results['flat']['error_severity']['same_role_pct']:>12.1f}% {results['hierarchical']['error_severity']['same_role_pct']:>12.1f}% {results['hierarchical']['error_severity']['same_role_pct']-results['flat']['error_severity']['same_role_pct']:>+12.1f}%")
    print(f"{'Cross-role errors':<35} {results['flat']['error_severity']['cross_role_pct']:>12.1f}% {results['hierarchical']['error_severity']['cross_role_pct']:>12.1f}% {results['hierarchical']['error_severity']['cross_role_pct']-results['flat']['error_severity']['cross_role_pct']:>+12.1f}%")

    # Save results
    with open(output_dir / 'evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {output_dir}")


if __name__ == '__main__':
    main()
