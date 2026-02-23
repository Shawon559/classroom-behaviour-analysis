"""
Evaluate Classifiers - Detailed Analysis
=========================================

Generates:
1. Confusion matrices
2. Per-class accuracy, precision, recall, F1
3. Error severity analysis (same role vs cross-role errors)
4. Role-level accuracy analysis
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
from sklearn.metrics import confusion_matrix, classification_report, f1_score

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# =============================================================================
# CONFIGURATION
# =============================================================================

HIERARCHY = {
    'environment_blackboard': ('environment', 'blackboard'),
    'environment_screen': ('environment', 'screen'),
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

ROLES = ['student', 'teacher', 'environment']


# =============================================================================
# MODELS (same as training)
# =============================================================================

class FlatClassifier(nn.Module):
    def __init__(self, num_classes, backbone='resnet50'):
        super().__init__()
        if backbone == 'resnet50':
            self.backbone = models.resnet50(weights=None)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            self.backbone = models.resnet18(weights=None)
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
    def __init__(self, num_classes, num_roles=3, backbone='resnet50'):
        super().__init__()
        if backbone == 'resnet50':
            self.backbone = models.resnet50(weights=None)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            self.backbone = models.resnet18(weights=None)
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
        role_out = self.role_head(shared)
        action_out = self.action_head(shared)
        return role_out, action_out


# =============================================================================
# EVALUATION FUNCTIONS
# =============================================================================

def get_predictions(model, loader, device, is_hierarchical=False):
    """Get all predictions and labels."""
    model.eval()
    all_preds = []
    all_labels = []
    all_role_preds = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            if is_hierarchical:
                role_out, action_out = model(images)
                preds = action_out.argmax(dim=1).cpu().numpy()
                role_preds = role_out.argmax(dim=1).cpu().numpy()
                all_role_preds.extend(role_preds)
            else:
                outputs = model(images)
                preds = outputs.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels), np.array(all_role_preds) if all_role_preds else None


def analyze_error_severity(preds, labels, class_names):
    """
    Analyze errors by severity:
    - Low: Same role, wrong action (e.g., student_read -> student_write)
    - High: Different role (e.g., student_read -> teacher_talk)
    """

    # Build class -> role mapping
    class_to_role = {}
    for i, name in enumerate(class_names):
        if name in HIERARCHY:
            class_to_role[i] = HIERARCHY[name][0]
        else:
            class_to_role[i] = 'unknown'

    errors = {
        'total': 0,
        'same_role': 0,      # Low severity
        'cross_role': 0,     # High severity
        'same_role_examples': [],
        'cross_role_examples': [],
    }

    for pred, label in zip(preds, labels):
        if pred != label:
            errors['total'] += 1
            pred_role = class_to_role.get(pred, 'unknown')
            label_role = class_to_role.get(label, 'unknown')

            if pred_role == label_role:
                errors['same_role'] += 1
                if len(errors['same_role_examples']) < 10:
                    errors['same_role_examples'].append({
                        'true': class_names[label],
                        'pred': class_names[pred],
                        'role': label_role
                    })
            else:
                errors['cross_role'] += 1
                if len(errors['cross_role_examples']) < 10:
                    errors['cross_role_examples'].append({
                        'true': class_names[label],
                        'pred': class_names[pred],
                        'true_role': label_role,
                        'pred_role': pred_role
                    })

    return errors


def analyze_role_accuracy(preds, labels, class_names):
    """Analyze accuracy at role level."""

    # Build class -> role mapping
    class_to_role = {}
    role_to_idx = {r: i for i, r in enumerate(ROLES)}

    for i, name in enumerate(class_names):
        if name in HIERARCHY:
            class_to_role[i] = role_to_idx[HIERARCHY[name][0]]
        else:
            class_to_role[i] = 0

    # Convert class predictions to role predictions
    pred_roles = np.array([class_to_role.get(p, 0) for p in preds])
    true_roles = np.array([class_to_role.get(l, 0) for l in labels])

    role_accuracy = (pred_roles == true_roles).mean() * 100

    # Per-role accuracy
    per_role = {}
    for role_name, role_idx in role_to_idx.items():
        mask = true_roles == role_idx
        if mask.sum() > 0:
            per_role[role_name] = (pred_roles[mask] == true_roles[mask]).mean() * 100
        else:
            per_role[role_name] = 0

    return role_accuracy, per_role


def plot_confusion_matrix(cm, class_names, title, save_path):
    """Plot and save confusion matrix."""
    plt.figure(figsize=(14, 12))

    # Normalize
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)

    plt.title(title, fontsize=14)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_role_confusion(preds, labels, class_names, title, save_path):
    """Plot confusion at role level."""

    # Build class -> role mapping
    class_to_role = {}
    role_to_idx = {r: i for i, r in enumerate(ROLES)}

    for i, name in enumerate(class_names):
        if name in HIERARCHY:
            class_to_role[i] = role_to_idx[HIERARCHY[name][0]]
        else:
            class_to_role[i] = 0

    pred_roles = np.array([class_to_role.get(p, 0) for p in preds])
    true_roles = np.array([class_to_role.get(l, 0) for l in labels])

    cm = confusion_matrix(true_roles, pred_roles, labels=range(len(ROLES)))

    plt.figure(figsize=(8, 6))
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=ROLES, yticklabels=ROLES)

    plt.title(title, fontsize=14)
    plt.xlabel('Predicted Role', fontsize=12)
    plt.ylabel('True Role', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


# =============================================================================
# MAIN EVALUATION
# =============================================================================

def evaluate_model(model_path, model_type, data_dir, output_dir, device):
    """Full evaluation of a model."""

    print(f"\n{'='*60}")
    print(f"EVALUATING {model_type.upper()} MODEL")
    print(f"{'='*60}")

    # Load data
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4)

    class_names = val_dataset.classes
    num_classes = len(class_names)

    print(f"Classes: {num_classes}")
    print(f"Validation samples: {len(val_dataset)}")

    # Load model
    checkpoint = torch.load(model_path, map_location=device)

    if model_type == 'flat':
        model = FlatClassifier(num_classes)
        is_hierarchical = False
    else:
        model = HierarchicalClassifier(num_classes, num_roles=len(ROLES))
        is_hierarchical = True

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    print(f"Checkpoint val_acc: {checkpoint.get('val_acc', 'unknown'):.2f}%")

    # Get predictions
    print("\nRunning inference...")
    preds, labels, role_preds = get_predictions(model, val_loader, device, is_hierarchical)

    # Overall accuracy
    accuracy = (preds == labels).mean() * 100
    print(f"\nOverall Accuracy: {accuracy:.2f}%")

    # Role-level accuracy
    role_acc, per_role_acc = analyze_role_accuracy(preds, labels, class_names)
    print(f"Role-level Accuracy: {role_acc:.2f}%")
    for role, acc in per_role_acc.items():
        print(f"  {role}: {acc:.2f}%")

    # Error severity analysis
    print("\nError Severity Analysis:")
    errors = analyze_error_severity(preds, labels, class_names)
    print(f"  Total errors: {errors['total']}")
    print(f"  Same-role errors (LOW severity): {errors['same_role']} ({100*errors['same_role']/max(1,errors['total']):.1f}%)")
    print(f"  Cross-role errors (HIGH severity): {errors['cross_role']} ({100*errors['cross_role']/max(1,errors['total']):.1f}%)")

    # Classification report
    print("\nPer-class metrics:")
    report = classification_report(labels, preds, target_names=class_names, output_dict=True)

    print(f"{'Class':<30} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("-" * 70)
    for cls in class_names:
        m = report[cls]
        print(f"{cls:<30} {m['precision']:>10.3f} {m['recall']:>10.3f} {m['f1-score']:>10.3f} {int(m['support']):>10}")

    # Macro and weighted averages
    print("-" * 70)
    print(f"{'Macro avg':<30} {report['macro avg']['precision']:>10.3f} {report['macro avg']['recall']:>10.3f} {report['macro avg']['f1-score']:>10.3f}")
    print(f"{'Weighted avg':<30} {report['weighted avg']['precision']:>10.3f} {report['weighted avg']['recall']:>10.3f} {report['weighted avg']['f1-score']:>10.3f}")

    # Confusion matrices
    print("\nGenerating confusion matrices...")
    cm = confusion_matrix(labels, preds)

    plot_confusion_matrix(
        cm, class_names,
        f'{model_type.capitalize()} Classifier - Confusion Matrix',
        os.path.join(output_dir, f'{model_type}_confusion_matrix.png')
    )

    plot_role_confusion(
        preds, labels, class_names,
        f'{model_type.capitalize()} Classifier - Role Confusion',
        os.path.join(output_dir, f'{model_type}_role_confusion.png')
    )

    # Save detailed results
    results = {
        'accuracy': accuracy,
        'role_accuracy': role_acc,
        'per_role_accuracy': per_role_acc,
        'error_severity': {
            'total_errors': errors['total'],
            'same_role_errors': errors['same_role'],
            'cross_role_errors': errors['cross_role'],
            'same_role_pct': 100 * errors['same_role'] / max(1, errors['total']),
            'cross_role_pct': 100 * errors['cross_role'] / max(1, errors['total']),
        },
        'classification_report': report,
        'same_role_examples': errors['same_role_examples'],
        'cross_role_examples': errors['cross_role_examples'],
    }

    return results


def main():
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'data' / 'classification'
    models_dir = project_root / 'models'
    output_dir = project_root / 'results' / 'evaluation'
    output_dir.mkdir(parents=True, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    all_results = {}

    # Evaluate Flat model
    flat_path = models_dir / 'flat_best.pt'
    if flat_path.exists():
        all_results['flat'] = evaluate_model(
            str(flat_path), 'flat', str(data_dir), str(output_dir), device
        )
    else:
        print(f"Flat model not found: {flat_path}")

    # Evaluate Hierarchical model
    hier_path = models_dir / 'hierarchical_best.pt'
    if hier_path.exists():
        all_results['hierarchical'] = evaluate_model(
            str(hier_path), 'hierarchical', str(data_dir), str(output_dir), device
        )
    else:
        print(f"Hierarchical model not found: {hier_path}")

    # Comparison
    if 'flat' in all_results and 'hierarchical' in all_results:
        print("\n" + "=" * 60)
        print("COMPARISON: FLAT vs HIERARCHICAL")
        print("=" * 60)

        flat = all_results['flat']
        hier = all_results['hierarchical']

        print(f"\n{'Metric':<35} {'Flat':>12} {'Hierarchical':>12} {'Diff':>12}")
        print("-" * 75)
        print(f"{'Overall Accuracy':<35} {flat['accuracy']:>12.2f}% {hier['accuracy']:>12.2f}% {hier['accuracy']-flat['accuracy']:>+12.2f}%")
        print(f"{'Role-level Accuracy':<35} {flat['role_accuracy']:>12.2f}% {hier['role_accuracy']:>12.2f}% {hier['role_accuracy']-flat['role_accuracy']:>+12.2f}%")
        print(f"{'Same-role errors (Low severity)':<35} {flat['error_severity']['same_role_pct']:>12.1f}% {hier['error_severity']['same_role_pct']:>12.1f}% {hier['error_severity']['same_role_pct']-flat['error_severity']['same_role_pct']:>+12.1f}%")
        print(f"{'Cross-role errors (High severity)':<35} {flat['error_severity']['cross_role_pct']:>12.1f}% {hier['error_severity']['cross_role_pct']:>12.1f}% {hier['error_severity']['cross_role_pct']-flat['error_severity']['cross_role_pct']:>+12.1f}%")

        print("\nPer-role accuracy:")
        for role in ROLES:
            f_acc = flat['per_role_accuracy'].get(role, 0)
            h_acc = hier['per_role_accuracy'].get(role, 0)
            print(f"  {role:<15} Flat: {f_acc:>6.2f}%  Hier: {h_acc:>6.2f}%  Diff: {h_acc-f_acc:>+6.2f}%")

    # Save all results
    results_file = output_dir / 'evaluation_results.json'

    # Convert numpy types for JSON
    def convert_numpy(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(i) for i in obj]
        return obj

    with open(results_file, 'w') as f:
        json.dump(convert_numpy(all_results), f, indent=2)

    print(f"\nResults saved to: {results_file}")
    print(f"Confusion matrices saved to: {output_dir}")


if __name__ == '__main__':
    main()
