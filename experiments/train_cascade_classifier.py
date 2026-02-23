"""
Cascade Hierarchical Classifier
================================

Different approach: Train separate models in cascade:
1. Role classifier: image -> student/teacher/environment
2. Per-role action classifiers:
   - Student classifier: 6 student actions
   - Teacher classifier: 6 teacher actions
   - Environment classifier: 2 environment types

This is a TRUE hierarchy where role is predicted first,
then the appropriate action classifier is used.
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

from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms, models

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    'epochs': 100,           # Reduced for faster training
    'batch_size': 32,
    'lr': 0.001,
    'weight_decay': 1e-4,
    'img_size': 224,
    'patience': 20,          # Reduced patience
    'num_workers': 0,        # Avoid Windows multiprocessing issues
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}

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
# MODEL
# =============================================================================

class SimpleClassifier(nn.Module):
    """Simple ResNet classifier."""

    def __init__(self, num_classes, backbone='resnet50'):
        super().__init__()

        if backbone == 'resnet50':
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()

        self.classifier = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)


# =============================================================================
# DATA PREPARATION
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


def create_role_dataset(base_dataset, class_names):
    """Create dataset where labels are roles instead of actions."""

    # Map class indices to role indices
    role_to_idx = {r: i for i, r in enumerate(ROLES)}
    class_to_role = {}

    for idx, name in enumerate(class_names):
        if name in HIERARCHY:
            class_to_role[idx] = role_to_idx[HIERARCHY[name][0]]
        else:
            class_to_role[idx] = 0

    # Create new samples list with role labels
    new_samples = [(path, class_to_role[label]) for path, label in base_dataset.samples]

    # Create a copy with modified samples
    new_dataset = datasets.ImageFolder(base_dataset.root, transform=base_dataset.transform)
    new_dataset.samples = new_samples
    new_dataset.targets = [s[1] for s in new_samples]
    new_dataset.classes = ROLES
    new_dataset.class_to_idx = role_to_idx

    return new_dataset


def create_role_subset(base_dataset, class_names, target_role):
    """Create dataset subset for a specific role with action labels."""

    role_classes = []
    action_names = []

    for idx, name in enumerate(class_names):
        if name in HIERARCHY and HIERARCHY[name][0] == target_role:
            role_classes.append(idx)
            action_names.append(HIERARCHY[name][1])

    # Find indices of samples belonging to this role
    indices = [i for i, (_, label) in enumerate(base_dataset.samples) if label in role_classes]

    # Create mapping from original class to new action class
    old_to_new = {old: new for new, old in enumerate(role_classes)}

    # Create subset with remapped labels
    subset_samples = [(base_dataset.samples[i][0], old_to_new[base_dataset.samples[i][1]])
                      for i in indices]

    # Create new dataset
    new_dataset = datasets.ImageFolder(base_dataset.root, transform=base_dataset.transform)
    new_dataset.samples = subset_samples
    new_dataset.targets = [s[1] for s in subset_samples]
    new_dataset.classes = action_names
    new_dataset.class_to_idx = {name: i for i, name in enumerate(action_names)}

    return new_dataset, action_names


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

def train_classifier(model, train_loader, val_loader, config, name, save_path):
    """Train a single classifier."""

    device = config['device']
    model = model.to(device)

    class_weights = get_class_weights(train_loader.dataset).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.AdamW(model.parameters(), lr=config['lr'],
                           weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
                                                      patience=10, factor=0.5)

    best_acc = 0.0
    patience_counter = 0
    history = []

    print(f"\nTraining {name}...")
    print(f"  Train samples: {len(train_loader.dataset)}")
    print(f"  Val samples: {len(val_loader.dataset)}")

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

        history.append({'epoch': epoch, 'train_acc': train_acc, 'val_acc': val_acc})

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}: Train {train_acc:.2f}%, Val {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
            }, save_path)
        else:
            patience_counter += 1

        if patience_counter >= config['patience']:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    print(f"  Best accuracy: {best_acc:.2f}%")
    return best_acc, history


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_cascade(role_model, action_models, val_loader, class_names, device):
    """Evaluate the cascade classifier."""

    role_to_idx = {r: i for i, r in enumerate(ROLES)}
    class_to_role = {}
    class_to_action = {}

    for idx, name in enumerate(class_names):
        if name in HIERARCHY:
            role, action = HIERARCHY[name]
            class_to_role[idx] = role_to_idx[role]
            class_to_action[idx] = (role, action)

    # Build reverse mapping: (role, action_idx) -> original_class_idx
    role_action_to_class = {}
    for role in ROLES:
        action_names = action_models[role]['action_names']
        for action_idx, action_name in enumerate(action_names):
            for cls_idx, name in enumerate(class_names):
                if name in HIERARCHY and HIERARCHY[name] == (role, action_name):
                    role_action_to_class[(role, action_idx)] = cls_idx

    role_model.eval()
    for role in ROLES:
        action_models[role]['model'].eval()

    all_preds = []
    all_labels = []
    role_correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)

            # Step 1: Predict role
            role_out = role_model(images)
            role_preds = role_out.argmax(dim=1)

            # Step 2: For each sample, use appropriate action classifier
            for i in range(images.size(0)):
                pred_role_idx = role_preds[i].item()
                pred_role = ROLES[pred_role_idx]
                true_label = labels[i].item()
                true_role_idx = class_to_role.get(true_label, 0)

                if pred_role_idx == true_role_idx:
                    role_correct += 1

                # Get action prediction
                action_model = action_models[pred_role]['model']
                action_out = action_model(images[i:i+1])
                action_pred = action_out.argmax(dim=1).item()

                # Map back to original class
                final_pred = role_action_to_class.get((pred_role, action_pred), 0)

                all_preds.append(final_pred)
                all_labels.append(true_label)
                total += 1

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = (all_preds == all_labels).mean() * 100
    role_accuracy = 100.0 * role_correct / total

    return accuracy, role_accuracy


# =============================================================================
# MAIN
# =============================================================================

def main():
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'data' / 'classification'
    save_dir = project_root / 'models' / 'cascade'
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CASCADE HIERARCHICAL CLASSIFIER")
    print("=" * 60)
    print(f"Device: {CONFIG['device']}")

    # Load base datasets
    train_transform = get_transforms(CONFIG['img_size'], is_train=True)
    val_transform = get_transforms(CONFIG['img_size'], is_train=False)

    train_base = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=train_transform)
    val_base = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=val_transform)

    class_names = train_base.classes
    print(f"Total classes: {len(class_names)}")

    results = {}
    start_time = time.time()

    # ===========================================
    # Step 1: Train Role Classifier
    # ===========================================
    print("\n" + "=" * 60)
    print("STEP 1: ROLE CLASSIFIER")
    print("=" * 60)

    train_role = create_role_dataset(train_base, class_names)
    val_role = create_role_dataset(val_base, class_names)

    sample_weights = get_sample_weights(train_role)
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_role_loader = DataLoader(train_role, batch_size=CONFIG['batch_size'],
                                   sampler=sampler, num_workers=0)
    val_role_loader = DataLoader(val_role, batch_size=CONFIG['batch_size'],
                                 shuffle=False, num_workers=0)

    role_model = SimpleClassifier(len(ROLES), backbone='resnet50')
    role_acc, role_history = train_classifier(
        role_model, train_role_loader, val_role_loader,
        CONFIG, "Role Classifier", save_dir / 'role_classifier.pt'
    )

    results['role_classifier'] = {'accuracy': role_acc}

    # Load best role model
    checkpoint = torch.load(save_dir / 'role_classifier.pt')
    role_model.load_state_dict(checkpoint['model_state_dict'])
    role_model = role_model.to(CONFIG['device'])

    # ===========================================
    # Step 2: Train Action Classifiers per Role
    # ===========================================
    action_models = {}

    for role in ROLES:
        print("\n" + "=" * 60)
        print(f"STEP 2: {role.upper()} ACTION CLASSIFIER")
        print("=" * 60)

        train_action, action_names = create_role_subset(train_base, class_names, role)
        val_action, _ = create_role_subset(val_base, class_names, role)

        print(f"  Actions: {action_names}")

        sample_weights = get_sample_weights(train_action)
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

        train_action_loader = DataLoader(train_action, batch_size=CONFIG['batch_size'],
                                         sampler=sampler, num_workers=0)
        val_action_loader = DataLoader(val_action, batch_size=CONFIG['batch_size'],
                                       shuffle=False, num_workers=0)

        action_model = SimpleClassifier(len(action_names), backbone='resnet50')
        action_acc, _ = train_classifier(
            action_model, train_action_loader, val_action_loader,
            CONFIG, f"{role} Action Classifier", save_dir / f'{role}_action_classifier.pt'
        )

        results[f'{role}_action'] = {'accuracy': action_acc, 'classes': action_names}

        # Load best model
        checkpoint = torch.load(save_dir / f'{role}_action_classifier.pt')
        action_model.load_state_dict(checkpoint['model_state_dict'])
        action_model = action_model.to(CONFIG['device'])

        action_models[role] = {
            'model': action_model,
            'action_names': action_names
        }

    # ===========================================
    # Step 3: Evaluate Full Cascade
    # ===========================================
    print("\n" + "=" * 60)
    print("STEP 3: CASCADE EVALUATION")
    print("=" * 60)

    val_loader = DataLoader(val_base, batch_size=CONFIG['batch_size'],
                            shuffle=False, num_workers=0)

    cascade_acc, cascade_role_acc = evaluate_cascade(
        role_model, action_models, val_loader, class_names, CONFIG['device']
    )

    total_time = time.time() - start_time

    print(f"\nCascade Results:")
    print(f"  Role Accuracy: {cascade_role_acc:.2f}%")
    print(f"  Overall Accuracy: {cascade_acc:.2f}%")
    print(f"  Total training time: {total_time/3600:.2f} hours")

    results['cascade'] = {
        'role_accuracy': cascade_role_acc,
        'overall_accuracy': cascade_acc,
        'total_time_hours': total_time / 3600,
    }

    # ===========================================
    # Compare with flat and multi-task
    # ===========================================
    print("\n" + "=" * 60)
    print("COMPARISON")
    print("=" * 60)

    # Load previous results if available
    prev_results_file = project_root / 'classification_results.json'
    if prev_results_file.exists():
        with open(prev_results_file) as f:
            prev_results = json.load(f)

        print(f"\n{'Model':<25} {'Accuracy':>12}")
        print("-" * 40)
        print(f"{'Flat':<25} {prev_results.get('flat', {}).get('accuracy', 0):>12.2f}%")
        print(f"{'Multi-task Hierarchical':<25} {prev_results.get('hierarchical', {}).get('accuracy', 0):>12.2f}%")
        print(f"{'Cascade Hierarchical':<25} {cascade_acc:>12.2f}%")

    # Save results
    results_file = project_root / 'cascade_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {results_file}")


if __name__ == '__main__':
    main()
