"""
Shortcut Learning Analysis (RQ3)
=================================

Tests whether hierarchical supervision reduces reliance on
spurious visual cues compared to flat classification.

Three tests:
1. Background Sensitivity Test - Blur image, measure accuracy drop
2. Counterfactual Masking Test - Mask regions, measure robustness
3. Grad-CAM Visualization     - Compare what models focus on

Usage:
    python experiments/shortcut_learning_analysis.py
"""

import os
import sys
import json
import random
import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from collections import defaultdict

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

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

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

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

    def forward_action_only(self, x):
        """For GradCAM - only return action output"""
        features = self.backbone(x)
        shared = self.shared(features)
        return self.action_head(shared)


# Wrapper for hierarchical model so GradCAM works on action head
class HierarchicalActionWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.forward_action_only(x)


# =============================================================================
# DATA UTILS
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


def denormalize(img_tensor):
    """Convert normalized tensor back to [0,1] numpy image."""
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * std + mean
    return np.clip(img, 0, 1)


def renormalize(img_np):
    """Convert [0,1] numpy image back to normalized tensor."""
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img = (img_np - mean) / std
    return torch.from_numpy(img.transpose(2, 0, 1)).float()


# =============================================================================
# TEST 1: BACKGROUND SENSITIVITY
# =============================================================================

def apply_blur(images, blur_strength):
    """Blur entire image to simulate losing fine-grained cues."""
    blurred = []
    for img in images:
        img_np = denormalize(img)
        k = blur_strength if blur_strength % 2 == 1 else blur_strength + 1
        img_blurred = cv2.GaussianBlur(img_np, (k, k), 0)
        blurred.append(renormalize(img_blurred))
    return torch.stack(blurred).to(images.device)


def background_sensitivity_test(flat_model, hier_model, loader, blur_levels=[11, 21, 51]):
    """
    Blur images at different strengths, measure accuracy drop.
    Lower drop = model relies less on fine texture/background shortcuts.
    """
    print("\n" + "=" * 60)
    print("TEST 1: BACKGROUND SENSITIVITY")
    print("=" * 60)
    print("Blurring images, measuring accuracy drop...")
    print("Lower drop = more robust model (less shortcut learning)")

    results = {'flat': {}, 'hierarchical': {}}

    flat_model.eval()
    hier_model.eval()

    # Baseline accuracy
    flat_correct = hier_correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            flat_pred = flat_model(images).argmax(1)
            _, hier_action = hier_model(images)
            hier_pred = hier_action.argmax(1)

            flat_correct += flat_pred.eq(labels).sum().item()
            hier_correct += hier_pred.eq(labels).sum().item()
            total += labels.size(0)

    flat_baseline = 100.0 * flat_correct / total
    hier_baseline = 100.0 * hier_correct / total

    results['flat']['original'] = flat_baseline
    results['hierarchical']['original'] = hier_baseline

    print(f"\nBaseline - Flat: {flat_baseline:.2f}%, Hierarchical: {hier_baseline:.2f}%")

    # Blurred accuracy at each level
    for blur in blur_levels:
        flat_correct = hier_correct = total = 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                blurred = apply_blur(images, blur)

                flat_pred = flat_model(blurred).argmax(1)
                _, hier_action = hier_model(blurred)
                hier_pred = hier_action.argmax(1)

                flat_correct += flat_pred.eq(labels).sum().item()
                hier_correct += hier_pred.eq(labels).sum().item()
                total += labels.size(0)

        flat_acc = 100.0 * flat_correct / total
        hier_acc = 100.0 * hier_correct / total

        results['flat'][f'blur_{blur}'] = flat_acc
        results['hierarchical'][f'blur_{blur}'] = hier_acc

        print(f"Blur={blur:2d}  Flat: {flat_acc:.2f}% (drop: {flat_baseline-flat_acc:+.2f}%)  "
              f"Hierarchical: {hier_acc:.2f}% (drop: {hier_baseline-hier_acc:+.2f}%)")

    return results, blur_levels


def plot_blur_results(results, blur_levels, save_path):
    """Plot accuracy vs blur level for both models."""
    fig, ax = plt.subplots(figsize=(9, 5))

    levels = [0] + blur_levels
    flat_accs = [results['flat']['original']] + [results['flat'][f'blur_{b}'] for b in blur_levels]
    hier_accs = [results['hierarchical']['original']] + [results['hierarchical'][f'blur_{b}'] for b in blur_levels]

    ax.plot(levels, flat_accs, 'o-', color='steelblue', linewidth=2, markersize=8, label='Flat Classifier')
    ax.plot(levels, hier_accs, 's-', color='tomato', linewidth=2, markersize=8, label='Hierarchical Classifier')

    ax.set_xlabel('Blur Kernel Size (0 = Original)', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Background Sensitivity Test\n(Lower drop = less shortcut learning)', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(levels)
    ax.set_xticklabels(['Original'] + [str(b) for b in blur_levels])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# =============================================================================
# TEST 2: COUNTERFACTUAL MASKING
# =============================================================================

def apply_mask(images, region):
    """Mask a region of each image with zeros (black)."""
    masked = images.clone()
    B, C, H, W = masked.shape

    if region == 'top_half':
        masked[:, :, :H//2, :] = 0
    elif region == 'bottom_half':
        masked[:, :, H//2:, :] = 0
    elif region == 'center_person':
        # Mask center 50% - where the person's body typically is
        h1, h2 = H//4, 3*H//4
        w1, w2 = W//4, 3*W//4
        masked[:, :, h1:h2, w1:w2] = 0
    elif region == 'border':
        # Mask outer 15% - background/context
        pad = int(H * 0.15)
        masked[:, :, :pad, :] = 0
        masked[:, :, -pad:, :] = 0
        masked[:, :, :, :pad] = 0
        masked[:, :, :, -pad:] = 0

    return masked


def counterfactual_masking_test(flat_model, hier_model, loader):
    """
    Mask different regions and measure accuracy.
    If masking center (person) hurts less than masking border:
    → model relies on background/context shortcuts.
    """
    print("\n" + "=" * 60)
    print("TEST 2: COUNTERFACTUAL MASKING")
    print("=" * 60)
    print("Masking image regions, measuring accuracy drop...")

    regions = ['top_half', 'bottom_half', 'center_person', 'border']
    results = {'flat': {}, 'hierarchical': {}}

    flat_model.eval()
    hier_model.eval()

    # Baseline
    flat_correct = hier_correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            flat_pred = flat_model(images).argmax(1)
            _, hier_action = hier_model(images)
            hier_pred = hier_action.argmax(1)
            flat_correct += flat_pred.eq(labels).sum().item()
            hier_correct += hier_pred.eq(labels).sum().item()
            total += labels.size(0)

    results['flat']['original'] = 100.0 * flat_correct / total
    results['hierarchical']['original'] = 100.0 * hier_correct / total

    print(f"\nBaseline - Flat: {results['flat']['original']:.2f}%, Hierarchical: {results['hierarchical']['original']:.2f}%")

    for region in regions:
        flat_correct = hier_correct = total = 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                masked = apply_mask(images, region)

                flat_pred = flat_model(masked).argmax(1)
                _, hier_action = hier_model(masked)
                hier_pred = hier_action.argmax(1)

                flat_correct += flat_pred.eq(labels).sum().item()
                hier_correct += hier_pred.eq(labels).sum().item()
                total += labels.size(0)

        flat_acc = 100.0 * flat_correct / total
        hier_acc = 100.0 * hier_correct / total

        results['flat'][region] = flat_acc
        results['hierarchical'][region] = hier_acc

        flat_drop = results['flat']['original'] - flat_acc
        hier_drop = results['hierarchical']['original'] - hier_acc

        print(f"{region:<20} Flat: {flat_acc:.2f}% (drop: {flat_drop:+.2f}%)  "
              f"Hierarchical: {hier_acc:.2f}% (drop: {hier_drop:+.2f}%)")

    return results, regions


def plot_masking_results(results, regions, save_path):
    """Bar chart comparing accuracy drops per masked region."""
    flat_drops = [results['flat']['original'] - results['flat'][r] for r in regions]
    hier_drops = [results['hierarchical']['original'] - results['hierarchical'][r] for r in regions]

    x = np.arange(len(regions))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width/2, flat_drops, width, label='Flat Classifier',
                   color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, hier_drops, width, label='Hierarchical Classifier',
                   color='tomato', alpha=0.8)

    ax.set_xlabel('Masked Region', fontsize=12)
    ax.set_ylabel('Accuracy Drop (%)', fontsize=12)
    ax.set_title('Counterfactual Masking Test\n(Higher drop = model relies more on that region)', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(['Top Half', 'Bottom Half', 'Center\n(Person)', 'Border\n(Background)'], fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# =============================================================================
# TEST 3: GRAD-CAM VISUALIZATION
# =============================================================================

def generate_gradcam_comparison(flat_model, hier_model, val_dataset, class_names,
                                 save_dir, num_per_class=2):
    """
    Generate Grad-CAM visualizations comparing flat vs hierarchical.
    Shows what each model focuses on for same input.
    """
    print("\n" + "=" * 60)
    print("TEST 3: GRAD-CAM VISUALIZATION")
    print("=" * 60)
    print("Generating attention maps for both models...")

    flat_model.eval()
    hier_model.eval()

    # GradCAM targets - last conv layer of ResNet50
    flat_target_layer = flat_model.backbone.layer4[-1]

    # For hierarchical, wrap to return action output only
    hier_wrapper = HierarchicalActionWrapper(hier_model)
    hier_wrapper.eval()
    hier_target_layer = hier_wrapper.model.backbone.layer4[-1]

    flat_cam = GradCAM(model=flat_model, target_layers=[flat_target_layer])
    hier_cam = GradCAM(model=hier_wrapper, target_layers=[hier_target_layer])

    # Get samples - pick a few from selected classes
    selected_classes = [
        'student_hand-raising', 'student_read', 'student_write',
        'teacher_answer', 'teacher_blackboard-writing', 'teacher_guide',
    ]

    # Group validation samples by class
    class_samples = defaultdict(list)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    for path, label in val_dataset.samples:
        class_name = class_names[label]
        if class_name in selected_classes and len(class_samples[class_name]) < num_per_class:
            class_samples[class_name].append((path, label))

    # Generate visualization for each class
    for class_name in selected_classes:
        samples = class_samples.get(class_name, [])
        if not samples:
            continue

        n = len(samples)
        fig, axes = plt.subplots(n, 4, figsize=(16, 4.5 * n))
        if n == 1:
            axes = axes.reshape(1, -1)

        fig.suptitle(f'Grad-CAM: {class_name}', fontsize=14, fontweight='bold')

        for row, (img_path, label) in enumerate(samples):
            # Load image
            from PIL import Image
            pil_img = Image.open(img_path).convert('RGB')
            img_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)
            img_np = denormalize(img_tensor.squeeze(0))

            # Flat prediction + GradCAM
            flat_out = flat_model(img_tensor)
            flat_pred = flat_out.argmax(1).item()
            flat_targets = [ClassifierOutputTarget(flat_pred)]
            flat_attention = flat_cam(input_tensor=img_tensor, targets=flat_targets)[0]
            flat_overlay = show_cam_on_image(img_np, flat_attention, use_rgb=True)

            # Hierarchical prediction + GradCAM
            _, hier_action = hier_model(img_tensor)
            hier_pred = hier_action.argmax(1).item()
            hier_targets = [ClassifierOutputTarget(hier_pred)]
            hier_attention = hier_cam(input_tensor=img_tensor, targets=hier_targets)[0]
            hier_overlay = show_cam_on_image(img_np, hier_attention, use_rgb=True)

            # Flat correct?
            flat_correct = class_names[flat_pred] == class_name
            hier_correct = class_names[hier_pred] == class_name

            # Plot row
            axes[row, 0].imshow(img_np)
            axes[row, 0].set_title(f'Original\nTrue: {class_name}', fontsize=9)
            axes[row, 0].axis('off')

            axes[row, 1].imshow(flat_overlay)
            flat_status = '✓' if flat_correct else '✗'
            axes[row, 1].set_title(f'Flat Model {flat_status}\nPred: {class_names[flat_pred]}', fontsize=9,
                                   color='green' if flat_correct else 'red')
            axes[row, 1].axis('off')

            axes[row, 2].imshow(hier_overlay)
            hier_status = '✓' if hier_correct else '✗'
            axes[row, 2].set_title(f'Hierarchical {hier_status}\nPred: {class_names[hier_pred]}', fontsize=9,
                                   color='green' if hier_correct else 'red')
            axes[row, 2].axis('off')

            # Attention difference heatmap
            diff = hier_attention - flat_attention
            im = axes[row, 3].imshow(diff, cmap='RdBu_r', vmin=-0.5, vmax=0.5)
            axes[row, 3].set_title('Attention Difference\n(Red=Hier more, Blue=Flat more)', fontsize=9)
            axes[row, 3].axis('off')
            plt.colorbar(im, ax=axes[row, 3], fraction=0.046, pad=0.04)

        plt.tight_layout()
        safe_name = class_name.replace('-', '_').replace('/', '_')
        save_path = save_dir / f'gradcam_{safe_name}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {save_path}")


# =============================================================================
# SUMMARY PLOT
# =============================================================================

def plot_shortcut_summary(blur_results, mask_results, blur_levels, regions, save_path):
    """Overall summary figure for the paper."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Blur plot ---
    ax = axes[0]
    levels = [0] + blur_levels
    flat_accs = [blur_results['flat']['original']] + [blur_results['flat'][f'blur_{b}'] for b in blur_levels]
    hier_accs = [blur_results['hierarchical']['original']] + [blur_results['hierarchical'][f'blur_{b}'] for b in blur_levels]

    ax.plot(levels, flat_accs, 'o-', color='steelblue', linewidth=2, markersize=8, label='Flat')
    ax.plot(levels, hier_accs, 's-', color='tomato', linewidth=2, markersize=8, label='Hierarchical')
    ax.set_xlabel('Blur Strength', fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title('(a) Background Sensitivity Test', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(levels)
    ax.set_xticklabels(['Original'] + [str(b) for b in blur_levels])

    # --- Masking plot ---
    ax = axes[1]
    flat_drops = [blur_results['flat']['original'] - mask_results['flat'][r] for r in regions]
    hier_drops = [blur_results['hierarchical']['original'] - mask_results['hierarchical'][r] for r in regions]

    x = np.arange(len(regions))
    width = 0.35
    ax.bar(x - width/2, flat_drops, width, label='Flat', color='steelblue', alpha=0.8)
    ax.bar(x + width/2, hier_drops, width, label='Hierarchical', color='tomato', alpha=0.8)
    ax.set_xlabel('Masked Region', fontsize=11)
    ax.set_ylabel('Accuracy Drop (%)', fontsize=11)
    ax.set_title('(b) Counterfactual Masking Test', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Top Half', 'Bottom Half', 'Center\n(Person)', 'Border\n(BG)'], fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Shortcut Learning Analysis: Flat vs Hierarchical', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved summary: {save_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'data' / 'classification'
    models_dir = project_root / 'models'
    output_dir = project_root / 'paper_final' / 'figures' / 'shortcut_learning'
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SHORTCUT LEARNING ANALYSIS (RQ3)")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Output: {output_dir}")

    # Load validation data
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=transform)
    val_dataset = filter_dataset(val_dataset, VALID_CLASSES)
    class_names = val_dataset.classes
    num_classes = len(class_names)

    # Use subset for speed (2000 samples is enough for robustness tests)
    indices = random.sample(range(len(val_dataset)), min(2000, len(val_dataset)))
    from torch.utils.data import Subset
    val_subset = Subset(val_dataset, indices)

    loader = DataLoader(val_subset, batch_size=64, shuffle=False, num_workers=0)

    print(f"Validation subset: {len(val_subset)} samples")

    # Load models
    print("\nLoading models...")

    flat_model = FlatClassifier(num_classes)
    checkpoint = torch.load(models_dir / 'flat_no_env_best.pt', map_location=DEVICE)
    flat_model.load_state_dict(checkpoint['model_state_dict'])
    flat_model = flat_model.to(DEVICE)
    flat_model.eval()

    hier_model = HierarchicalClassifier(num_classes, num_roles=2)
    checkpoint = torch.load(models_dir / 'hierarchical_no_env_best.pt', map_location=DEVICE)
    hier_model.load_state_dict(checkpoint['model_state_dict'])
    hier_model = hier_model.to(DEVICE)
    hier_model.eval()

    print("Models loaded successfully!")

    # =============================================================================
    # RUN TESTS
    # =============================================================================

    all_results = {}

    # Test 1: Background Sensitivity
    blur_levels = [11, 21, 51]
    blur_results, _ = background_sensitivity_test(flat_model, hier_model, loader, blur_levels)
    all_results['background_sensitivity'] = blur_results
    plot_blur_results(blur_results, blur_levels, output_dir / 'blur_sensitivity.png')

    # Test 2: Counterfactual Masking
    mask_results, regions = counterfactual_masking_test(flat_model, hier_model, loader)
    all_results['counterfactual_masking'] = mask_results
    plot_masking_results(mask_results, regions, output_dir / 'masking_test.png')

    # Test 3: Grad-CAM
    generate_gradcam_comparison(flat_model, hier_model, val_dataset, class_names,
                                 output_dir, num_per_class=2)

    # Summary plot
    plot_shortcut_summary(blur_results, mask_results, blur_levels, regions,
                         output_dir / 'shortcut_summary.png')

    # =============================================================================
    # PRINT FINAL SUMMARY
    # =============================================================================

    print("\n" + "=" * 60)
    print("SHORTCUT LEARNING SUMMARY")
    print("=" * 60)

    flat_orig = blur_results['flat']['original']
    hier_orig = blur_results['hierarchical']['original']

    print(f"\nBackground Sensitivity (Blur=51):")
    flat_blur_drop = flat_orig - blur_results['flat']['blur_51']
    hier_blur_drop = hier_orig - blur_results['hierarchical']['blur_51']
    print(f"  Flat drop:         {flat_blur_drop:.2f}%")
    print(f"  Hierarchical drop: {hier_blur_drop:.2f}%")
    if hier_blur_drop < flat_blur_drop:
        print(f"  → Hierarchical is MORE ROBUST to blur ({flat_blur_drop-hier_blur_drop:.2f}% less drop)")
    else:
        print(f"  → Flat is more robust to blur ({hier_blur_drop-flat_blur_drop:.2f}% more drop)")

    print(f"\nCenter Masking (Person masked):")
    flat_center_drop = flat_orig - mask_results['flat']['center_person']
    hier_center_drop = hier_orig - mask_results['hierarchical']['center_person']
    print(f"  Flat drop:         {flat_center_drop:.2f}%")
    print(f"  Hierarchical drop: {hier_center_drop:.2f}%")
    if hier_center_drop > flat_center_drop:
        print(f"  → Hierarchical focuses MORE on the person body (less shortcut)")
    else:
        print(f"  → Flat focuses more on the person body")

    print(f"\nBorder Masking (Background masked):")
    flat_border_drop = flat_orig - mask_results['flat']['border']
    hier_border_drop = hier_orig - mask_results['hierarchical']['border']
    print(f"  Flat drop:         {flat_border_drop:.2f}%")
    print(f"  Hierarchical drop: {hier_border_drop:.2f}%")
    if hier_border_drop < flat_border_drop:
        print(f"  → Hierarchical relies LESS on background ({flat_border_drop-hier_border_drop:.2f}% less drop)")
    else:
        print(f"  → Flat relies less on background")

    print(f"\nGrad-CAM visualizations saved to: {output_dir}")
    print(f"Summary figure saved to: {output_dir / 'shortcut_summary.png'}")

    # Save JSON results
    with open(output_dir / 'shortcut_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    # Also save to paper_final/results
    results_dir = project_root / 'paper_final' / 'results'
    with open(results_dir / 'shortcut_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved!")
    print("=" * 60)


if __name__ == '__main__':
    main()
