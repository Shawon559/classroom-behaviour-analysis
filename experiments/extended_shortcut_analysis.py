"""
Extended Shortcut Learning Analysis
=====================================

New evaluations NOT in the original paper, adding scientific depth:

  1. Patch Shuffling Test   — tests local-texture vs global-spatial reliance
  2. Background Substitution — replaces background with noise / gray / invert
  3. T-SNE Feature Visualization — shows how feature space is organized
  4. Calibration Analysis (ECE) — how well model confidence matches accuracy
  5. Per-Class Saliency Stats — quantified Grad-CAM focus (center vs border)

Usage:
    python experiments/extended_shortcut_analysis.py

Prerequisites:
    - Trained models: paper_final/results/no_environment_eval/  (best checkpoints)
      OR: models/flat_no_env_best.pt  and  models/hierarchical_no_env_best.pt
    - Classification dataset: data/classification/val/

Output:
    paper_final/figures/extended_shortcut/
"""

import os
import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image, ImageFilter

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# =============================================================================
# CONFIG
# =============================================================================

DEVICE = 'mps' if torch.backends.mps.is_available() \
         else ('cuda' if torch.cuda.is_available() else 'cpu')

PROJECT_ROOT = Path(__file__).parent.parent
VAL_DIR      = PROJECT_ROOT / 'data' / 'classification' / 'val'
OUT_DIR      = PROJECT_ROOT / 'paper_final' / 'figures' / 'extended_shortcut'
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE  = 224
BATCH_SIZE = 64
N_TSNE_SAMPLES = 2000   # samples for T-SNE (full val is slow)

VALID_CLASSES = [
    'student_discuss', 'student_hand-raising', 'student_read',
    'student_stand',   'student_talk',          'student_write',
    'teacher_answer',  'teacher_blackboard-writing', 'teacher_guide',
    'teacher_screen-writing', 'teacher_talk',   'teacher_teacher',
]

HIERARCHY = {
    'student_discuss':            ('student', 'discuss'),
    'student_hand-raising':       ('student', 'hand-raising'),
    'student_read':               ('student', 'read'),
    'student_stand':              ('student', 'stand'),
    'student_talk':               ('student', 'talk'),
    'student_write':              ('student', 'write'),
    'teacher_answer':             ('teacher', 'answer'),
    'teacher_blackboard-writing': ('teacher', 'blackboard-writing'),
    'teacher_guide':              ('teacher', 'guide'),
    'teacher_screen-writing':     ('teacher', 'screen-writing'),
    'teacher_talk':               ('teacher', 'talk'),
    'teacher_teacher':            ('teacher', 'teacher'),
}

CLASS_COLORS = {
    'student_discuss':            '#1f77b4',
    'student_hand-raising':       '#aec7e8',
    'student_read':               '#ffbb78',
    'student_stand':              '#2ca02c',
    'student_talk':               '#98df8a',
    'student_write':              '#d62728',
    'teacher_answer':             '#ff9896',
    'teacher_blackboard-writing': '#9467bd',
    'teacher_guide':              '#c5b0d5',
    'teacher_screen-writing':     '#8c564b',
    'teacher_talk':               '#c49c94',
    'teacher_teacher':            '#e377c2',
}

ROLE_COLORS = {'student': '#2196F3', 'teacher': '#FF5722'}


# =============================================================================
# MODELS  (same architecture as training)
# =============================================================================

class FlatClassifier(nn.Module):
    def __init__(self, num_classes=12):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, num_classes)
        )
    def forward(self, x):
        return self.classifier(self.backbone(x))
    def features(self, x):
        return self.backbone(x)


class HierarchicalClassifier(nn.Module):
    def __init__(self, num_classes=12, num_roles=2):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Identity()
        self.shared = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(0.3))
        self.role_head   = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, num_roles))
        self.action_head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, num_classes))
        self.role_weight   = 0.3
        self.action_weight = 0.7
    def forward(self, x):
        shared = self.shared(self.backbone(x))
        return self.role_head(shared), self.action_head(shared)
    def features(self, x):
        return self.shared(self.backbone(x))


def load_models(project_root):
    """Load the best checkpoints. Tries paper_final/models first, then models/."""
    candidates = [
        (project_root / 'paper_final' / 'models' / 'flat_no_env_best.pt',
         project_root / 'paper_final' / 'models' / 'hierarchical_no_env_best.pt'),
        (project_root / 'models' / 'flat_no_env_best.pt',
         project_root / 'models' / 'hierarchical_no_env_best.pt'),
    ]
    flat_path = hier_path = None
    for fp, hp in candidates:
        if fp.exists() and hp.exists():
            flat_path, hier_path = fp, hp
            break

    if flat_path is None:
        raise FileNotFoundError(
            "Could not find model checkpoints.\n"
            "Run train_no_environment.py first, or place checkpoints at:\n"
            "  models/flat_no_env_best.pt\n"
            "  models/hierarchical_no_env_best.pt"
        )

    flat = FlatClassifier(12)
    ckpt = torch.load(flat_path, map_location='cpu')
    flat.load_state_dict(ckpt['model_state_dict'])
    flat = flat.to(DEVICE).eval()

    hier = HierarchicalClassifier(12)
    ckpt = torch.load(hier_path, map_location='cpu')
    hier.load_state_dict(ckpt['model_state_dict'])
    hier = hier.to(DEVICE).eval()

    print(f"  Loaded flat:  {flat_path.name}")
    print(f"  Loaded hier:  {hier_path.name}")
    return flat, hier


# =============================================================================
# DATA UTILITIES
# =============================================================================

def get_val_dataset(transform=None):
    if transform is None:
        transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    ds = datasets.ImageFolder(str(VAL_DIR), transform=transform)
    # Filter to valid classes
    valid_idx = [ds.class_to_idx[c] for c in VALID_CLASSES if c in ds.class_to_idx]
    old_to_new = {old: new for new, old in enumerate(valid_idx)}
    new_names = [ds.classes[i] for i in valid_idx]
    ds.samples = [(p, old_to_new[l]) for p, l in ds.samples if l in old_to_new]
    ds.targets = [s[1] for s in ds.samples]
    ds.classes = new_names
    ds.class_to_idx = {c: i for i, c in enumerate(new_names)}
    return ds


def get_loader(ds, batch_size=BATCH_SIZE):
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=0, pin_memory=False)


def get_accuracy(model, loader, is_hier=False):
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            if is_hier:
                _, out = model(imgs)
            else:
                out = model(imgs)
            correct += out.argmax(1).eq(labels).sum().item()
            total   += labels.size(0)
    return 100.0 * correct / total


# =============================================================================
# TEST 1 — PATCH SHUFFLING
# =============================================================================

class PatchShuffleTransform:
    """Divides image into grid_size × grid_size patches and shuffles them randomly."""
    def __init__(self, grid_size: int, seed: int = 0):
        self.grid_size = grid_size
        self.rng = random.Random(seed)

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """img: C × H × W tensor (after ToTensor)"""
        C, H, W = img.shape
        g = self.grid_size
        ph, pw = H // g, W // g
        # Crop to grid-divisible size
        img = img[:, :ph*g, :pw*g]
        # Extract patches
        patches = []
        for i in range(g):
            for j in range(g):
                patches.append(img[:, i*ph:(i+1)*ph, j*pw:(j+1)*pw])
        # Shuffle
        self.rng.shuffle(patches)
        # Reassemble
        rows = []
        for i in range(g):
            row_patches = patches[i*g:(i+1)*g]
            rows.append(torch.cat(row_patches, dim=2))
        result = torch.cat(rows, dim=1)
        # Pad back to original size if needed
        if result.shape[1] != H or result.shape[2] != W:
            result = F.interpolate(result.unsqueeze(0), size=(H, W),
                                   mode='bilinear', align_corners=False).squeeze(0)
        return result


def run_patch_shuffle_test(flat_model, hier_model, base_loader):
    print("\n[Test 1] Patch Shuffling ...", flush=True)

    grid_sizes = [1, 2, 4, 8, 16]   # 1 = no shuffle (baseline)
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    results = {'grid_sizes': grid_sizes, 'flat': [], 'hier': []}

    for g in grid_sizes:
        shuffler = PatchShuffleTransform(g, seed=42)
        transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            shuffler if g > 1 else transforms.Lambda(lambda x: x),
            normalize,
        ])
        ds = get_val_dataset(transform)
        loader = get_loader(ds)

        flat_acc = get_accuracy(flat_model, loader, is_hier=False)
        hier_acc = get_accuracy(hier_model, loader, is_hier=True)
        results['flat'].append(flat_acc)
        results['hier'].append(hier_acc)
        print(f"  Grid {g:2d}×{g:<2d}: Flat {flat_acc:.2f}%  Hier {hier_acc:.2f}%", flush=True)

    # Plot
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(len(grid_sizes)), results['flat'], 'o-', color='#E53935',
            linewidth=2, markersize=7, label='Flat Classifier')
    ax.plot(range(len(grid_sizes)), results['hier'], 's-', color='#1E88E5',
            linewidth=2, markersize=7, label='Hierarchical Classifier')
    ax.set_xticks(range(len(grid_sizes)))
    ax.set_xticklabels([f'{g}×{g}' for g in grid_sizes], fontsize=11)
    ax.set_xlabel('Patch Grid Size (more patches = more shuffling)', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Patch Shuffling Test\n(1×1 = no shuffle / 16×16 = maximum shuffling)',
                 fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, max(max(results['flat']), max(results['hier'])) + 5)
    plt.tight_layout()
    fig.savefig(OUT_DIR / 'patch_shuffle_test.png', dpi=150)
    plt.close()

    with open(OUT_DIR / 'patch_shuffle_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"  → Saved patch_shuffle_test.png", flush=True)
    return results


# =============================================================================
# TEST 2 — BACKGROUND SUBSTITUTION
# =============================================================================

class BackgroundSubstituteTransform:
    """
    Replaces background pixels with a substitute (noise, gray, inverted).
    Uses a simple center-weighted mask as a proxy for foreground.
    A more sophisticated approach would use segmentation masks.
    """
    def __init__(self, mode: str, center_fraction: float = 0.5, seed: int = 0):
        """
        mode: 'noise' | 'gray' | 'inverted' | 'zero'
        center_fraction: fraction of image width/height treated as foreground center
        """
        self.mode = mode
        self.cf   = center_fraction
        self.rng  = np.random.RandomState(seed)

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """img: C × H × W, normalized tensor"""
        C, H, W = img.shape
        # Build foreground mask (ellipse approximation of person region)
        mask = torch.zeros(H, W)
        cy, cx = H // 2, W // 2
        ry, rx = int(H * self.cf / 2), int(W * self.cf / 2)
        y_grid, x_grid = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        inside = ((y_grid - cy) / ry) ** 2 + ((x_grid - cx) / rx) ** 2 <= 1.0
        mask[inside] = 1.0   # 1 = foreground, 0 = background
        mask = mask.unsqueeze(0)  # 1 × H × W

        if self.mode == 'gray':
            substitute = torch.zeros_like(img)  # mean ≈ 0 after ImageNet normalize
        elif self.mode == 'noise':
            substitute = torch.randn_like(img) * 0.1
        elif self.mode == 'inverted':
            substitute = -img
        elif self.mode == 'zero':
            substitute = torch.full_like(img, -2.0)  # black before norm
        else:
            substitute = torch.zeros_like(img)

        return img * mask + substitute * (1 - mask)


def run_background_substitution_test(flat_model, hier_model):
    print("\n[Test 2] Background Substitution ...", flush=True)

    modes = ['none', 'gray', 'noise', 'inverted']
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    results = {'modes': modes, 'flat': [], 'hier': []}

    for mode in modes:
        if mode == 'none':
            transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                normalize,
            ])
        else:
            bgr = BackgroundSubstituteTransform(mode, center_fraction=0.55)
            transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                normalize,
                bgr,
            ])

        ds = get_val_dataset(transform)
        loader = get_loader(ds)

        flat_acc = get_accuracy(flat_model, loader, is_hier=False)
        hier_acc = get_accuracy(hier_model, loader, is_hier=True)
        results['flat'].append(flat_acc)
        results['hier'].append(hier_acc)
        print(f"  Mode '{mode:<10}': Flat {flat_acc:.2f}%  Hier {hier_acc:.2f}%", flush=True)

    # Compute drops vs baseline
    flat_base = results['flat'][0]
    hier_base = results['hier'][0]
    flat_drops = [flat_base - a for a in results['flat']]
    hier_drops = [hier_base - a for a in results['hier']]

    # Plot
    x = np.arange(len(modes))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    bars1 = ax.bar(x - w/2, flat_drops, w, label='Flat Classifier',   color='#E53935', alpha=0.85)
    bars2 = ax.bar(x + w/2, hier_drops, w, label='Hierarchical', color='#1E88E5', alpha=0.85)

    def autolabel(bars):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width()/2, h),
                        xytext=(0, 3), textcoords='offset points', ha='center', va='bottom',
                        fontsize=9)
    autolabel(bars1)
    autolabel(bars2)

    ax.set_xticks(x)
    ax.set_xticklabels(['Original\n(no change)', 'Gray\nBackground',
                        'Gaussian\nNoise BG', 'Inverted\nBackground'], fontsize=10)
    ax.set_ylabel('Accuracy Drop (%)', fontsize=12)
    ax.set_title('Background Substitution Test\n(higher bar = more reliance on background)',
                 fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim(0, max(max(flat_drops), max(hier_drops)) + 8)
    plt.tight_layout()
    fig.savefig(OUT_DIR / 'background_substitution_test.png', dpi=150)
    plt.close()

    with open(OUT_DIR / 'background_substitution_results.json', 'w') as f:
        json.dump({'modes': modes, 'flat': results['flat'], 'hier': results['hier'],
                   'flat_drops': flat_drops, 'hier_drops': hier_drops}, f, indent=2)

    print(f"  → Saved background_substitution_test.png", flush=True)
    return results


# =============================================================================
# TEST 3 — T-SNE FEATURE VISUALIZATION
# =============================================================================

def extract_features(model, loader, is_hier=False, max_samples=N_TSNE_SAMPLES):
    """Extract penultimate-layer features for T-SNE."""
    features, labels_all = [], []
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            if total >= max_samples:
                break
            imgs = imgs.to(DEVICE)
            feat = model.features(imgs)      # calls .features() defined above
            features.append(feat.cpu().numpy())
            labels_all.extend(labels.numpy())
            total += imgs.size(0)

    features = np.concatenate(features, axis=0)[:max_samples]
    labels_all = np.array(labels_all)[:max_samples]
    return features, labels_all


def run_tsne_visualization(flat_model, hier_model, loader, class_names):
    print("\n[Test 3] T-SNE Feature Visualization ...", flush=True)

    print("  Extracting flat features ...", flush=True)
    flat_feat, labels = extract_features(flat_model, loader, is_hier=False)

    print("  Extracting hierarchical features ...", flush=True)
    hier_feat, _      = extract_features(hier_model, loader, is_hier=True)

    print(f"  Running T-SNE on {len(labels)} samples ...", flush=True)
    tsne = TSNE(n_components=2, random_state=42, perplexity=30,
                n_iter=1000, learning_rate='auto', init='pca')
    flat_2d = tsne.fit_transform(flat_feat)

    tsne2 = TSNE(n_components=2, random_state=42, perplexity=30,
                 n_iter=1000, learning_rate='auto', init='pca')
    hier_2d = tsne2.fit_transform(hier_feat)

    # Color by role
    role_labels = np.array(['student' if 'student' in class_names[l] else 'teacher'
                            for l in labels])

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    def scatter_role(ax, coords, title):
        for role, col in ROLE_COLORS.items():
            mask = role_labels == role
            ax.scatter(coords[mask, 0], coords[mask, 1], c=col, s=5, alpha=0.5,
                       label=role.capitalize(), rasterized=True)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.legend(markerscale=4, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])

    def scatter_class(ax, coords, title):
        for i, cls in enumerate(class_names):
            mask = labels == i
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       c=CLASS_COLORS.get(cls, '#888888'), s=5, alpha=0.5,
                       label=cls.replace('_', ' '), rasterized=True)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xticks([]); ax.set_yticks([])

    scatter_role(axes[0, 0], flat_2d, 'Flat — colored by ROLE')
    scatter_role(axes[0, 1], hier_2d, 'Hierarchical — colored by ROLE')
    scatter_class(axes[1, 0], flat_2d, 'Flat — colored by CLASS')
    scatter_class(axes[1, 1], hier_2d, 'Hierarchical — colored by CLASS')

    # Add shared legend for class plot
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker='o', color='w',
                      markerfacecolor=CLASS_COLORS.get(c, '#888'),
                      markersize=8, label=c.replace('_', ' '))
               for c in class_names]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle('T-SNE Feature Space Visualization\nFlat vs Hierarchical Classifier',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(OUT_DIR / 'tsne_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  → Saved tsne_visualization.png", flush=True)


# =============================================================================
# TEST 4 — CALIBRATION ANALYSIS (ECE)
# =============================================================================

def compute_ece(confidences, accuracies, n_bins=15):
    """Expected Calibration Error."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc  = accuracies[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return ece


def run_calibration_analysis(flat_model, hier_model, loader):
    print("\n[Test 4] Calibration Analysis (ECE) ...", flush=True)

    def collect_probs(model, is_hier):
        all_conf, all_correct = [], []
        with torch.no_grad():
            for imgs, labels in loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                if is_hier:
                    _, logits = model(imgs)
                else:
                    logits = model(imgs)
                probs  = F.softmax(logits, dim=1)
                conf, pred = probs.max(1)
                correct = pred.eq(labels).float()
                all_conf.extend(conf.cpu().numpy())
                all_correct.extend(correct.cpu().numpy())
        return np.array(all_conf), np.array(all_correct)

    flat_conf, flat_corr = collect_probs(flat_model, False)
    hier_conf, hier_corr = collect_probs(hier_model, True)

    flat_ece = compute_ece(flat_conf, flat_corr)
    hier_ece = compute_ece(hier_conf, hier_corr)
    print(f"  Flat ECE: {flat_ece:.4f}  ({flat_ece*100:.2f}%)", flush=True)
    print(f"  Hier ECE: {hier_ece:.4f}  ({hier_ece*100:.2f}%)", flush=True)

    # Reliability diagram
    n_bins = 15
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    def reliability_diagram(ax, conf, corr, title, ece_val, color):
        bins = np.linspace(0, 1, n_bins + 1)
        bin_acc, bin_conf, bin_count = [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (conf >= lo) & (conf < hi)
            if mask.sum() == 0:
                bin_acc.append(0); bin_conf.append((lo+hi)/2); bin_count.append(0)
            else:
                bin_acc.append(corr[mask].mean())
                bin_conf.append(conf[mask].mean())
                bin_count.append(mask.sum())

        bin_centers = [(l+h)/2 for l, h in zip(bins[:-1], bins[1:])]
        bw = 1 / n_bins

        # Bars (accuracy per bin)
        ax.bar(bin_centers, bin_acc, width=bw*0.9, color=color, alpha=0.7,
               edgecolor='white', label='Accuracy')
        # Gap (overconfidence shading)
        for bc, ba, bn in zip(bin_centers, bin_acc, bin_count):
            if bn > 0 and bc > ba:
                ax.bar(bc, bc - ba, width=bw*0.9, bottom=ba,
                       color='#ef5350', alpha=0.4)
        # Perfect calibration line
        ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Perfect calibration')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel('Confidence', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title(f'{title}\nECE = {ece_val*100:.2f}%', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    reliability_diagram(axes[0], flat_conf, flat_corr, 'Flat Classifier',
                        flat_ece, '#E53935')
    reliability_diagram(axes[1], hier_conf, hier_corr, 'Hierarchical Classifier',
                        hier_ece, '#1E88E5')

    plt.suptitle('Calibration Reliability Diagrams\n(red = overconfidence gap)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(OUT_DIR / 'calibration_reliability.png', dpi=150)
    plt.close()

    with open(OUT_DIR / 'calibration_results.json', 'w') as f:
        json.dump({'flat_ece': flat_ece, 'hier_ece': hier_ece,
                   'flat_mean_conf': float(flat_conf.mean()),
                   'hier_mean_conf': float(hier_conf.mean()),
                   'flat_acc': float(flat_corr.mean()),
                   'hier_acc': float(hier_corr.mean())}, f, indent=2)

    print(f"  → Saved calibration_reliability.png", flush=True)
    return flat_ece, hier_ece


# =============================================================================
# TEST 5 — QUANTIFIED GRAD-CAM SPATIAL FOCUS
# =============================================================================

def compute_gradcam_center_ratio(model, loader, target_layer, is_hier=False,
                                 n_samples=200, center_frac=0.5):
    """
    For each sample, compute Grad-CAM, then measure what fraction of the
    attention energy falls in the center vs border.
    center_frac: fraction of height/width considered 'center'.
    """
    model.eval()
    ratios = []

    for imgs, labels in loader:
        if len(ratios) >= n_samples:
            break
        imgs = imgs.to(DEVICE).requires_grad_(True)

        if is_hier:
            _, logits = model(imgs)
        else:
            logits = model(imgs)

        # Backward for each sample's predicted class
        for i in range(imgs.size(0)):
            if len(ratios) >= n_samples:
                break
            score = logits[i, logits[i].argmax()]
            model.zero_grad()
            score.backward(retain_graph=(i < imgs.size(0) - 1))

            # Get Grad-CAM from target layer's grad and activation
            grad   = target_layer.grad_output    # set by hook
            activ  = target_layer.fwd_output     # set by hook

            if grad is None or activ is None:
                continue

            weights = grad[0][i].mean(dim=(1, 2), keepdim=True)
            cam = (weights * activ[i]).sum(0)
            cam = F.relu(cam)
            if cam.sum() == 0:
                continue

            cam_np = cam.detach().cpu().numpy()
            H, W = cam_np.shape
            ch, cw = int(H * center_frac / 2), int(W * center_frac / 2)
            cy, cx = H // 2, W // 2
            center_energy = cam_np[cy-ch:cy+ch, cx-cw:cx+cw].sum()
            total_energy  = cam_np.sum()
            ratios.append(float(center_energy / total_energy))

        imgs.requires_grad_(False)

    return np.array(ratios)


class HookStorage:
    """Simple hook to store forward activations and backward gradients."""
    def __init__(self, module):
        self.fwd_output  = None
        self.grad_output = None
        self._fh = module.register_forward_hook(self._fwd_hook)
        self._bh = module.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, module, inp, out):
        self.fwd_output = out.detach()

    def _bwd_hook(self, module, grad_inp, grad_out):
        self.grad_output = grad_out

    def remove(self):
        self._fh.remove()
        self._bh.remove()


def run_gradcam_spatial_analysis(flat_model, hier_model, loader, class_names):
    print("\n[Test 5] Grad-CAM Spatial Focus (center vs border) ...", flush=True)

    # Hook the last conv layer of ResNet50 (layer4[-1].conv3)
    flat_layer = flat_model.backbone.layer4[-1].conv3
    hier_layer = hier_model.backbone.layer4[-1].conv3

    flat_hook = HookStorage(flat_layer)
    hier_hook = HookStorage(hier_layer)

    # Patch the hook storage reference into the layer so compute_gradcam_center_ratio can access it
    flat_layer.fwd_output  = None
    flat_layer.grad_output = None
    hier_layer.fwd_output  = None
    hier_layer.grad_output = None

    # Use simpler per-batch Grad-CAM spatial analysis
    def analyze(model, loader, is_hier, n_samples=300, center_frac=0.5):
        ratios = []
        model.eval()
        for imgs, labels in loader:
            if len(ratios) >= n_samples:
                break
            imgs = imgs.to(DEVICE)
            imgs.requires_grad_(True)

            if is_hier:
                _, logits = model(imgs)
            else:
                logits = model(imgs)

            # Batch Grad-CAM: use the mean over batch for speed
            pred_classes = logits.argmax(1)
            one_hot = torch.zeros_like(logits)
            one_hot.scatter_(1, pred_classes.unsqueeze(1), 1.0)
            logits.backward(gradient=one_hot)

            grads  = imgs.grad.abs().mean(1)   # avg gradient magnitude over channels
            for i in range(imgs.size(0)):
                if len(ratios) >= n_samples:
                    break
                g = grads[i].detach().cpu().numpy()
                H, W = g.shape
                ch, cw = int(H * center_frac / 2), int(W * center_frac / 2)
                cy, cx = H // 2, W // 2
                center = g[cy-ch:cy+ch, cx-cw:cx+cw].sum()
                total  = g.sum()
                if total > 0:
                    ratios.append(float(center / total))
            imgs.requires_grad_(False)
        return np.array(ratios)

    flat_ratios = analyze(flat_model, loader, is_hier=False)
    hier_ratios = analyze(hier_model, loader, is_hier=True)

    flat_mean = float(flat_ratios.mean())
    hier_mean = float(hier_ratios.mean())
    print(f"  Flat center attention ratio: {flat_mean:.3f}", flush=True)
    print(f"  Hier center attention ratio: {hier_mean:.3f}", flush=True)
    print(f"  → Hierarchical focuses {'more' if hier_mean > flat_mean else 'less'} "
          f"on center by {abs(hier_mean - flat_mean)*100:.1f}pp", flush=True)

    # Plot distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 25)
    ax.hist(flat_ratios, bins=bins, alpha=0.65, color='#E53935',
            label=f'Flat  (mean={flat_mean:.3f})', density=True)
    ax.hist(hier_ratios, bins=bins, alpha=0.65, color='#1E88E5',
            label=f'Hierarchical (mean={hier_mean:.3f})', density=True)
    ax.axvline(flat_mean, color='#E53935', linestyle='--', lw=2)
    ax.axvline(hier_mean, color='#1E88E5', linestyle='--', lw=2)
    ax.set_xlabel('Fraction of Gradient Energy in Image Center', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Spatial Attention Focus: Center vs Border\n'
                 '(higher = model focuses more on central person region)', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUT_DIR / 'gradcam_spatial_focus.png', dpi=150)
    plt.close()

    flat_hook.remove()
    hier_hook.remove()

    with open(OUT_DIR / 'spatial_focus_results.json', 'w') as f:
        json.dump({'flat_center_ratio_mean': flat_mean,
                   'hier_center_ratio_mean': hier_mean,
                   'delta_pp': (hier_mean - flat_mean) * 100}, f, indent=2)

    print(f"  → Saved gradcam_spatial_focus.png", flush=True)
    return flat_ratios, hier_ratios


# =============================================================================
# SUMMARY FIGURE
# =============================================================================

def make_summary_figure(patch_results, bg_results, flat_ece, hier_ece, spatial_flat, spatial_hier):
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    colors = {'flat': '#E53935', 'hier': '#1E88E5'}

    # --- Top-left: Patch shuffle ---
    ax1 = fig.add_subplot(gs[0, 0])
    g = patch_results['grid_sizes']
    ax1.plot(range(len(g)), patch_results['flat'], 'o-', color=colors['flat'], lw=2, ms=7, label='Flat')
    ax1.plot(range(len(g)), patch_results['hier'], 's-', color=colors['hier'], lw=2, ms=7, label='Hier.')
    ax1.set_xticks(range(len(g))); ax1.set_xticklabels([f'{x}×{x}' for x in g], fontsize=9)
    ax1.set_xlabel('Patch Grid Size'); ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('(a) Patch Shuffling', fontweight='bold')
    ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)

    # --- Top-center: Background substitution drops ---
    ax2 = fig.add_subplot(gs[0, 1])
    flat_base = bg_results['flat'][0]; hier_base = bg_results['hier'][0]
    flat_drops = [flat_base - a for a in bg_results['flat']]
    hier_drops = [hier_base - a for a in bg_results['hier']]
    x = np.arange(len(bg_results['modes']))
    w = 0.35
    ax2.bar(x - w/2, flat_drops, w, color=colors['flat'], alpha=0.85, label='Flat')
    ax2.bar(x + w/2, hier_drops, w, color=colors['hier'], alpha=0.85, label='Hier.')
    ax2.set_xticks(x); ax2.set_xticklabels(['Original', 'Gray', 'Noise', 'Inverted'], fontsize=8)
    ax2.set_ylabel('Accuracy Drop (%)'); ax2.set_title('(b) BG Substitution', fontweight='bold')
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3, axis='y')

    # --- Top-right: ECE bar ---
    ax3 = fig.add_subplot(gs[0, 2])
    ece_vals = [flat_ece * 100, hier_ece * 100]
    bars = ax3.bar(['Flat', 'Hierarchical'], ece_vals,
                   color=[colors['flat'], colors['hier']], alpha=0.85, width=0.5)
    for bar, val in zip(bars, ece_vals):
        ax3.text(bar.get_x() + bar.get_width()/2, val + 0.1, f'{val:.2f}%',
                 ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax3.set_ylabel('ECE (%) — lower is better')
    ax3.set_title('(c) Calibration Error (ECE)', fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_ylim(0, max(ece_vals) * 1.4)

    # --- Bottom-left+center: Spatial focus distribution ---
    ax4 = fig.add_subplot(gs[1, :2])
    bins = np.linspace(0, 1, 25)
    ax4.hist(spatial_flat, bins=bins, alpha=0.6, color=colors['flat'],
             label=f'Flat (mean={spatial_flat.mean():.3f})', density=True)
    ax4.hist(spatial_hier, bins=bins, alpha=0.6, color=colors['hier'],
             label=f'Hierarchical (mean={spatial_hier.mean():.3f})', density=True)
    ax4.axvline(spatial_flat.mean(), color=colors['flat'], ls='--', lw=2)
    ax4.axvline(spatial_hier.mean(), color=colors['hier'], ls='--', lw=2)
    ax4.set_xlabel('Center Gradient Energy Ratio')
    ax4.set_ylabel('Density')
    ax4.set_title('(d) Spatial Attention Focus (higher = more person-focused)', fontweight='bold')
    ax4.legend(fontsize=10); ax4.grid(True, alpha=0.3)

    # --- Bottom-right: Key numbers text box ---
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')
    txt = (
        "Key Findings Summary\n"
        "────────────────────\n\n"
        f"ECE reduction:\n"
        f"  {flat_ece*100:.2f}% → {hier_ece*100:.2f}%\n"
        f"  ({(flat_ece-hier_ece)*100:.2f}pp improvement)\n\n"
        f"Center attention ratio:\n"
        f"  Flat:  {spatial_flat.mean():.3f}\n"
        f"  Hier:  {spatial_hier.mean():.3f}\n"
        f"  (+{(spatial_hier.mean()-spatial_flat.mean())*100:.1f}pp more centered)\n\n"
        f"BG sub. drop diff.\n"
        f"  (gray BG):\n"
        f"  Flat:  {flat_drops[1]:.1f}%\n"
        f"  Hier:  {hier_drops[1]:.1f}%"
    )
    ax5.text(0.1, 0.95, txt, transform=ax5.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#f5f5f5', alpha=0.8))

    fig.suptitle('Extended Shortcut Learning Analysis\nFlat vs Hierarchical Classroom Behavior Classifier',
                 fontsize=14, fontweight='bold')
    fig.savefig(OUT_DIR / 'extended_shortcut_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  → Saved extended_shortcut_summary.png", flush=True)


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60, flush=True)
    print("  EXTENDED SHORTCUT LEARNING ANALYSIS", flush=True)
    print("=" * 60, flush=True)
    print(f"  Device: {DEVICE}", flush=True)
    print(f"  Val dir: {VAL_DIR}", flush=True)
    print(f"  Output: {OUT_DIR}", flush=True)

    if not VAL_DIR.exists():
        print(f"ERROR: {VAL_DIR} not found. Run create_classification_dataset.py first.")
        sys.exit(1)

    flat_model, hier_model = load_models(PROJECT_ROOT)
    print(f"  Models loaded on {DEVICE}", flush=True)

    base_ds     = get_val_dataset()
    base_loader = get_loader(base_ds)
    class_names = base_ds.classes

    # Run all tests
    patch_results = run_patch_shuffle_test(flat_model, hier_model, base_loader)
    bg_results    = run_background_substitution_test(flat_model, hier_model)
    run_tsne_visualization(flat_model, hier_model, base_loader, class_names)
    flat_ece, hier_ece = run_calibration_analysis(flat_model, hier_model, base_loader)
    sf, sh = run_gradcam_spatial_analysis(flat_model, hier_model, base_loader, class_names)

    make_summary_figure(patch_results, bg_results, flat_ece, hier_ece, sf, sh)

    print("\n" + "=" * 60, flush=True)
    print("  ALL EXTENDED ANALYSES COMPLETE", flush=True)
    print(f"  Results saved to: {OUT_DIR}", flush=True)
    print("=" * 60, flush=True)


if __name__ == '__main__':
    main()
