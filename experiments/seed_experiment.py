"""
5-Seed Reproducibility Experiment
==================================

Trains both Flat and Hierarchical classifiers across 5 random seeds
to verify that the main result (hierarchical > flat) is consistent
and not a lucky run.

Usage:
    python experiments/seed_experiment.py

Output:
    paper_final/results/seed_study/
        seed_{N}/  flat_result.json, hier_result.json
        summary.json           (mean ± std across seeds)
        seed_study_report.txt  (human-readable report)
"""

import os
import sys
import json
import time
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
from collections import defaultdict
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# =============================================================================
# CONFIGURATION  (identical to the paper run)
# =============================================================================

SEEDS = [42, 123, 456, 789, 2024]

CONFIG = {
    'epochs': 150,
    'batch_size': 32,
    'lr': 0.001,
    'weight_decay': 1e-4,
    'img_size': 224,
    'patience': 30,
    'num_workers': 4,   # increased from 0 for faster data loading
    'device': 'mps' if torch.backends.mps.is_available()
              else ('cuda' if torch.cuda.is_available() else 'cpu'),
}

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
    'student_discuss':          ('student', 'discuss'),
    'student_hand-raising':     ('student', 'hand-raising'),
    'student_read':             ('student', 'read'),
    'student_stand':            ('student', 'stand'),
    'student_talk':             ('student', 'talk'),
    'student_write':            ('student', 'write'),
    'teacher_answer':           ('teacher', 'answer'),
    'teacher_blackboard-writing': ('teacher', 'blackboard-writing'),
    'teacher_guide':            ('teacher', 'guide'),
    'teacher_screen-writing':   ('teacher', 'screen-writing'),
    'teacher_talk':             ('teacher', 'talk'),
    'teacher_teacher':          ('teacher', 'teacher'),
}

ROLES = ['student', 'teacher']


# =============================================================================
# SEED CONTROL
# =============================================================================

def set_seed(seed: int):
    """Set all random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For MPS
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    # Make cuDNN deterministic (slower but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
        return self.classifier(self.backbone(x))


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
        shared = self.shared(self.backbone(x))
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
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])


def filter_dataset(dataset, valid_classes):
    valid_idx = [dataset.class_to_idx[c] for c in valid_classes if c in dataset.class_to_idx]
    old_to_new = {old: new for new, old in enumerate(valid_idx)}
    new_class_names = [dataset.classes[i] for i in valid_idx]
    dataset.samples = [(p, old_to_new[l]) for p, l in dataset.samples if l in old_to_new]
    dataset.targets = [s[1] for s in dataset.samples]
    dataset.classes = new_class_names
    dataset.class_to_idx = {c: i for i, c in enumerate(new_class_names)}
    return dataset


def get_class_weights(dataset):
    counts = defaultdict(int)
    for _, l in dataset.samples:
        counts[l] += 1
    total = sum(counts.values())
    n = len(counts)
    return torch.FloatTensor([total / (n * counts.get(i, 1)) for i in range(n)])


def get_sample_weights(dataset):
    counts = defaultdict(int)
    for _, l in dataset.samples:
        counts[l] += 1
    total = sum(counts.values())
    w = {c: total / cnt for c, cnt in counts.items()}
    return [w[l] for _, l in dataset.samples]


def make_loaders(data_dir, seed):
    """Create train/val DataLoaders. Uses seed for WeightedRandomSampler."""
    g = torch.Generator()
    g.manual_seed(seed)

    img_size = CONFIG['img_size']
    train_ds = datasets.ImageFolder(str(data_dir / 'train'), transform=get_transforms(img_size, True))
    val_ds   = datasets.ImageFolder(str(data_dir / 'val'),   transform=get_transforms(img_size, False))

    train_ds = filter_dataset(train_ds, VALID_CLASSES)
    val_ds   = filter_dataset(val_ds,   VALID_CLASSES)

    sw = get_sample_weights(train_ds)
    sampler = WeightedRandomSampler(sw, len(sw), replacement=True, generator=g)

    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'],
                              sampler=sampler, num_workers=CONFIG['num_workers'],
                              persistent_workers=CONFIG['num_workers'] > 0)
    val_loader   = DataLoader(val_ds,   batch_size=CONFIG['batch_size'],
                              shuffle=False, num_workers=CONFIG['num_workers'],
                              persistent_workers=CONFIG['num_workers'] > 0)
    return train_loader, val_loader


# =============================================================================
# EVALUATION  (full metrics on val set)
# =============================================================================

def evaluate_flat(model, val_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            out = model(imgs)
            preds = out.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    acc = np.mean(np.array(all_preds) == np.array(all_labels)) * 100
    f1  = f1_score(all_labels, all_preds, average='weighted') * 100
    prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0) * 100
    rec  = recall_score(all_labels, all_preds, average='weighted', zero_division=0) * 100
    return {'accuracy': acc, 'f1': f1, 'precision': prec, 'recall': rec}


def evaluate_hierarchical(model, val_loader, class_names, device):
    model.eval()
    role_to_idx = {r: i for i, r in enumerate(ROLES)}
    class_to_role = {i: role_to_idx[HIERARCHY[n][0]] for i, n in enumerate(class_names) if n in HIERARCHY}

    all_preds, all_labels, all_role_preds, all_role_labels = [], [], [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            role_out, action_out = model(imgs)
            action_preds = action_out.argmax(1).cpu().numpy()
            role_preds   = role_out.argmax(1).cpu().numpy()
            role_labels  = np.array([class_to_role[l.item()] for l in labels])
            all_preds.extend(action_preds)
            all_labels.extend(labels.numpy())
            all_role_preds.extend(role_preds)
            all_role_labels.extend(role_labels)

    acc      = np.mean(np.array(all_preds) == np.array(all_labels)) * 100
    f1       = f1_score(all_labels, all_preds, average='weighted') * 100
    prec     = precision_score(all_labels, all_preds, average='weighted', zero_division=0) * 100
    rec      = recall_score(all_labels, all_preds, average='weighted', zero_division=0) * 100
    role_acc = np.mean(np.array(all_role_preds) == np.array(all_role_labels)) * 100
    return {'accuracy': acc, 'f1': f1, 'precision': prec, 'recall': rec, 'role_accuracy': role_acc}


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

    best_acc, patience_counter = 0.0, 0

    for epoch in range(config['epochs']):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            train_correct += out.argmax(1).eq(labels).sum().item()
            train_total += labels.size(0)

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                val_correct += model(imgs).argmax(1).eq(labels).sum().item()
                val_total += labels.size(0)

        val_acc = 100.0 * val_correct / val_total
        train_acc = 100.0 * train_correct / train_total
        avg_loss = train_loss / train_total
        lr_now = optimizer.param_groups[0]['lr']
        scheduler.step(val_acc)

        star = ' *' if val_acc > best_acc else ''
        print(f"    [Flat]  Ep {epoch+1:3d}/{config['epochs']} | "
              f"loss {avg_loss:.4f} | train {train_acc:.1f}% | val {val_acc:.2f}% | "
              f"lr {lr_now:.2e} | patience {patience_counter}/{config['patience']}{star}", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save({'model_state_dict': model.state_dict(), 'val_acc': val_acc}, save_path)
        else:
            patience_counter += 1
        if patience_counter >= config['patience']:
            print(f"    [Flat]  Early stop at epoch {epoch+1}. Best val: {best_acc:.2f}%", flush=True)
            break

    return best_acc


def train_hierarchical(model, train_loader, val_loader, class_names, config, save_path):
    device = config['device']
    model = model.to(device)
    role_to_idx = {r: i for i, r in enumerate(ROLES)}
    class_to_role = {i: role_to_idx[HIERARCHY[n][0]] for i, n in enumerate(class_names) if n in HIERARCHY}

    class_weights = get_class_weights(train_loader.dataset).to(device)
    action_crit = nn.CrossEntropyLoss(weight=class_weights)
    role_crit   = nn.CrossEntropyLoss()
    optimizer   = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler   = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=10, factor=0.5)

    best_acc, patience_counter = 0.0, 0

    for epoch in range(config['epochs']):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            role_labels = torch.tensor([class_to_role[l.item()] for l in labels], device=device)
            optimizer.zero_grad()
            role_out, action_out = model(imgs)
            loss = model.role_weight * role_crit(role_out, role_labels) + \
                   model.action_weight * action_crit(action_out, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            train_correct += action_out.argmax(1).eq(labels).sum().item()
            train_total += labels.size(0)

        # Validation
        model.eval()
        val_correct, val_role_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                role_labels = torch.tensor([class_to_role[l.item()] for l in labels], device=device)
                role_out, action_out = model(imgs)
                val_correct      += action_out.argmax(1).eq(labels).sum().item()
                val_role_correct += role_out.argmax(1).eq(role_labels).sum().item()
                val_total += labels.size(0)

        val_acc  = 100.0 * val_correct / val_total
        role_acc = 100.0 * val_role_correct / val_total
        train_acc = 100.0 * train_correct / train_total
        avg_loss = train_loss / train_total
        lr_now = optimizer.param_groups[0]['lr']
        scheduler.step(val_acc)

        star = ' *' if val_acc > best_acc else ''
        print(f"    [Hier] Ep {epoch+1:3d}/{config['epochs']} | "
              f"loss {avg_loss:.4f} | train {train_acc:.1f}% | val {val_acc:.2f}% | "
              f"role {role_acc:.1f}% | lr {lr_now:.2e} | patience {patience_counter}/{config['patience']}{star}", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save({'model_state_dict': model.state_dict(), 'val_acc': val_acc}, save_path)
        else:
            patience_counter += 1
        if patience_counter >= config['patience']:
            print(f"    [Hier] Early stop at epoch {epoch+1}. Best val: {best_acc:.2f}%", flush=True)
            break

    return best_acc


# =============================================================================
# MAIN
# =============================================================================

def run_seed(seed: int, data_dir: Path, out_dir: Path) -> dict:
    """Run one full flat+hierarchical training cycle for a given seed."""
    print(f"\n{'='*60}", flush=True)
    print(f"  SEED {seed}", flush=True)
    print(f"{'='*60}", flush=True)

    set_seed(seed)

    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = make_loaders(data_dir, seed)
    class_names = train_loader.dataset.classes
    num_classes = len(class_names)
    device = CONFIG['device']

    print(f"  Device: {device}  |  Classes: {num_classes}", flush=True)

    # ---- Flat ----
    t0 = time.time()
    print("\n  --- Flat Classifier ---", flush=True)
    set_seed(seed)   # reset so model init is also seeded
    flat_model = FlatClassifier(num_classes)
    flat_best  = train_flat(flat_model, train_loader, val_loader, CONFIG,
                            seed_dir / 'flat_best.pt')
    # Load best checkpoint for full evaluation
    ckpt = torch.load(seed_dir / 'flat_best.pt', map_location=device)
    flat_model.load_state_dict(ckpt['model_state_dict'])
    flat_model = flat_model.to(device)
    flat_metrics = evaluate_flat(flat_model, val_loader, device)
    flat_time = time.time() - t0

    flat_result = {'seed': seed, 'time_min': flat_time / 60, **flat_metrics}
    with open(seed_dir / 'flat_result.json', 'w') as f:
        json.dump(flat_result, f, indent=2)
    print(f"  Flat best: Acc={flat_metrics['accuracy']:.2f}%  F1={flat_metrics['f1']:.2f}%", flush=True)

    # ---- Hierarchical ----
    t0 = time.time()
    print("\n  --- Hierarchical Classifier ---", flush=True)
    set_seed(seed)
    hier_model = HierarchicalClassifier(num_classes, num_roles=2)
    hier_best  = train_hierarchical(hier_model, train_loader, val_loader, class_names,
                                    CONFIG, seed_dir / 'hier_best.pt')
    ckpt = torch.load(seed_dir / 'hier_best.pt', map_location=device)
    hier_model.load_state_dict(ckpt['model_state_dict'])
    hier_model = hier_model.to(device)
    hier_metrics = evaluate_hierarchical(hier_model, val_loader, class_names, device)
    hier_time = time.time() - t0

    hier_result = {'seed': seed, 'time_min': hier_time / 60, **hier_metrics}
    with open(seed_dir / 'hier_result.json', 'w') as f:
        json.dump(hier_result, f, indent=2)
    print(f"  Hier best: Acc={hier_metrics['accuracy']:.2f}%  F1={hier_metrics['f1']:.2f}%", flush=True)

    delta = hier_metrics['accuracy'] - flat_metrics['accuracy']
    print(f"  Delta: {delta:+.2f}%  ({'hier WINS' if delta > 0 else 'flat WINS'})", flush=True)

    return {
        'seed': seed,
        'flat':  flat_result,
        'hier':  hier_result,
        'delta_accuracy': delta,
    }


def summarize(all_results: list, out_dir: Path):
    """Compute mean ± std and write summary."""
    flat_accs  = [r['flat']['accuracy']  for r in all_results]
    hier_accs  = [r['hier']['accuracy']  for r in all_results]
    flat_f1s   = [r['flat']['f1']        for r in all_results]
    hier_f1s   = [r['hier']['f1']        for r in all_results]
    deltas     = [r['delta_accuracy']    for r in all_results]

    summary = {
        'seeds': SEEDS,
        'flat': {
            'accuracy_per_seed':  flat_accs,
            'accuracy_mean':  float(np.mean(flat_accs)),
            'accuracy_std':   float(np.std(flat_accs)),
            'f1_mean':        float(np.mean(flat_f1s)),
            'f1_std':         float(np.std(flat_f1s)),
        },
        'hierarchical': {
            'accuracy_per_seed':  hier_accs,
            'accuracy_mean':  float(np.mean(hier_accs)),
            'accuracy_std':   float(np.std(hier_accs)),
            'f1_mean':        float(np.mean(hier_f1s)),
            'f1_std':         float(np.std(hier_f1s)),
        },
        'delta': {
            'per_seed':  deltas,
            'mean':      float(np.mean(deltas)),
            'std':       float(np.std(deltas)),
            'all_positive': all(d > 0 for d in deltas),
            'hier_wins_count': sum(d > 0 for d in deltas),
        },
        'all_results': all_results,
    }

    with open(out_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # Human-readable report
    lines = [
        "=" * 65,
        "  5-SEED REPRODUCIBILITY STUDY",
        "  Hierarchical vs Flat Classification for Classroom Behavior",
        "=" * 65,
        "",
        f"{'Seed':<8} {'Flat Acc':>10} {'Hier Acc':>10} {'Delta':>10} {'Winner':>10}",
        "-" * 55,
    ]
    for r in all_results:
        winner = 'HIER' if r['delta_accuracy'] > 0 else 'FLAT'
        lines.append(
            f"{r['seed']:<8} {r['flat']['accuracy']:>9.2f}% "
            f"{r['hier']['accuracy']:>9.2f}% "
            f"{r['delta_accuracy']:>+9.2f}% {winner:>10}"
        )
    lines += [
        "-" * 55,
        f"{'Mean':<8} {np.mean(flat_accs):>9.2f}% {np.mean(hier_accs):>9.2f}% {np.mean(deltas):>+9.2f}%",
        f"{'Std':<8} {np.std(flat_accs):>9.2f}% {np.std(hier_accs):>9.2f}% {np.std(deltas):>9.2f}%",
        "",
        f"Hierarchical wins: {summary['delta']['hier_wins_count']}/5 seeds",
        "",
        "FLAT  accuracy: {:.2f}% ± {:.2f}%".format(
            summary['flat']['accuracy_mean'], summary['flat']['accuracy_std']),
        "FLAT  F1-score:  {:.2f}% ± {:.2f}%".format(
            summary['flat']['f1_mean'], summary['flat']['f1_std']),
        "",
        "HIER  accuracy: {:.2f}% ± {:.2f}%".format(
            summary['hierarchical']['accuracy_mean'], summary['hierarchical']['accuracy_std']),
        "HIER  F1-score:  {:.2f}% ± {:.2f}%".format(
            summary['hierarchical']['f1_mean'], summary['hierarchical']['f1_std']),
        "",
        "Mean delta (Hier - Flat): {:+.2f}% ± {:.2f}%".format(
            summary['delta']['mean'], summary['delta']['std']),
        "",
        "=" * 65,
    ]

    report = "\n".join(lines)
    print("\n" + report, flush=True)
    with open(out_dir / 'seed_study_report.txt', 'w') as f:
        f.write(report)

    return summary


def main():
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'data' / 'classification'
    out_dir  = project_root / 'paper_final' / 'results' / 'seed_study'
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        print(f"ERROR: Classification dataset not found at {data_dir}")
        print("Run: python experiments/create_classification_dataset.py")
        sys.exit(1)

    print(f"Device: {CONFIG['device']}", flush=True)
    print(f"Seeds:  {SEEDS}", flush=True)
    print(f"Output: {out_dir}", flush=True)

    total_start = time.time()
    all_results = []

    for seed in SEEDS:
        result = run_seed(seed, data_dir, out_dir)
        all_results.append(result)

        # Save intermediate checkpoint after each seed
        with open(out_dir / 'results_so_far.json', 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\n  [Checkpoint saved after seed {seed}]", flush=True)

    total_time = (time.time() - total_start) / 3600
    summary = summarize(all_results, out_dir)
    print(f"\nTotal runtime: {total_time:.2f} hours", flush=True)
    print(f"Results saved to: {out_dir}", flush=True)


def main_single(seed: int):
    """Run just ONE seed — for running seeds one at a time."""
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'data' / 'classification'
    out_dir  = project_root / 'paper_final' / 'results' / 'seed_study'
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        print(f"ERROR: Classification dataset not found at {data_dir}")
        print("Run: python experiments/create_classification_dataset.py")
        sys.exit(1)

    if seed not in SEEDS:
        print(f"ERROR: seed {seed} not in official seed list {SEEDS}")
        sys.exit(1)

    print(f"Device: {CONFIG['device']}", flush=True)
    print(f"Running seed: {seed}", flush=True)

    result = run_seed(seed, data_dir, out_dir)

    # Save/update the running results file
    results_file = out_dir / 'results_so_far.json'
    if results_file.exists():
        with open(results_file) as f:
            all_results = json.load(f)
        # Replace if this seed already exists (re-run), else append
        all_results = [r for r in all_results if r['seed'] != seed]
    else:
        all_results = []
    all_results.append(result)
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSeed {seed} done. Results saved to {results_file}", flush=True)
    print(f"Completed seeds so far: {[r['seed'] for r in all_results]}", flush=True)
    remaining = [s for s in SEEDS if s not in [r['seed'] for r in all_results]]
    if remaining:
        print(f"Remaining seeds: {remaining}", flush=True)
        print(f"Run next: python experiments/seed_experiment.py --seed {remaining[0]}", flush=True)
    else:
        print("\nAll 5 seeds complete! Generating final summary...", flush=True)
        summarize(all_results, out_dir)


def make_summary_from_saved():
    """Aggregate already-completed seeds and print summary."""
    project_root = Path(__file__).parent.parent
    out_dir = project_root / 'paper_final' / 'results' / 'seed_study'
    results_file = out_dir / 'results_so_far.json'
    if not results_file.exists():
        print("No results found. Run at least one seed first.")
        sys.exit(1)
    with open(results_file) as f:
        all_results = json.load(f)
    print(f"Found results for seeds: {[r['seed'] for r in all_results]}", flush=True)
    summarize(all_results, out_dir)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='5-Seed Reproducibility Experiment')
    parser.add_argument('--seed', type=int, default=None,
                        help=f'Run a single seed. One of {SEEDS}. '
                             f'If omitted, runs ALL 5 seeds sequentially.')
    parser.add_argument('--summary', action='store_true',
                        help='Print summary from already-completed seeds (no training).')
    args = parser.parse_args()

    if args.summary:
        make_summary_from_saved()
    elif args.seed is not None:
        main_single(args.seed)
    else:
        main()
