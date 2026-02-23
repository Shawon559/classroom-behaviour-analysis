# Model Checkpoints Documentation

> **Note:** Checkpoint files (.pt / .pth) are NOT included in this repository due to file size (95MB–285MB each).
> This file documents every trained model so the experiments can be reproduced.

---

## FINAL MODELS (Used in Paper)

### 1. `flat_no_env_best.pt` ⭐ MAIN RESULT
**File size:** 95 MB
**Trained:** Feb 11 2026

| Property | Value |
|----------|-------|
| Architecture | FlatClassifier (ResNet50) |
| Classes | 12 (6 student + 6 teacher, NO environment) |
| Val Accuracy | **52.56%** |
| Backbone | ResNet50 pretrained ImageNet |
| Head | FC(512) → ReLU → Dropout(0.3) → FC(12) |
| Epochs trained | 150 max, early stopping patience=30 |
| Optimizer | AdamW (lr=0.001, weight_decay=1e-4) |
| Loss | CrossEntropyLoss with class weights |
| Augmentation | Random crop, flip, rotation, color jitter |
| Script | `experiments/continue_no_environment.py` |

**Checkpoint keys:** `model_state_dict`, `val_acc`

---

### 2. `hierarchical_no_env_best.pt` ⭐ MAIN RESULT
**File size:** 95 MB
**Trained:** Feb 13 2026

| Property | Value |
|----------|-------|
| Architecture | HierarchicalClassifier (ResNet50, 2-head) |
| Classes | 12 actions + 2 roles (student/teacher) |
| Val Action Accuracy | **56.29%** |
| Val Role Accuracy | **78.88%** |
| Backbone | ResNet50 pretrained ImageNet |
| Shared layer | FC(512) → ReLU → Dropout(0.3) |
| Role head | FC(128) → ReLU → Dropout(0.2) → FC(2) |
| Action head | FC(256) → ReLU → Dropout(0.2) → FC(12) |
| Loss | 0.3 × L_role + 0.7 × L_action |
| Epochs trained | 150 max, early stopping patience=30 |
| Optimizer | AdamW (lr=0.001, weight_decay=1e-4) |
| Script | `experiments/continue_no_environment.py` |

**Checkpoint keys:** `model_state_dict`, `val_acc`, `val_role_acc`

---

## INTERMEDIATE MODELS (14 Classes with Environment)

### 3. `flat_best.pt`
**File size:** 282 MB
**Trained:** Feb 6 2026

| Property | Value |
|----------|-------|
| Architecture | FlatClassifier (ResNet50) |
| Classes | 14 (6 student + 6 teacher + 2 environment) |
| Val Accuracy | 50.07% |
| Stopped at epoch | 80 |
| Script | `experiments/train_classifiers.py` |

**Checkpoint keys:** `epoch`, `model_state_dict`, `optimizer_state_dict`, `val_acc`, `class_names`

**Note:** Larger file because optimizer state was saved. Superseded by `flat_no_env_best.pt`.

---

### 4. `hierarchical_best.pt`
**File size:** 284 MB
**Trained:** Feb 6 2026

| Property | Value |
|----------|-------|
| Architecture | HierarchicalClassifier (ResNet50, 2-head) |
| Classes | 14 actions + 3 roles (student/teacher/environment) |
| Val Accuracy | 48.16% (WORSE than flat - reason: environment classes) |
| Script | `experiments/train_classifiers.py` |

**Checkpoint keys:** `epoch`, `model_state_dict`, `optimizer_state_dict`, `val_acc`, `class_names`

**Note:** Superseded by `hierarchical_no_env_best.pt`. Kept as comparison evidence.

---

## CASCADE MODELS (Hierarchical Approach - 4 Separate Models)

These are from the cascade experiment (role classifier → per-role action classifiers).
Final cascade accuracy was 49.12%, lower than the multi-task hierarchical model.

### 5. `cascade/role_classifier.pt`
**File size:** 92 MB
**Trained:** Feb 9 2026

| Property | Value |
|----------|-------|
| Architecture | SimpleClassifier (ResNet50) |
| Classes | 3 (student, teacher, environment) |
| Val Accuracy | **68.98%** |
| Head | FC(256) → ReLU → Dropout(0.3) → FC(3) |
| Epochs | 100 max, patience=20 |
| Script | `experiments/train_cascade_classifier.py` |

---

### 6. `cascade/student_action_classifier.pt`
**File size:** 92 MB
**Trained:** Feb 10 2026

| Property | Value |
|----------|-------|
| Architecture | SimpleClassifier (ResNet50) |
| Classes | 6 student actions (discuss, hand-raising, read, stand, talk, write) |
| Val Accuracy | **69.17%** |
| Training samples | Student images only |
| Script | `experiments/train_cascade_classifier.py` |

---

### 7. `cascade/teacher_action_classifier.pt`
**File size:** 92 MB
**Trained:** Feb 10 2026

| Property | Value |
|----------|-------|
| Architecture | SimpleClassifier (ResNet50) |
| Classes | 6 teacher actions (answer, blackboard-writing, guide, screen-writing, talk, teacher) |
| Val Accuracy | **69.15%** |
| Training samples | Teacher images only |
| Script | `experiments/train_cascade_classifier.py` |

---

### 8. `cascade/environment_action_classifier.pt`
**File size:** 92 MB
**Trained:** Feb 10 2026

| Property | Value |
|----------|-------|
| Architecture | SimpleClassifier (ResNet50) |
| Classes | 2 environment types (blackboard, screen) |
| Val Accuracy | **97.79%** |
| Training samples | Environment images only |
| Script | `experiments/train_cascade_classifier.py` |

---

## EARLY EXPERIMENTS (.pth files - Jan 2026)

These were very early experiments exploring different training strategies, before we settled on the final approach. All use the original 14-class setup.

| File | Size | Val Acc | Key Difference |
|------|------|---------|----------------|
| `exp1_baseline_best.pth` | 91 MB | ~45% | No class weighting |
| `exp2_strong_weights_best.pth` | 91 MB | ~46% | Strong class weights |
| `exp3_moderate_weights_best.pth` | 91 MB | ~47% | Moderate class weights |
| `exp4_focal_loss_best.pth` | 91 MB | ~46% | Focal loss instead of CE |
| `exp5_focal_plus_weights_best.pth` | 91 MB | ~47% | Focal loss + class weights |
| `exp6_label_smoothing_best.pth` | 91 MB | ~46% | Label smoothing (ε=0.1) |
| `exp7_efficientnet_best.pth` | 16 MB | ~44% | EfficientNet-B0 backbone |
| `exp8_heavy_augmentation_best.pth` | 91 MB | ~46% | Heavy augmentation |

**Note:** These were exploratory. ResNet50 with moderate class weighting (exp3) performed best among early experiments, informing the final setup.

---

## PERFORMANCE COMPARISON TABLE

| Model | Classes | Accuracy | Role Acc | Notes |
|-------|---------|----------|----------|-------|
| **flat_no_env_best.pt** ⭐ | 12 | **52.56%** | 77.22% | FINAL flat baseline |
| **hierarchical_no_env_best.pt** ⭐ | 12 | **56.29%** | 78.88% | FINAL proposed model |
| flat_best.pt | 14 | 50.07% | 71.34% | With environment |
| hierarchical_best.pt | 14 | 48.16% | 71.98% | With environment (worse!) |
| cascade (combined) | 14 | 49.12% | 68.98% | Cascade approach |
| cascade/student_action | 6 | 69.17% | — | Student only |
| cascade/teacher_action | 6 | 69.15% | — | Teacher only |
| cascade/environment_action | 2 | 97.79% | — | Environment only |

---

## HOW TO REPRODUCE

### Load Final Flat Model
```python
import torch
import torch.nn as nn
from torchvision import models

class FlatClassifier(nn.Module):
    def __init__(self, num_classes=12):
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
        return self.classifier(self.backbone(x))

model = FlatClassifier(num_classes=12)
checkpoint = torch.load('models/flat_no_env_best.pt', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"Val accuracy: {checkpoint['val_acc']:.2f}%")
```

### Load Final Hierarchical Model
```python
import torch
import torch.nn as nn
from torchvision import models

class HierarchicalClassifier(nn.Module):
    def __init__(self, num_classes=12, num_roles=2):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.shared = nn.Sequential(
            nn.Linear(num_features, 512), nn.ReLU(), nn.Dropout(0.3)
        )
        self.role_head = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, num_roles)
        )
        self.action_head = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, num_classes)
        )

    def forward(self, x):
        shared = self.shared(self.backbone(x))
        return self.role_head(shared), self.action_head(shared)

model = HierarchicalClassifier(num_classes=12, num_roles=2)
checkpoint = torch.load('models/hierarchical_no_env_best.pt', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"Val action acc: {checkpoint['val_acc']:.2f}%")
print(f"Val role acc:   {checkpoint['val_role_acc']:.2f}%")
```

### Class Labels (12 Classes, alphabetical order as loaded by ImageFolder)
```python
CLASS_NAMES = [
    'student_discuss',        # 0
    'student_hand-raising',   # 1
    'student_read',           # 2
    'student_stand',          # 3
    'student_talk',           # 4
    'student_write',          # 5
    'teacher_answer',         # 6
    'teacher_blackboard-writing',  # 7
    'teacher_guide',          # 8
    'teacher_screen-writing', # 9
    'teacher_talk',           # 10
    'teacher_teacher',        # 11
]

ROLES = ['student', 'teacher']  # role_head output indices
```

---

## RETRAIN FROM SCRATCH

To retrain the final models:

```bash
# Step 1: Create classification dataset from YOLO crops
python experiments/create_classification_dataset.py

# Step 2: Train both flat and hierarchical (12 classes)
python experiments/train_no_environment.py

# Step 3: Evaluate
python experiments/evaluate_no_environment.py

# Step 4: Shortcut learning analysis
python experiments/shortcut_learning_analysis.py
```

Expected training time (with GPU):
- Flat model: ~8-12 hours (150 epochs max, early stop ~80-100 epochs)
- Hierarchical model: ~8-12 hours (150 epochs max)
- Evaluation: ~5 minutes
- Shortcut analysis: ~30 minutes

---

*Last updated: February 2026*
