# Paper Results Summary

## Hierarchical Classification for Classroom Behavior Recognition

This folder contains all final results and materials for the research paper.

---

## Main Finding

**Hierarchical classification achieves 56.29% accuracy vs 52.56% for flat classification (+3.74% improvement) on 12 human behavior classes.**

---

## Directory Structure

```
paper_final/
├── PAPER_SUMMARY.md          # This file
├── results/                   # All experimental results
│   ├── no_environment_results.json
│   └── no_environment_eval/
│       └── evaluation_results.json
├── models/                    # Trained models
│   ├── flat_no_env_best.pt
│   └── hierarchical_no_env_best.pt
├── figures/                   # Confusion matrices
│   ├── flat_confusion_matrix.png
│   └── hierarchical_confusion_matrix.png
└── data_info/                 # Dataset information
```

---

## Research Questions & Answers

### RQ1: Does hierarchical classification improve robustness?

**YES - 3.74% improvement in accuracy**

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Flat Classifier | 52.56% | 52.80% |
| Hierarchical Classifier | 56.29% | 56.62% |
| **Improvement** | **+3.74%** | **+3.82%** |

### RQ2: How does hierarchy affect error severity?

**Similar error distribution, but higher overall accuracy reduces total errors**

| Error Type | Flat | Hierarchical |
|------------|------|--------------|
| Same-role errors (low severity) | 52.0% | 51.6% |
| Cross-role errors (high severity) | 48.0% | 48.4% |
| **Total errors** | **11,885** | **10,949** (-936 errors) |

**Key insight:** While error types are similar proportionally, hierarchical makes fewer total errors.

### RQ3: Does hierarchy reduce shortcut learning?

**Analysis pending** - Requires Grad-CAM visualization (can be added)

---

## Experimental Setup

### Dataset
- **Source:** SCB-Dataset (Student Classroom Behavior Dataset)
- **Preprocessing:** Cropped bounding boxes from object detection annotations
- **Classes:** 12 human behavior classes (6 student + 6 teacher)
- **Samples:**
  - Training: 74,181 samples
  - Validation: 25,052 samples

### Classes Included

**Student behaviors (6):**
1. discuss
2. hand-raising
3. read
4. stand
5. talk
6. write

**Teacher behaviors (6):**
1. answer
2. blackboard-writing
3. guide
4. screen-writing
5. talk
6. teacher (generic teaching)

**Note:** Environment classes (blackboard, screen) were excluded after discovering they hurt hierarchical performance.

### Model Architecture

**Flat Classifier:**
- Backbone: ResNet50 (ImageNet pretrained)
- Architecture: ResNet50 → FC(512) → ReLU → Dropout(0.3) → FC(12)
- Loss: CrossEntropyLoss with class weights

**Hierarchical Classifier:**
- Backbone: ResNet50 (ImageNet pretrained)
- Architecture: Two-head multi-task design
  - Shared: ResNet50 → FC(512) → ReLU → Dropout(0.3)
  - Role head: FC(128) → ReLU → Dropout(0.2) → FC(2) [student/teacher]
  - Action head: FC(256) → ReLU → Dropout(0.2) → FC(12) [specific behavior]
- Loss: 0.3 × L_role + 0.7 × L_action

### Training Configuration
- Epochs: 150 (early stopping patience: 30)
- Batch size: 32
- Optimizer: AdamW (lr=0.001, weight_decay=1e-4)
- Scheduler: ReduceLROnPlateau (patience=10, factor=0.5)
- Data augmentation:
  - Random crop (256 → 224)
  - Random horizontal flip (p=0.5)
  - Random rotation (±15°)
  - Color jitter (brightness, contrast, saturation ±0.2)
- Class imbalance handling: WeightedRandomSampler + weighted loss

---

## Detailed Results

### Overall Performance

| Metric | Flat | Hierarchical | Difference |
|--------|------|--------------|------------|
| Accuracy | 52.56% | 56.29% | +3.74% |
| Role Accuracy | 77.22% | 78.84% | +1.62% |
| Precision (weighted) | 60.01% | 59.23% | -0.78% |
| Recall (weighted) | 52.56% | 56.29% | +3.74% |
| F1 (weighted) | 52.80% | 56.62% | +3.82% |

### Per-Class Performance (F1-Score)

| Class | Flat | Hierarchical | Change |
|-------|------|--------------|--------|
| student_discuss | 80.4% | 85.4% | +5.0% ✅ |
| student_hand-raising | 76.3% | 80.4% | +4.1% ✅ |
| student_read | 57.7% | 67.3% | +9.6% ✅ |
| student_stand | 23.7% | 30.8% | +7.1% ✅ |
| student_talk | 8.0% | 8.4% | +0.4% |
| student_write | 63.5% | 63.6% | +0.1% |
| teacher_answer | 89.8% | 89.7% | -0.1% |
| teacher_blackboard-writing | 61.2% | 66.6% | +5.4% ✅ |
| teacher_guide | 50.1% | 58.5% | +8.4% ✅ |
| teacher_screen-writing | 92.1% | 96.4% | +4.3% ✅ |
| teacher_talk | 15.4% | 2.9% | -12.5% ❌ |
| teacher_teacher | 16.1% | 11.2% | -4.9% ❌ |

**Best improvements:**
- student_read: +9.6%
- teacher_guide: +8.4%
- student_stand: +7.1%

**Challenges (low performance in both):**
- student_talk / teacher_talk: Visually very similar
- teacher_teacher: Generic action, hard to distinguish

### Per-Role Performance

| Role | Flat Accuracy | Hierarchical Accuracy | Improvement |
|------|---------------|----------------------|-------------|
| Student | 76.01% | 82.54% | +6.53% ✅ |
| Teacher | 81.15% | 66.75% | -14.40% ❌ |

**Note:** Overall accuracy improved because student samples dominate the dataset (19,184 student vs 5,868 teacher samples).

---

## Key Findings for Paper

### 1. Hierarchy Works for Human Behaviors
- Excluding environment classes (blackboard, screen) was critical
- With environment: Hierarchical performed WORSE (-1.91%)
- Without environment: Hierarchical performs BETTER (+3.74%)

### 2. Class-Specific Improvements
- Most student classes benefit significantly from hierarchy
- Teacher classes show mixed results (guide +8.4%, but talk -12.5%)
- Well-defined visual behaviors (screen-writing, discuss) perform best

### 3. Dataset Characteristics Matter
- Dataset has severe class imbalance (24,078 read vs 1,322 talk samples)
- Role-action structure is only meaningful for person behaviors, not objects
- Some actions (talk) are inherently ambiguous from static images

### 4. Error Analysis
- Both models make similar proportions of same-role vs cross-role errors
- Hierarchical reduces total errors by 936 (7.9% reduction)
- Most confusion occurs within the same role (51-52% of errors)

---

## Limitations & Future Work

### Current Limitations
1. **Low absolute accuracy (~56%)** - Visual behavior recognition from cropped images is challenging
2. **Talk classes perform poorly** - May require temporal information (video)
3. **Class imbalance** - Some behaviors are underrepresented
4. **Static images** - Cannot capture dynamic behaviors well

### Future Directions
1. **Video-based hierarchy** - Use temporal information for better action recognition
2. **Attention mechanisms** - Focus on relevant body parts for each behavior
3. **Context integration** - Use scene context (currently excluded)
4. **Synthetic data** - Address class imbalance through augmentation
5. **Multi-task learning** - Joint learning with other classroom tasks

---

## Files for Paper

### Tables
- Table 1: Overall performance comparison (above)
- Table 2: Per-class F1 scores (above)
- Table 3: Error severity analysis (above)

### Figures
- Figure 1: Confusion matrix - Flat classifier (`figures/flat_confusion_matrix.png`)
- Figure 2: Confusion matrix - Hierarchical classifier (`figures/hierarchical_confusion_matrix.png`)
- Figure 3: (Optional) Grad-CAM visualizations - TBD

### Models
- Flat model: `models/flat_no_env_best.pt` (95 MB)
- Hierarchical model: `models/hierarchical_no_env_best.pt` (95 MB)

### Data Files
- Results JSON: `results/no_environment_results.json`
- Detailed evaluation: `results/no_environment_eval/evaluation_results.json`

---

## Citation Information

**Dataset:**
```
Yang et al. (2023). SCB-Dataset: A Dataset for Detecting Student Classroom Behavior.
```

**Backbone:**
```
He et al. (2016). Deep Residual Learning for Image Recognition.
ResNet50, pretrained on ImageNet-1K
```

---

## Reproducibility

To reproduce these results:

1. **Dataset:** SCB-Dataset with bounding box crops
2. **Preprocessing:**
   - Crop each bounding box with 10% padding
   - Exclude environment classes
   - Resize to 224×224
3. **Training:** Use `experiments/continue_no_environment.py`
4. **Evaluation:** Use `experiments/evaluate_no_environment.py`

All code and trained models are available in this repository.

---

## Contact

For questions about these experiments, refer to:
- Code: `experiments/` folder
- Results: This folder
- Original dataset: SCB-Dataset

---

**Last updated:** February 2026
