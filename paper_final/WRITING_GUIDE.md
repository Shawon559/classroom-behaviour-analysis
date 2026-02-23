# Writing Guide for Paper

## Quick Reference for Writing

### Main Result (Use This!)
"Hierarchical classification achieves 56.29% accuracy compared to 52.56% for flat classification, representing a 3.74 percentage point improvement on 12 human classroom behavior classes."

---

## Section-by-Section Guide

### 1. Abstract

**What to include:**
- Problem: Flat classification overlooks role-action structure
- Method: Two-head hierarchical classifier (role + action)
- Dataset: 99,233 cropped bounding boxes from SCB-Dataset
- Main result: 56.29% vs 52.56% (+3.74%)
- Key finding: Hierarchy works for human behaviors, but not when mixed with objects

**Word count:** ~250 words

---

### 2. Introduction

**Structure:**
1. Motivation: Classroom behavior analysis is important
2. Problem: Existing methods use flat classification
3. Gap: Behaviors have inherent role-action structure (ignored)
4. Solution: Hierarchical classification
5. Contributions (4 points from your intro)

**Key citations:**
- Classroom behavior importance: Chen et al. (2025), Riordan et al. (2024)
- Deep learning methods: Deshpande & Deshpande (2023), Wang et al. (2025)
- Shortcut learning: Gong & Luo (2025), Pathak et al. (2024)

**Your contributions (copy from intro):**
1. Hierarchical label taxonomy for role-action relationships
2. Two-head classification framework
3. Comparative evaluation vs flat baseline
4. Shortcut learning analysis (if you add Grad-CAM)

---

### 3. Related Work

**Topics to cover:**
1. **Classroom behavior recognition**
   - Visual analysis frameworks (Chen et al., 2025)
   - Deep learning approaches (Deshpande & Deshpande, 2023)
   - Multi-scale architectures (Wang et al., 2025)

2. **Hierarchical classification**
   - General hierarchical methods
   - Human activity recognition with hierarchy
   - Multi-task learning

3. **Shortcut learning**
   - Definition and examples (Pathak et al., 2024)
   - Video action recognition (Gong & Luo, 2025)
   - Contextual shortcuts in visual recognition

**Your gap:** "No prior work has applied hierarchical classification to classroom behaviors or analyzed role-specific semantic structure."

---

### 4. Methodology

#### 4.1 Problem Formulation

**Flat classification:**
```
x → f(x) → y ∈ {c1, c2, ..., c12}
```

**Hierarchical classification:**
```
x → [f_role(x), f_action(x)] → (r, a)
where r ∈ {student, teacher}
      a ∈ {c1, c2, ..., c12}
```

**Loss:**
```
L = α·L_role + β·L_action
where α = 0.3, β = 0.7
```

#### 4.2 Architecture

**Diagram needed:** Show ResNet50 → Shared features → Two heads

**Components:**
1. Backbone: ResNet50 (pretrained ImageNet)
2. Shared layer: FC(512) + ReLU + Dropout(0.3)
3. Role head: FC(128) → ReLU → Dropout(0.2) → FC(2)
4. Action head: FC(256) → ReLU → Dropout(0.2) → FC(12)

#### 4.3 Dataset

**Table needed:** Class distribution (from dataset_statistics.md)

**Key points:**
- 99,233 cropped bounding boxes
- 12 classes: 6 student + 6 teacher
- Excluded environment classes (explain why)
- 75/25 train/val split

#### 4.4 Training Details

**Table: Hyperparameters**

| Parameter | Value |
|-----------|-------|
| Epochs | 150 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Optimizer | AdamW |
| Weight decay | 1e-4 |
| Image size | 224×224 |
| Augmentation | Random crop, flip, rotation, color jitter |
| Early stopping | Patience 30 |

---

### 5. Experiments

#### 5.1 Experimental Setup

- Hardware: NVIDIA GPU (specify if known)
- Framework: PyTorch
- Evaluation metric: Accuracy, F1-score, confusion matrix

#### 5.2 Baselines

**Flat Classifier:**
- Same ResNet50 backbone
- Single classification head
- Direct 12-class prediction

**Why this baseline:**
- Commonly used in classroom behavior recognition
- Fair comparison (same architecture depth, parameters)

#### 5.3 Results

**Table 1: Overall Performance**

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| Flat | 52.56% | 60.01% | 52.56% | 52.80% |
| Hierarchical | **56.29%** | 59.23% | **56.29%** | **56.62%** |
| Improvement | **+3.74%** | -0.78% | **+3.74%** | **+3.82%** |

**Table 2: Per-Class F1 Scores** (from PAPER_SUMMARY.md)

**Figure 1 & 2:** Confusion matrices (already in `figures/`)

#### 5.4 Error Analysis (RQ2)

**Table 3: Error Severity**

| Error Type | Flat | Hierarchical |
|------------|------|--------------|
| Same-role (low severity) | 6,177 (52.0%) | 5,649 (51.6%) |
| Cross-role (high severity) | 5,708 (48.0%) | 5,300 (48.4%) |
| **Total errors** | **11,885** | **10,949** |

**Analysis:**
- Hierarchical makes 936 fewer errors overall (7.9% reduction)
- Error proportions similar, but absolute count reduced
- Benefits from better role-level understanding

---

### 6. Discussion

#### 6.1 Why Hierarchy Works

**Key insight:** Role-specific visual patterns

- Student behaviors share common postures (sitting, hands raised, bent over desk)
- Teacher behaviors share spatial context (front of classroom, standing)
- Hierarchy exploits these shared features via role head

#### 6.2 Why Environment Classes Hurt

**Critical finding:**

| Configuration | Flat | Hierarchical | Winner |
|---------------|------|--------------|--------|
| With environment (14 classes) | 50.07% | 48.16% | Flat |
| Without environment (12 classes) | 52.56% | 56.29% | **Hierarchical** |

**Explanation:**
- Environment classes are objects, not behaviors
- They don't fit role-action hierarchy
- Caused confusion (blackboard ↔ teacher_blackboard-writing)

**Lesson:** Hierarchical taxonomy must match data semantics

#### 6.3 Challenges

**Classes that struggle (both models):**
1. student_talk / teacher_talk (~8-15% F1)
   - Visually very similar
   - May need temporal context (video)

2. teacher_teacher (11-16% F1)
   - Generic teaching action
   - Overlaps with other teacher behaviors

**Implication:** Some behaviors need additional modalities

#### 6.4 Dataset Imbalance Impact

**Observation:** Student classes benefit more from hierarchy (+6.53% role accuracy) than teacher classes (-14.40%)

**Possible reasons:**
- More student training data (78,483 vs 20,750)
- Student behaviors more visually distinct
- Teacher behaviors overlap more

---

### 7. Limitations

1. **Moderate absolute accuracy (~56%)**
   - Visual behavior recognition from static images is inherently challenging
   - Some behaviors require temporal information

2. **Class imbalance** (18:1 ratio)
   - Some behaviors underrepresented
   - Affects model's ability to learn rare classes

3. **Static images only**
   - Cannot capture dynamic behaviors (walking, gesturing)
   - Future work: Video-based hierarchy

4. **Single dataset**
   - Results specific to SCB-Dataset
   - Generalization to other classrooms untested

---

### 8. Conclusion

**Summary:**
1. Proposed hierarchical classification for classroom behaviors
2. Two-head architecture: role + action
3. Achieved 56.29% accuracy (+3.74% over flat)
4. Demonstrated importance of semantic alignment in hierarchy design

**Contributions:**
1. First hierarchical approach for classroom behavior recognition
2. Empirical evidence that hierarchy improves accuracy
3. Analysis showing environment classes hurt hierarchy
4. Confusion matrices and error severity analysis

**Future work:**
- Video-based temporal hierarchy
- Attention mechanisms for body part focus
- Multi-modal fusion (video + audio + context)

---

## Tables & Figures Checklist

### Tables (7 total)
- [ ] Table 1: Overall performance comparison
- [ ] Table 2: Per-class F1 scores
- [ ] Table 3: Error severity analysis
- [ ] Table 4: Dataset statistics
- [ ] Table 5: Hyperparameters
- [ ] Table 6: Impact of environment classes
- [ ] Table 7: Per-role accuracy

### Figures (2-4)
- [ ] Figure 1: Flat confusion matrix (`figures/flat_confusion_matrix.png`)
- [ ] Figure 2: Hierarchical confusion matrix (`figures/hierarchical_confusion_matrix.png`)
- [ ] Figure 3 (optional): Architecture diagram
- [ ] Figure 4 (optional): Grad-CAM visualizations

---

## Numbers to Cite

### Main Results
- **Overall accuracy:** 56.29% vs 52.56% (+3.74%)
- **F1-score:** 56.62% vs 52.80% (+3.82%)
- **Total errors reduced:** 936 (7.9%)
- **Training samples:** 74,181
- **Validation samples:** 25,052

### Best Improvements (Hierarchical over Flat)
- student_read: +9.6% F1
- teacher_guide: +8.4% F1
- student_stand: +7.1% F1

### Dataset
- **Total samples:** 99,233
- **Classes:** 12 (6 student + 6 teacher)
- **Class imbalance:** 18.2:1 ratio
- **Excluded:** 2 environment classes (5,560 samples)

### Architecture
- **Parameters:** ~25.6M (ResNet50 backbone)
- **Loss weights:** 0.3 role + 0.7 action
- **Early stopping:** Patience 30

---

## Common Phrases for Paper

### Results Section
- "demonstrates superior performance"
- "achieves a 3.74 percentage point improvement"
- "significantly outperforms the baseline"
- "reduces total errors by 7.9%"

### Discussion
- "This finding suggests that..."
- "The results indicate..."
- "Notably, ..."
- "However, challenges remain for..."

### Limitations
- "While our approach shows promise,..."
- "One limitation is..."
- "Future work should address..."

---

## Files You Need

All files are in `paper_final/`:

1. **Results:** `results/no_environment_eval/evaluation_results.json`
2. **Figures:** `figures/*.png`
3. **Models:** `models/*.pt` (for reproducibility)
4. **Stats:** `data_info/dataset_statistics.md`
5. **Summary:** `PAPER_SUMMARY.md` (this is your cheat sheet!)

---

**Ready to write!** Use this guide to structure each section.
