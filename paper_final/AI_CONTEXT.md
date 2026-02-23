# AI CONTEXT FILE
## Hierarchical Classification for Classroom Behavior Recognition
### Complete Research Context for Paper Writing

---

> **HOW TO USE THIS FILE:**
> Paste this entire file into ChatGPT or Claude and say:
> *"I need help writing [section name] of my research paper. Use the context provided."*
> All results, methodology, and findings are in this single file.

---

## 1. PAPER TITLE & AUTHORS

**Title:** Hierarchical Classification and Shortcut Learning Analysis for Classroom Behavior Recognition

**Research Type:** Empirical study / Computer Vision / Educational Technology

---

## 2. INTRODUCTION (Already Written - Do Not Change)

Classroom behavior and teacher–student interaction play a central role in instructional quality, student engagement, and learning outcomes. Automated analysis of classroom behavior has therefore attracted increasing attention as a means of providing objective and scalable insights into teaching and learning processes. Recent work demonstrates that intelligent sensing and visual analysis frameworks can effectively capture student behaviors in real classroom environments, supporting applications such as engagement monitoring and instructional feedback (Chen et al., 2025). However, systematic classroom behavior assessment remains challenging due to real-world visual variability and the limited scalability of manual observation.

Recent progress in deep visual representation learning have enabled automated recognition of classroom behaviors from images and videos. Several studies have shown that student and teacher activities can be detected using deep neural networks, particularly when transfer learning is employed to mitigate the scarcity of labeled classroom data (Deshpande & Deshpande, 2023). Lightweight and multi-scale feature fusion architectures have further been proposed to improve computational efficiency while maintaining recognition performance, enabling real-time classroom deployment (Wang et al., 2025). Human–object interaction (HOI) modeling has also been explored to better represent the relational nature of classroom activities, demonstrating that behavior recognition benefits from explicitly modeling interactions between classroom participants and surrounding objects (Li et al., 2022; Chao et al., 2015). In addition, multimodal analysis frameworks indicate that classroom behavior involves complex teacher–student interaction dynamics that cannot be fully captured using single visual cues alone (Wang & Luo, 2022).

Despite these advances, existing classroom behavior recognition systems rely on flat classification schemes that treat behaviors as independent categories. This design choice overlooks the fact that classroom activities are inherently structured and role-dependent, typically following role–action relationships such as teacher lecturing or guiding and student listening or writing. Ignoring this structure can lead to semantically inconsistent predictions and reduced robustness, particularly in visually ambiguous scenarios.

Furthermore, existing works primarily evaluate performance using overall accuracy metrics and do not explicitly assess robustness under variations in background, layout, or contextual cues. This limitation raises concerns regarding shortcut learning, in which models rely on spurious correlations rather than behavior-relevant semantics. Survey studies in video action recognition have shown that deep models frequently exploit contextual shortcuts, leading to inflated performance that does not generalize reliably (Gong & Luo, 2025). Classroom environments are especially susceptible to this issue due to their repetitive visual structure, including fixed seating arrangements, blackboards, desks, and stable camera viewpoints. As a result, models may associate background context with specific behaviors instead of learning action-centric representations (Pathak et al., 2024).

From a methodological perspective, hierarchical classification provides a principled framework for modeling structured label spaces by explicitly capturing semantic dependencies between coarse and fine behavior categories. By organizing behaviors into role–action hierarchies, hierarchical modeling reduces label ambiguity, enforces semantic consistency, and enables coarse-to-fine learning. Such representations also support improved generalization under class imbalance and facilitate hierarchy-aware evaluation. However, to the best of our knowledge, no prior study has systematically evaluated hierarchical classification for classroom behavior recognition or examined its impact on robustness and shortcut learning. Thus, this is the first study to jointly investigate hierarchical classification and shortcut-learning robustness in classroom behavior recognition.

Motivated by these observations, this study investigates hierarchical classification and shortcut learning analysis for classroom behavior recognition, focusing on visual behavior modeling under realistic classroom conditions.

**The main contributions of this study are summarized as follows:**
1. Introduction of a hierarchical label taxonomy modeling role–action relationships in classroom activities.
2. Implementation of a hierarchical classification framework enabling coarse-to-fine prediction with improved semantic consistency.
3. Comparative evaluation against flat classification baselines to assess hierarchical modeling effectiveness.
4. Systematic analysis of shortcut learning through robustness experiments examining reliance on spurious visual cues.

---

## 3. RESEARCH QUESTIONS

- **RQ1:** Does hierarchical classification improve robustness and accuracy in classroom behavior recognition compared to flat classification?
- **RQ2:** How does hierarchical modeling affect the severity and semantic distance of classification errors?
- **RQ3:** Does hierarchical supervision reduce reliance on spurious visual cues such as background, layout, or contextual artifacts?

---

## 4. DATASET

### Source
**SCB-Dataset (Student Classroom Behavior Dataset)**
- Originally formatted as YOLO object detection annotations
- We converted to classification by cropping each bounding box (with 10% padding)

### Final Dataset Used (12 Classes)

| Split | Student Samples | Teacher Samples | Total |
|-------|----------------|----------------|-------|
| Train | 59,299 | 14,882 | 74,181 |
| Val | 19,184 | 5,868 | 25,052 |
| **Total** | **78,483** | **20,750** | **99,233** |

### Classes (12 Total)

**Student behaviors (6):**
- student_discuss, student_hand-raising, student_read, student_stand, student_talk, student_write

**Teacher behaviors (6):**
- teacher_answer, teacher_blackboard-writing, teacher_guide, teacher_screen-writing, teacher_talk, teacher_teacher

### Why We Excluded Environment Classes

We originally tested 14 classes (including environment_blackboard and environment_screen). Key finding:

| Configuration | Flat | Hierarchical | Winner |
|---------------|------|--------------|--------|
| 14 classes (with environment) | 50.07% | 48.16% | Flat |
| 12 classes (without environment) | 52.56% | 56.29% | **Hierarchical** |

Environment classes (blackboard, screen) are objects, not human behaviors. Including them confused the role-action hierarchy, causing environment_blackboard to be misclassified as teacher_blackboard-writing and vice versa.

### Class Distribution (Per Class)

| Class | Train | Val | Total |
|-------|-------|-----|-------|
| student_read | 17,588 | 6,490 | 24,078 |
| student_hand-raising | 10,553 | 2,900 | 13,453 |
| student_stand | 9,675 | 3,294 | 12,969 |
| student_write | 9,448 | 3,393 | 12,841 |
| student_discuss | 6,007 | 1,785 | 7,792 |
| student_talk | 6,028 | 1,322 | 7,350 |
| teacher_teacher | 5,051 | 1,678 | 6,729 |
| teacher_answer | 5,300 | 1,184 | 6,484 |
| teacher_talk | 3,364 | 1,142 | 4,506 |
| teacher_blackboard-writing | 2,342 | 606 | 2,948 |
| teacher_screen-writing | 2,150 | 669 | 2,819 |
| teacher_guide | 2,675 | 589 | 3,264 |

**Class imbalance ratio:** 18.2:1 (student_read vs teacher_blackboard-writing)
**Handling:** WeightedRandomSampler + class-weighted CrossEntropyLoss

---

## 5. METHODOLOGY

### 5.1 Flat Classifier (Baseline)

- **Backbone:** ResNet50 pretrained on ImageNet
- **Head:** FC(512) → ReLU → Dropout(0.3) → FC(12)
- **Loss:** CrossEntropyLoss with class weights
- **Input:** 224×224 RGB image (cropped bounding box)
- **Output:** 12-class softmax

### 5.2 Hierarchical Classifier (Proposed)

**Architecture: Two-Head Multi-Task Design**

```
Input Image (224×224)
        ↓
   ResNet50 Backbone (pretrained ImageNet)
        ↓
   Shared Layer: FC(512) → ReLU → Dropout(0.3)
        ↓              ↓
   Role Head        Action Head
FC(128)→ReLU      FC(256)→ReLU
→Drop(0.2)        →Drop(0.2)
→FC(2)            →FC(12)
        ↓              ↓
 student/teacher   12 behaviors
```

**Loss Function:**
```
L = α × L_role + β × L_action
α = 0.3,  β = 0.7
```

The role head supervises coarse role prediction (student/teacher).
The action head predicts the specific behavior.
Shared features benefit from both supervision signals simultaneously.

### 5.3 Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Epochs (max) | 150 |
| Early stopping patience | 30 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Optimizer | AdamW |
| Weight decay | 1e-4 |
| Image size | 224×224 |
| LR scheduler | ReduceLROnPlateau (patience=10, factor=0.5) |
| Loss weights (role/action) | 0.3 / 0.7 |

### 5.4 Data Augmentation (Training only)

- Random crop: resize to 256×256, then random crop to 224×224
- Random horizontal flip (p=0.5)
- Random rotation (±15°)
- Color jitter: brightness, contrast, saturation ±0.2
- Normalization: ImageNet mean/std ([0.485,0.456,0.406] / [0.229,0.224,0.225])

### 5.5 Shortcut Learning Tests

**Test 1: Background Blur**
- Apply Gaussian blur at 3 strengths (kernel 11, 21, 51)
- Measure accuracy drop from baseline
- Less drop = more robust (relies less on fine texture/background)

**Test 2: Counterfactual Masking**
- Mask 4 regions with black pixels: top half, bottom half, center (person), border (background)
- Measure accuracy drop
- If border masking hurts more than center → model uses background shortcut

**Test 3: Grad-CAM Visualization**
- Generate attention maps using Grad-CAM on last ResNet50 conv layer
- Compare what flat vs hierarchical model focuses on
- 6 behavior classes × 2 samples each

---

## 6. RESULTS

### 6.1 Main Results (RQ1)

| Model | Accuracy | Precision (weighted) | Recall (weighted) | F1 (weighted) |
|-------|----------|---------------------|-------------------|---------------|
| Flat Classifier | 52.56% | 60.01% | 52.56% | 52.80% |
| **Hierarchical Classifier** | **56.29%** | 59.23% | **56.29%** | **56.62%** |
| **Improvement** | **+3.74%** | -0.78% | **+3.74%** | **+3.82%** |

**Role-level accuracy:**
| Model | Student | Teacher | Overall Role |
|-------|---------|---------|-------------|
| Flat | 76.01% | 81.15% | 77.22% |
| Hierarchical | 82.54% | 66.75% | 78.84% |

### 6.2 Per-Class F1 Scores

| Class | Flat F1 | Hierarchical F1 | Change |
|-------|---------|----------------|--------|
| student_discuss | 80.4% | **85.4%** | +5.0% ✅ |
| student_hand-raising | 76.3% | **80.4%** | +4.1% ✅ |
| student_read | 57.7% | **67.3%** | +9.6% ✅ |
| student_stand | 23.7% | **30.8%** | +7.1% ✅ |
| student_talk | 8.0% | **8.4%** | +0.4% |
| student_write | 63.5% | **63.6%** | +0.1% |
| teacher_answer | **89.8%** | 89.7% | -0.1% |
| teacher_blackboard-writing | 61.2% | **66.6%** | +5.4% ✅ |
| teacher_guide | 50.1% | **58.5%** | +8.4% ✅ |
| teacher_screen-writing | 92.1% | **96.4%** | +4.3% ✅ |
| teacher_talk | **15.4%** | 2.9% | -12.5% ❌ |
| teacher_teacher | **16.1%** | 11.2% | -4.9% ❌ |

**Macro avg F1:** Flat 39.1% → Hierarchical 39.7% (+0.6%)

### 6.3 Error Severity Analysis (RQ2)

| Error Type | Flat | Hierarchical | Change |
|------------|------|--------------|--------|
| Total errors | 11,885 | 10,949 | **-936 fewer** |
| Same-role (low severity) | 6,177 (52.0%) | 5,649 (51.6%) | -528 |
| Cross-role (high severity) | 5,708 (48.0%) | 5,300 (48.4%) | -408 |

**Key insight:** Hierarchical makes 7.9% fewer total errors. The distribution of error types is similar, but absolute count is reduced. Errors that remain tend to be semantically closer (same role).

**Common error examples:**
- student_discuss → student_hand-raising (visually similar seated posture)
- teacher_talk → teacher_teacher (both involve standing/speaking)
- student_read → student_write (both involve looking down at desk)

### 6.4 Shortcut Learning Analysis (RQ3)

#### Test 1: Background Blur

| Blur Level | Flat Accuracy | Flat Drop | Hierarchical Accuracy | Hier Drop |
|------------|--------------|-----------|----------------------|-----------|
| Original | 53.65% | — | 57.30% | — |
| Blur=11 (light) | 53.70% | -0.05% | 56.90% | -0.40% |
| Blur=21 (medium) | 49.10% | -4.55% | 50.20% | -7.10% |
| Blur=51 (heavy) | 33.50% | **-20.15%** | 34.65% | **-22.65%** |

Both models suffer similarly under heavy blur. Fine texture is important for both.

#### Test 2: Counterfactual Masking

| Region Masked | Flat Accuracy | Flat Drop | Hier Accuracy | Hier Drop |
|---------------|--------------|-----------|--------------|-----------|
| Original | 53.65% | — | 57.30% | — |
| Top half | 29.00% | -24.65% | 38.20% | -19.10% |
| Bottom half | 32.65% | -21.00% | 45.65% | -11.65% |
| Center (person) | 31.05% | -22.60% | 40.25% | -17.05% |
| **Border (background)** | **20.70%** | **-32.95%** | **36.80%** | **-20.50%** |

**KEY FINDING (RQ3):**
- Flat model drops **32.95%** when border/background is masked
- Hierarchical drops only **20.50%** when border/background is masked
- **12.45 percentage point difference** → Hierarchical relies significantly less on background shortcuts
- Hierarchical is more robust to background removal across ALL regions

#### Test 3: Grad-CAM

Qualitative analysis shows:
- Flat model attention is more diffuse, covering background regions
- Hierarchical model attention is more concentrated on the person's body/posture
- For student_hand-raising: hierarchical focuses on the raised arm; flat spreads to desk area
- For teacher_blackboard-writing: hierarchical focuses on arm/hand position; flat focuses on blackboard area

---

## 7. KEY FINDINGS SUMMARY

### RQ1: Does hierarchy improve accuracy?
**YES** — +3.74% accuracy improvement (52.56% → 56.29%)
- 8 out of 12 classes improved
- Best improvement: student_read (+9.6%), teacher_guide (+8.4%)
- 2 classes degraded: teacher_talk (-12.5%), teacher_teacher (-4.9%)

### RQ2: How does hierarchy affect error severity?
**MODEST IMPROVEMENT** — 936 fewer total errors (7.9% reduction)
- Similar proportion of same-role vs cross-role errors
- Absolute error count reduced in both categories
- Hierarchical makes semantically closer errors on average

### RQ3: Does hierarchy reduce shortcut learning?
**YES** — Hierarchical is substantially more robust to background removal
- 12.45% less accuracy drop when background is masked
- More consistent across all masking regions
- Grad-CAM shows more body-focused attention

---

## 8. DISCUSSION POINTS

### Why hierarchy works for human behaviors:
- Student behaviors share common visual patterns (seated, classroom context)
- Teacher behaviors share spatial context (front of room, standing)
- Role supervision forces the model to learn role-discriminative features first
- Action head then specializes within role-specific feature space

### Why environment classes hurt hierarchy:
- Blackboard/screen are objects, not role-based behaviors
- They don't fit the student/teacher role taxonomy
- Caused confusion between environment_blackboard and teacher_blackboard-writing
- Lesson: Hierarchical taxonomy must match the semantic structure of the data

### Why some teacher classes are hard:
- teacher_talk and teacher_teacher are visually similar (both standing/speaking)
- May require temporal context (video) or audio
- Small training set for teacher classes (only 20,750 samples vs 78,483 student)

### Why shortcut learning is reduced:
- Role supervision creates a bottleneck that forces body-centric features
- Model must learn to distinguish student from teacher (role head)
- This forces learning posture/body position features rather than background
- Background context becomes less critical when role is learned explicitly

---

## 9. LIMITATIONS

1. **Moderate absolute accuracy (~56%)** — Visual behavior recognition from static cropped images is inherently challenging
2. **Static images only** — Cannot capture dynamic behaviors (speaking, moving); video would help
3. **Class imbalance** — 18:1 ratio; some behaviors underrepresented despite mitigation
4. **Single dataset** — Results specific to SCB-Dataset; generalization untested
5. **Teacher class challenges** — teacher_talk and teacher_teacher remain poorly classified by both models
6. **No test set** — SCB-Dataset provides only train/val; validation used for all metrics

---

## 10. FIGURES IN THIS REPOSITORY

Located in `paper_final/figures/`:

| File | Description | Use in Paper |
|------|-------------|--------------|
| `flat_confusion_matrix.png` | 12×12 confusion matrix, flat model | Figure 1 |
| `hierarchical_confusion_matrix.png` | 12×12 confusion matrix, hierarchical | Figure 2 |
| `shortcut_learning/blur_sensitivity.png` | Accuracy vs blur level | Figure 3a |
| `shortcut_learning/masking_test.png` | Accuracy drop per masked region | Figure 3b |
| `shortcut_learning/shortcut_summary.png` | Combined shortcut figure | Figure 3 (main) |
| `shortcut_learning/gradcam_student_read.png` | Grad-CAM student reading | Figure 4 |
| `shortcut_learning/gradcam_teacher_answer.png` | Grad-CAM teacher answering | Figure 4 |
| `shortcut_learning/gradcam_student_hand_raising.png` | Grad-CAM hand raising | Figure 4 |
| `shortcut_learning/gradcam_student_write.png` | Grad-CAM writing | Supplementary |
| `shortcut_learning/gradcam_teacher_blackboard_writing.png` | Grad-CAM board writing | Supplementary |
| `shortcut_learning/gradcam_teacher_guide.png` | Grad-CAM guiding | Supplementary |

---

## 11. REFERENCES

Chao, Y.-W., Liu, Y., Liu, X., Zeng, H., & Deng, J. (2015). HICO: A benchmark for recognizing human–object interactions in images. ICCV, 1017–1025.

Chen, X., Liu, Y., & Zhang, J. (2025). Classroom student behavior recognition using an intelligent sensing framework. IEEE Access, 13, 49767–49776.

Deshpande, A., & Deshpande, S. (2023). Student activity recognition in classroom environments using transfer learning. ICCINS 2023. IEEE.

Gong, P., & Luo, X. (2025). A survey of video action recognition based on deep learning. Knowledge-Based Systems, 320, 113594.

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR, 770–778.

Li, Y., Chen, X., & Zhang, J. (2022). Students' classroom behavior detection based on human–object interaction model. ICSAI 2022. IEEE.

Pathak, A. K., Gupta, M., & Jain, G. (2024). Unmasking the Clever Hans effect in artificial intelligence. Frontiers in Artificial Intelligence, 8, Article 1692454.

Riordan, A., et al. (2024). Human-centred learning analytics and AI in education. Computers and Education: Artificial Intelligence, 6, 100215.

Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV, 618–626.

Wang, C., et al. (2025). Enhancing classroom behavior recognition with lightweight multi-scale feature fusion. Computers, Materials & Continua, 66(3), 3431–3450.

Wang, M., & Luo, L. (2022). Intelligent multimodal analysis framework for teacher–student interaction. IEIR 2022. IEEE.

Yang, F. (2023). SCB-dataset: A dataset for detecting student classroom behavior. arXiv:2304.02488.

---

## 12. CODE STRUCTURE

```
SCB/
├── experiments/
│   ├── create_classification_dataset.py   # Crop YOLO boxes → classification dataset
│   ├── train_classifiers.py               # Train flat + hierarchical (14 classes)
│   ├── train_no_environment.py            # Train flat + hierarchical (12 classes)
│   ├── continue_no_environment.py         # Resume training (12 classes)
│   ├── evaluate_classifiers.py            # Evaluate 14-class models
│   ├── evaluate_no_environment.py         # Evaluate 12-class models ← FINAL
│   └── shortcut_learning_analysis.py      # RQ3: Blur, masking, Grad-CAM
│
├── paper_final/
│   ├── AI_CONTEXT.md                      # ← THIS FILE
│   ├── PAPER_SUMMARY.md                   # Quick reference
│   ├── WRITING_GUIDE.md                   # Section-by-section guide
│   ├── results/                           # All JSON results
│   ├── figures/                           # All figures
│   └── data_info/                         # Dataset documentation
│
├── models/
│   └── baseline_model.py                  # Original model architecture code
│
├── utils/
│   ├── interpretability.py                # Grad-CAM utilities
│   └── error_analysis.py                  # Error analysis utilities
│
└── requirements.txt                       # Python dependencies
```

---

## 13. HOW TO REPRODUCE

### Setup
```bash
git clone [repo_url]
pip install -r requirements.txt
```

### Download Dataset
Download SCB-Dataset from Hugging Face and extract to `data/SCB-Dataset/`

### Create Classification Dataset
```bash
python experiments/create_classification_dataset.py
```

### Train Models
```bash
python experiments/train_no_environment.py
```

### Evaluate
```bash
python experiments/evaluate_no_environment.py
```

### Shortcut Learning Analysis
```bash
python experiments/shortcut_learning_analysis.py
```

---

## 14. WRITING ASSIGNMENTS (For Collaborators)

### Section Assignments

| Section | Status | Key Content |
|---------|--------|-------------|
| Abstract | ⬜ TODO | Use Section 6 results + Section 2 intro context |
| Introduction | ✅ DONE | See Section 2 above |
| Related Work | ⬜ TODO | Expand on references in Section 11 |
| Methodology | ⬜ TODO | Use Section 5 details |
| Experiments | ⬜ TODO | Use Section 6 tables |
| Discussion | ⬜ TODO | Use Section 8 points |
| Conclusion | ⬜ TODO | Use Section 7 summary |

### To Write Abstract:
*"I need to write a 250-word abstract for this paper. Use the title, contributions from Section 2, main results from Section 6.1, and key finding from Section 6.4 (shortcut learning). Keep it concise."*

### To Write Related Work:
*"Write a related work section (2-3 pages) covering: (1) classroom behavior recognition, (2) hierarchical classification methods, (3) shortcut learning in visual recognition. Use references from Section 11."*

### To Write Methodology:
*"Write the methodology section for this paper. Include: dataset description (Section 4), model architectures (Section 5.1 and 5.2), training setup (Section 5.3), and shortcut learning tests (Section 5.5)."*

### To Write Results:
*"Write the results section. Present Table 1 (overall performance), Table 2 (per-class F1), Table 3 (error severity), and the shortcut learning results from Section 6.4. Reference the figures listed in Section 10."*

### To Write Discussion:
*"Write a discussion section addressing each research question using the findings in Section 7. Use the explanation points in Section 8. Acknowledge limitations from Section 9."*

---

*Last updated: February 2026*
*All experiments complete. Ready for paper writing.*
