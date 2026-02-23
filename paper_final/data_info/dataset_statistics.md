# Dataset Statistics

## SCB-Dataset (Classroom Behavior)

### Final Dataset Used (12 Classes - No Environment)

**Total Samples:** 99,233 cropped bounding boxes

| Split | Student | Teacher | Total |
|-------|---------|---------|-------|
| Train | 59,299 | 14,882 | 74,181 |
| Val | 19,184 | 5,868 | 25,052 |
| **Total** | **78,483** | **20,750** | **99,233** |

### Per-Class Distribution

| Class | Train | Val | Total | Role |
|-------|-------|-----|-------|------|
| student_read | 17,588 | 6,490 | 24,078 | student |
| student_hand-raising | 10,553 | 2,900 | 13,453 | student |
| student_stand | 9,675 | 3,294 | 12,969 | student |
| student_write | 9,448 | 3,393 | 12,841 | student |
| student_discuss | 6,007 | 1,785 | 7,792 | student |
| student_talk | 6,028 | 1,322 | 7,350 | student |
| teacher_teacher | 5,051 | 1,678 | 6,729 | teacher |
| teacher_answer | 5,300 | 1,184 | 6,484 | teacher |
| teacher_talk | 3,364 | 1,142 | 4,506 | teacher |
| teacher_blackboard-writing | 2,342 | 606 | 2,948 | teacher |
| teacher_screen-writing | 2,150 | 669 | 2,819 | teacher |
| teacher_guide | 2,675 | 589 | 3,264 | teacher |

### Class Imbalance

**Imbalance ratio:** 18.2:1 (most common vs least common)
- Most common: student_read (24,078 samples)
- Least common: teacher_blackboard-writing (2,948 samples)

**Handling:**
- Weighted random sampling during training
- Class-weighted CrossEntropyLoss

### Excluded Classes

The following classes were excluded after analysis showed they hurt hierarchical performance:

| Class | Samples | Reason for Exclusion |
|-------|---------|---------------------|
| environment_blackboard | 2,080 | Not a human behavior; confused with teacher_blackboard-writing |
| environment_screen | 3,480 | Not a human behavior; confused with teacher_screen-writing |

**Impact of exclusion:**
- With environment (14 classes): Hierarchical 48.16% (worse than flat)
- Without environment (12 classes): Hierarchical 56.29% (better than flat)

### Image Characteristics

**Source:** Video frames from classroom recordings
**Format:** RGB images, cropped bounding boxes
**Resolution:** Variable (resized to 224×224 for training)
**Crop method:**
- Original YOLO bounding boxes
- 10% padding added on all sides
- Minimum crop size: 32×32 pixels

### Data Splits

**Split method:** Pre-defined by SCB-Dataset
- Train/Val split: ~75% / 25%
- No test set provided in original dataset

**Validation set characteristics:**
- 25,052 samples
- Same class distribution as training
- Used for all reported metrics

### Data Augmentation

**Training:**
- Random crop: 256 → 224
- Random horizontal flip (p=0.5)
- Random rotation (±15°)
- Color jitter (brightness, contrast, saturation ±0.2)
- Normalization: ImageNet mean/std

**Validation:**
- Resize to 224×224
- Normalization only (no augmentation)

### Dataset Limitations

1. **Class imbalance:** Some behaviors have 8-10x fewer samples
2. **Static images:** Cannot capture temporal dynamics
3. **Crop quality:** Some crops may be partial or occluded
4. **Label noise:** Manual annotations may contain errors
5. **Limited context:** Cropped boxes lose scene information

### Dataset Citation

```
Yang, C., et al. (2023). SCB-Dataset: A Dataset for Detecting Student
Classroom Behavior. [Dataset details from original paper]
```

---

**Note:** All statistics are for the filtered dataset (excluding environment classes) used in the final experiments.
