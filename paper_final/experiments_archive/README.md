# Archived Experiments

These are earlier experiments that were exploratory or didn't make it into the final paper.

## Files in this folder

### 1. `classification_results.json`
**Experiment:** First attempt with all 14 classes (including environment)
**Results:**
- Flat: 50.07%
- Hierarchical: 48.16% (WORSE than flat)

**Outcome:** Discovered that including environment classes hurts hierarchical performance.

---

### 2. `cascade_results.json`
**Experiment:** Cascade hierarchy (role classifier → action classifiers)
**Approach:** Train 4 separate models:
- 1 role classifier (student/teacher/environment)
- 3 action classifiers (one per role)

**Results:**
- Role classifier: 68.98%
- Overall cascade: 49.12%

**Outcome:** Didn't improve over simpler multi-task hierarchy. Cascade errors compound.

---

### 3. `paper_replica_results.json`
**Experiment:** Replicating original SCB paper using YOLO detection
**Goal:** Validate our setup against published results

**Results:**
- Student (SCB5_A): 69.6% (target: 69.9%) ✅
- Environment (SCB5_B): 98.8% (target: 98.7%) ✅
- Teacher: 64.0% (target: 86.0%) ❌

**Outcome:** Mostly validated setup. Teacher underperformance needs investigation.

---

### 4. `paper_hierarchy_results.json`
**Experiment:** YOLO-based hierarchy (role detection → behavior detection)
**Approach:** Two-stage YOLO cascade

**Results:**
- Stage 1 role detection: 18.8% (FAILED)
- Stage 2 behaviors: Variable

**Outcome:** YOLO can't do image-level classification (role). This led us to switch to classification approach.

---

### 5. `phase2_fair_results.json`
**Experiment:** Fair comparison with same classes as paper
**Goal:** Ensure Phase 1 vs Phase 2 used identical classes

**Results:**
- Student: 69.4%
- Teacher: 62.7%
- Environment: 99.1%

**Outcome:** Confirmed results are comparable.

---

### 6. `hierarchy_test_results.json`
**Experiment:** Quick test of flat vs specialized vs classifier
**Goal:** Rapid comparison of different approaches

**Results:**
- Flat 9-class: 26.3%
- Specialized: 77.5%
- Classifier: 50.2%

**Outcome:** Quick proof-of-concept. Not production quality (only 50 epochs).

---

## Why these aren't in the final paper

1. **Exploratory:** Most were exploratory experiments to understand the problem
2. **Wrong approach:** Some used YOLO detection instead of classification
3. **Superseded:** Final experiments (12-class, no environment) are better
4. **Incomplete:** Some didn't run long enough or had configuration issues

## What was learned

### Key insights from archived experiments:
1. **Environment classes hurt hierarchy** → Exclude them
2. **YOLO-based hierarchy fails** → Use classification instead
3. **Cascade doesn't help** → Multi-task simpler and better
4. **Our setup works** → Paper replica validated approach

---

## Final Approach (Used in Paper)

Based on lessons from these experiments:
- **Dataset:** 12 classes (6 student + 6 teacher), no environment
- **Method:** Classification (not detection)
- **Architecture:** Multi-task two-head hierarchy (not cascade)
- **Training:** 150 epochs, early stopping, class-weighted loss

**Results:** See `../PAPER_SUMMARY.md`

---

These files are kept for reference but are not needed for the final paper.
