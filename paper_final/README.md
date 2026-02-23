# Paper Final - Hierarchical Classification for Classroom Behavior Recognition

**All materials needed for writing the research paper.**

---

## 📁 Folder Structure

```
paper_final/
├── README.md                    ← You are here
├── PAPER_SUMMARY.md             ← Quick reference with all results ⭐
├── WRITING_GUIDE.md             ← Section-by-section writing guide ⭐
│
├── results/                     ← Experimental results
│   ├── no_environment_results.json
│   └── no_environment_eval/
│       └── evaluation_results.json
│
├── figures/                     ← Confusion matrices (use in paper)
│   ├── flat_confusion_matrix.png
│   └── hierarchical_confusion_matrix.png
│
├── models/                      ← Trained models
│   ├── flat_no_env_best.pt
│   └── hierarchical_no_env_best.pt
│
├── data_info/                   ← Dataset documentation
│   └── dataset_statistics.md
│
└── experiments_archive/         ← Old experiments (reference only)
    └── README.md
```

---

## 🚀 Start Here

### 1. Read `PAPER_SUMMARY.md` first
- Contains all key results
- Main finding: **56.29% vs 52.56% (+3.74%)**
- Tables and numbers ready to copy

### 2. Use `WRITING_GUIDE.md` while writing
- Section-by-section guide
- Suggested structure for each part
- Common phrases and citations
- Checklist of tables/figures

### 3. Reference `data_info/dataset_statistics.md`
- Dataset details
- Class distributions
- Preprocessing steps

---

## 📊 Main Results (Quick Reference)

| Model | Accuracy | F1-Score | Improvement |
|-------|----------|----------|-------------|
| Flat Classifier | 52.56% | 52.80% | - |
| **Hierarchical Classifier** | **56.29%** | **56.62%** | **+3.74%** |

**Dataset:** 99,233 cropped bounding boxes from SCB-Dataset
**Classes:** 12 human behaviors (6 student + 6 teacher)
**Key Finding:** Hierarchy works when properly scoped to human role-based behaviors

---

## 📝 Writing Workflow

1. **Abstract** → Use main result from PAPER_SUMMARY.md
2. **Introduction** → Already written (you have it)
3. **Related Work** → Cite papers from introduction
4. **Methodology** → Use architecture details from WRITING_GUIDE.md
5. **Experiments** → Copy tables from PAPER_SUMMARY.md
6. **Discussion** → Explain why hierarchy works (guide in WRITING_GUIDE.md)
7. **Conclusion** → Summarize contributions

**Estimated time:** 2-3 days for first draft

---

## 🖼️ Figures for Paper

### Ready to Use:
- `figures/flat_confusion_matrix.png` - Figure 1
- `figures/hierarchical_confusion_matrix.png` - Figure 2

### Need to Create (Optional):
- Architecture diagram (ResNet50 → Two heads)
- Grad-CAM visualizations (for shortcut learning analysis)

---

## 📊 Tables for Paper

All data ready in `PAPER_SUMMARY.md`:

1. **Table 1:** Overall Performance Comparison
2. **Table 2:** Per-Class F1 Scores (12 classes)
3. **Table 3:** Error Severity Analysis
4. **Table 4:** Dataset Statistics
5. **Table 5:** Hyperparameters
6. **Table 6:** Impact of Environment Classes
7. **Table 7:** Per-Role Accuracy

Just copy-paste and format for your paper template!

---

## 🔑 Key Numbers to Remember

- **Main result:** +3.74% accuracy improvement
- **Total samples:** 99,233
- **Training samples:** 74,181
- **Best per-class improvement:** student_read +9.6% F1
- **Error reduction:** 936 fewer errors (7.9%)
- **Classes:** 12 (6 student + 6 teacher)
- **Excluded:** 2 environment classes

---

## ✅ Checklist Before Submitting Paper

### Content
- [ ] Abstract (250 words)
- [ ] Introduction (your existing text)
- [ ] Related Work (3-4 pages)
- [ ] Methodology (3-4 pages)
- [ ] Experiments (3-4 pages)
- [ ] Discussion (2-3 pages)
- [ ] Conclusion (1 page)
- [ ] References

### Figures
- [ ] Figure 1: Flat confusion matrix
- [ ] Figure 2: Hierarchical confusion matrix
- [ ] (Optional) Figure 3: Architecture diagram
- [ ] (Optional) Figure 4: Grad-CAM visualization

### Tables
- [ ] Table 1: Overall performance
- [ ] Table 2: Per-class F1 scores
- [ ] Table 3: Error severity
- [ ] Table 4: Dataset statistics
- [ ] Table 5: Hyperparameters

### Reproducibility
- [ ] Code available (experiments/ folder)
- [ ] Model checkpoints available (models/ folder)
- [ ] Dataset details documented (data_info/)
- [ ] Training configuration specified

---

## 📚 References (Key Papers)

From your introduction - make sure to cite these:

1. **Classroom behavior:**
   - Chen et al. (2025) - Visual sensing framework
   - Riordan et al. (2024) - Learning analytics survey

2. **Deep learning methods:**
   - Deshpande & Deshpande (2023) - Transfer learning
   - Wang et al. (2025) - Multi-scale fusion

3. **Hierarchical classification:**
   - Chao et al. (2015) - HICO benchmark
   - Li et al. (2022) - Human-object interaction

4. **Shortcut learning:**
   - Gong & Luo (2025) - Video action recognition survey
   - Pathak et al. (2024) - Clever Hans effect

---

## 💡 Tips for Writing

### Do:
- ✅ Use concrete numbers (56.29%, +3.74%, etc.)
- ✅ Refer to figures/tables in text
- ✅ Explain WHY hierarchy works (role-specific patterns)
- ✅ Acknowledge limitations (static images, class imbalance)
- ✅ Compare to baseline fairly (same architecture)

### Don't:
- ❌ Oversell results (56% is not "state-of-the-art")
- ❌ Ignore environment class finding (it's important!)
- ❌ Forget to explain why you excluded environment
- ❌ Leave out error analysis (RQ2 is about error severity)

---

## 🎯 Main Contribution

**Your paper's unique contribution:**

> "This is the first work to systematically apply hierarchical classification to classroom behavior recognition, demonstrating that role-action hierarchies improve accuracy when properly scoped to human behaviors."

**Novel findings:**
1. Hierarchy improves accuracy (+3.74%) for human behaviors
2. Including non-human classes (environment) hurts hierarchy
3. Semantic alignment matters: hierarchy must match data structure

---

## 📞 Need Help?

**For specific sections:**
- Abstract → See WRITING_GUIDE.md, Section 1
- Methodology → See WRITING_GUIDE.md, Section 4
- Results → See PAPER_SUMMARY.md

**For numbers:**
- All results → PAPER_SUMMARY.md
- Dataset stats → data_info/dataset_statistics.md
- Raw JSON → results/no_environment_eval/evaluation_results.json

**For figures:**
- Confusion matrices → figures/
- Need new figures → Ask for help with visualization

---

## 🎓 Publication Target

**Suitable for:**
- Computer Vision conferences (CVPR, ICCV, ECCV - workshop track)
- Educational Technology journals
- AI in Education conferences
- Pattern Recognition journals

**Paper length:** 8-10 pages (excluding references)

---

**Last Updated:** February 2026

**Status:** ✅ Ready for writing. All experiments complete.

**Next Step:** Start writing the methodology section using WRITING_GUIDE.md!

---

Good luck with your paper! 🎉
