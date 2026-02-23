# Hierarchical Classification for Classroom Behavior Recognition

Research project investigating whether hierarchical classification improves robustness and reduces shortcut learning in classroom behavior recognition compared to flat classification.

## Research Questions

**RQ1:** Does hierarchical classification improve robustness and semantic consistency in classroom behavior recognition compared to flat classification?

**RQ2:** How does hierarchical modeling affect the severity and semantic distance of classification errors?

**RQ3:** Does hierarchical supervision reduce reliance on spurious visual cues such as background, layout, or role-correlated artifacts?

## Project Structure

```
SCB/
├── data/                          # Dataset directory
│   ├── raw/                       # Raw downloaded data
│   └── processed/                 # Processed data ready for training
├── models/                        # Saved model checkpoints
│   ├── baseline_model.py         # Model architectures
│   ├── flat_best.pth             # Best flat model
│   └── hierarchical_best.pth     # Best hierarchical model
├── utils/                         # Utility modules
│   ├── dataset.py                # Dataset and data loaders
│   ├── error_analysis.py         # Error severity analysis
│   ├── interpretability.py       # Grad-CAM, shortcut learning tests
│   └── helpers.py                # Helper functions
├── results/                       # Evaluation results
├── logs/                         # TensorBoard logs
├── config.py                     # Configuration settings
├── train.py                      # Training script
├── evaluate.py                   # Evaluation script
└── run_experiment.py             # Complete experimental pipeline
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

The dataset will be downloaded automatically when you run the training script, or you can download it manually:

```bash
python download_yolo_dataset.py
```

### 3. Run Complete Experiment

This runs both flat and hierarchical models, evaluates them, and generates a comparison report:

```bash
python run_experiment.py
```

### 4. Or Train Individual Models

#### Train Flat Baseline Model
```bash
python train.py --model flat --backbone resnet50 --epochs 50 --batch_size 32
```

#### Train Hierarchical Model
```bash
python train.py --model hierarchical --backbone resnet50 --epochs 50 --batch_size 32
```

### 5. Evaluate Models

#### Evaluate Flat Model
```bash
python evaluate.py --model flat --checkpoint ./models/flat_best.pth --output_dir ./results/flat --run_interpretability
```

#### Evaluate Hierarchical Model
```bash
python evaluate.py --model hierarchical --checkpoint ./models/hierarchical_best.pth --output_dir ./results/hierarchical --run_interpretability
```

## Features

### Hierarchical Classification Architecture

- **Two-Head Multi-Task Design**: Separate heads for role (student/teacher) and action (writing, lecturing, etc.)
- **Joint Loss Function**: L = α·L_role + β·L_action
- **Shared Backbone**: ResNet50 (or EfficientNet, ViT)

### Error Severity Analysis

Automatic classification of errors into three categories:

- **Low Severity**: Same role, wrong action (e.g., student_writing → student_reading)
- **Medium Severity**: Wrong role, same action (e.g., student_writing → teacher_writing)
- **High Severity**: Wrong role, wrong action (e.g., student_writing → teacher_cleaning)

### Shortcut Learning Analysis

#### Background Sensitivity Test
- Blurs background to test foreground vs. background reliance
- Measures performance degradation
- Lower degradation = more robust model

#### Counterfactual Cropping Test
- Masks different regions (blackboard, desk, center)
- Analyzes attention distribution changes

#### Grad-CAM Visualization
- Visualizes what the model focuses on
- Compares attention between flat and hierarchical models

## Dataset

**SCB-Dataset5** (Student Classroom Behavior Dataset)
- 7,428 images with 106,830 labels
- 20 behavior classes
- Includes both student and teacher behaviors
- Source: [Hugging Face](https://huggingface.co/datasets/wintonYF/SCB-Dataset)

### Classes
hand-raising, read, write, bow head, turn head, talk, guide, board writing, stand, answer, stage interaction, discuss, clap, yawn, screen, blackboard, teacher, leaning on the desk, using the phone, using the computer

## Configuration

Edit [config.py](config.py) to modify:
- Image size, batch size, learning rate
- Model backbone (resnet50, efficientnet_b0, vit_base)
- Training epochs and optimization settings
- Hierarchical loss weights (α, β)

## Results and Analysis

After running experiments, you'll get:

1. **Training Metrics**
   - Loss and accuracy curves (TensorBoard)
   - Learning rate schedules

2. **Classification Performance**
   - Confusion matrices
   - Per-class precision, recall, F1-score
   - Overall accuracy

3. **Error Severity Analysis**
   - Error distribution by severity level
   - Example errors for each category
   - Comparison between models

4. **Interpretability Analysis**
   - Grad-CAM visualizations
   - Background sensitivity scores
   - Cropping robustness tests

5. **Comparison Report**
   - Side-by-side model comparison
   - Key insights and findings
   - Publication-ready statistics

## Citation

If this dataset or code helps your research, please cite:

```bibtex
@article{yang2023scb,
  title={SCB-dataset: A dataset for detecting student classroom behavior},
  author={Yang, Fan},
  journal={arXiv preprint arXiv:2304.02488},
  year={2023}
}
```

## Contact

For questions about this research project, contact:
Shawon
[Your Department / Program]
[University Name]
