import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd


class ErrorSeverityAnalyzer:
    """
    Analyze error severity based on hierarchy

    As recommended by professor:
    - Low Severity: Same role, wrong action
    - Medium Severity: Wrong role, same action
    - High Severity: Wrong role, wrong action
    """
    def __init__(self, hierarchy_map, role_to_idx, action_to_idx,
                 idx_to_class, idx_to_role, idx_to_action):
        """
        Args:
            hierarchy_map: Dict mapping class_idx to (role_idx, action_idx)
            role_to_idx: Dict mapping role names to indices
            action_to_idx: Dict mapping action names to indices
            idx_to_class: Dict mapping indices to class names
            idx_to_role: Dict mapping indices to role names
            idx_to_action: Dict mapping indices to action names
        """
        self.hierarchy_map = hierarchy_map
        self.role_to_idx = role_to_idx
        self.action_to_idx = action_to_idx
        self.idx_to_class = idx_to_class
        self.idx_to_role = idx_to_role
        self.idx_to_action = idx_to_action

    def classify_error(self, true_idx, pred_idx):
        """
        Classify error into severity level

        Returns:
            'correct', 'low', 'medium', 'high'
        """
        if true_idx == pred_idx:
            return 'correct'

        true_role, true_action = self.hierarchy_map[true_idx]
        pred_role, pred_action = self.hierarchy_map[pred_idx]

        if true_role == pred_role and true_action != pred_action:
            return 'low'  # Same role, wrong action
        elif true_role != pred_role and true_action == pred_action:
            return 'medium'  # Wrong role, same action
        else:
            return 'high'  # Wrong role, wrong action

    def analyze_predictions(self, y_true, y_pred):
        """
        Analyze predictions and categorize errors by severity

        Args:
            y_true: True labels (numpy array)
            y_pred: Predicted labels (numpy array)

        Returns:
            severity_stats: Dict with error statistics
        """
        severity_counts = {'correct': 0, 'low': 0, 'medium': 0, 'high': 0}
        severity_examples = {'low': [], 'medium': [], 'high': []}

        for true_idx, pred_idx in zip(y_true, y_pred):
            severity = self.classify_error(true_idx, pred_idx)
            severity_counts[severity] += 1

            if severity != 'correct' and len(severity_examples[severity]) < 10:
                severity_examples[severity].append({
                    'true_class': self.idx_to_class[true_idx],
                    'pred_class': self.idx_to_class[pred_idx],
                    'true_role': self.idx_to_role[self.hierarchy_map[true_idx][0]],
                    'pred_role': self.idx_to_role[self.hierarchy_map[pred_idx][0]],
                    'true_action': self.idx_to_action[self.hierarchy_map[true_idx][1]],
                    'pred_action': self.idx_to_action[self.hierarchy_map[pred_idx][1]]
                })

        total = len(y_true)
        total_errors = total - severity_counts['correct']

        severity_stats = {
            'counts': severity_counts,
            'percentages': {
                'correct': 100.0 * severity_counts['correct'] / total,
                'low': 100.0 * severity_counts['low'] / total_errors if total_errors > 0 else 0,
                'medium': 100.0 * severity_counts['medium'] / total_errors if total_errors > 0 else 0,
                'high': 100.0 * severity_counts['high'] / total_errors if total_errors > 0 else 0,
            },
            'examples': severity_examples,
            'total_errors': total_errors,
            'accuracy': 100.0 * severity_counts['correct'] / total
        }

        return severity_stats

    def print_severity_report(self, severity_stats):
        """Print formatted severity analysis report"""
        print("\n" + "="*70)
        print("ERROR SEVERITY ANALYSIS REPORT")
        print("="*70)

        print(f"\nOverall Accuracy: {severity_stats['accuracy']:.2f}%")
        print(f"Total Errors: {severity_stats['total_errors']}")

        print("\n" + "-"*70)
        print("Error Distribution by Severity:")
        print("-"*70)

        for severity in ['low', 'medium', 'high']:
            count = severity_stats['counts'][severity]
            pct = severity_stats['percentages'][severity]
            print(f"{severity.upper():8s}: {count:5d} errors ({pct:5.2f}% of all errors)")

        # Print examples for each severity
        for severity in ['low', 'medium', 'high']:
            examples = severity_stats['examples'][severity]
            if examples:
                print(f"\n{severity.upper()} Severity Examples:")
                print("-"*70)
                for i, ex in enumerate(examples[:5], 1):
                    print(f"{i}. True: {ex['true_class']:25s} | Pred: {ex['pred_class']}")
                    print(f"   Role: {ex['true_role']:10s} -> {ex['pred_role']:10s} | "
                          f"Action: {ex['true_action']:10s} -> {ex['pred_action']}")

        print("="*70 + "\n")

    def plot_severity_distribution(self, severity_stats, save_path=None):
        """Plot severity distribution"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Pie chart
        sizes = [severity_stats['counts'][s] for s in ['low', 'medium', 'high']]
        labels = ['Low\n(Same role, wrong action)',
                 'Medium\n(Wrong role, same action)',
                 'High\n(Wrong role, wrong action)']
        colors = ['#90EE90', '#FFD700', '#FF6B6B']

        ax1.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
        ax1.set_title('Error Distribution by Severity')

        # Bar chart
        severities = ['Low', 'Medium', 'High']
        counts = [severity_stats['counts'][s.lower()] for s in severities]

        bars = ax2.bar(severities, counts, color=colors)
        ax2.set_ylabel('Number of Errors')
        ax2.set_title('Error Counts by Severity Level')
        ax2.grid(axis='y', alpha=0.3)

        # Add count labels on bars
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Severity distribution plot saved to {save_path}")

        return fig


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None, normalize=False):
    """
    Plot confusion matrix

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: Path to save figure
        normalize: Whether to normalize the confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd',
                cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix' + (' (Normalized)' if normalize else ''))
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")

    return plt.gcf()


def generate_classification_report(y_true, y_pred, class_names, save_path=None):
    """
    Generate and save classification report

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: Path to save report
    """
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)

    print("\n" + "="*70)
    print("CLASSIFICATION REPORT")
    print("="*70)
    print(report)
    print("="*70 + "\n")

    if save_path:
        with open(save_path, 'w') as f:
            f.write(report)
        print(f"Classification report saved to {save_path}")

    return report


def compare_models_severity(flat_stats, hierarchical_stats, save_path=None):
    """
    Compare severity distribution between flat and hierarchical models

    Args:
        flat_stats: Severity stats from flat model
        hierarchical_stats: Severity stats from hierarchical model
        save_path: Path to save figure
    """
    severities = ['Low', 'Medium', 'High']
    flat_counts = [flat_stats['counts'][s.lower()] for s in severities]
    hier_counts = [hierarchical_stats['counts'][s.lower()] for s in severities]

    x = np.arange(len(severities))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, flat_counts, width, label='Flat Model', color='#FF6B6B', alpha=0.8)
    bars2 = ax.bar(x + width/2, hier_counts, width, label='Hierarchical Model', color='#4ECDC4', alpha=0.8)

    ax.set_ylabel('Number of Errors')
    ax.set_title('Error Severity Comparison: Flat vs Hierarchical Models')
    ax.set_xticks(x)
    ax.set_xticklabels(severities)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison plot saved to {save_path}")

    return fig
