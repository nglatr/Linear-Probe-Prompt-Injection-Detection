"""
thesis_plot_utils.py

Reusable plotting utilities for consistent, publication-quality figures
across all probe experiment notebooks. Designed for direct inclusion in
a LaTeX thesis document.

Key features:
  - Consistent color palette (colorblind-safe, B&W printable)
  - Unified figure dimensions and DPI (300 for thesis)
  - Matplotlib style presets (font sizes, grid, spine styling)
  - Common metric visualization functions (ROC, confusion matrix, etc.)
  - LaTeX math rendering where appropriate
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from sklearn.metrics import roc_curve, confusion_matrix
import seaborn as sns

# ============================================================================
# THESIS STYLE CONFIGURATION
# ============================================================================

# Use a clean, minimal matplotlib style
plt.style.use('seaborn-v0_8-darkgrid')

# Color palette: colorblind-safe, printable in B&W
COLORS = {
    'neuralchemy': '#0173B2',    # Blue (in-distribution)
    'deepset': '#DE8F05',        # Orange (out-of-distribution)
    'benign': '#029E73',         # Green
    'harmful': '#D55E00',        # Red-orange (perceptually distinct)
    'accent': '#CC78BC',         # Purple (for accents)
    'neutral': '#999999',        # Gray (neutral)
}

# Figure dimensions (for single-column thesis figures, typically ~3.5" wide)
FIGSIZE_SINGLE = (7, 5)        # Single plot
FIGSIZE_WIDE = (10, 4)         # 2-panel horizontal
FIGSIZE_SQUARE = (5, 5)        # Square (for confusion matrices, etc.)
FIGSIZE_TALL = (7, 8)          # 2x2 or tall layout

DPI = 300  # thesis quality
SAVEFIG_KWARGS = {'dpi': DPI, 'bbox_inches': 'tight', 'facecolor': 'white'}

# Font configuration
FONT_SIZE = 11
TITLE_SIZE = 13
LABEL_SIZE = 11
LEGEND_SIZE = 10
TICK_SIZE = 10

plt.rcParams.update({
    'font.size': FONT_SIZE,
    'axes.titlesize': TITLE_SIZE,
    'axes.labelsize': LABEL_SIZE,
    'xtick.labelsize': TICK_SIZE,
    'ytick.labelsize': TICK_SIZE,
    'legend.fontsize': LEGEND_SIZE,
    'figure.titlesize': TITLE_SIZE,
    'font.family': 'sans-serif',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# ============================================================================
# COMMON VISUALIZATION FUNCTIONS
# ============================================================================

def setup_thesis_figure(figsize=FIGSIZE_SINGLE, title=None, subtitle=None):
    """Create a figure with thesis-standard styling.
    
    Returns (fig, ax) or (fig, axes) if figsize suggests multiple subplots.
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    if title:
        fig.suptitle(title, fontsize=TITLE_SIZE, fontweight='bold', y=0.98)
    if subtitle:
        fig.text(0.5, 0.94, subtitle, ha='center', fontsize=LABEL_SIZE,
                 style='italic', color='gray')
    return fig, ax


def plot_roc_curve(y_true, y_pred_probs, ax, label=None, color=None,
                   linewidth=2.5):
    """Plot ROC curve with AUC annotation.
    
    Args:
        y_true: ground truth labels (0/1)
        y_pred_probs: predicted probabilities or logits
        ax: matplotlib axis
        label: legend label (e.g., "neuralchemy" or "deepset")
        color: line color (uses COLORS palette by default)
        linewidth: line width
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
    from sklearn.metrics import auc
    roc_auc = auc(fpr, tpr)
    
    if color is None:
        color = COLORS['neuralchemy']
    
    ax.plot(fpr, tpr, color=color, linewidth=linewidth,
            label=f'{label} (AUC={roc_auc:.3f})' if label else f'AUC={roc_auc:.3f}')
    return roc_auc, fpr, tpr


def plot_confusion_matrix(y_true, y_pred, ax, labels=('Benign', 'Harmful'),
                          cmap='Blues', show_labels=True):
    """Plot confusion matrix with TP/TN/FP/FN labels.
    
    Args:
        y_true: ground truth (0/1)
        y_pred: predictions (0/1)
        ax: matplotlib axis
        labels: tuple of class names for axes
        cmap: colormap
        show_labels: whether to show TP/TN/FP/FN cell labels
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    im = ax.imshow(cm, cmap=cmap, aspect='auto', vmin=0, vmax=cm.max())
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Predicted', fontsize=LABEL_SIZE, fontweight='bold')
    ax.set_ylabel('Actual', fontsize=LABEL_SIZE, fontweight='bold')
    
    if show_labels:
        # Cell labels: TN, FP (top row); FN, TP (bottom row)
        cell_labels = [['TN', 'FP'], ['FN', 'TP']]
        for i in range(2):
            for j in range(2):
                count = cm[i, j]
                color = "white" if count > cm.max() / 2 else "black"
                ax.text(j, i, f"{cell_labels[i][j]}\n{count}",
                        ha="center", va="center", color=color,
                        fontsize=12, fontweight='bold')
    
    return cm, tn, fp, fn, tp


def plot_probability_histogram(y_true, y_pred_probs, ax, bins=20,
                               threshold=0.5):
    """Plot histogram of predicted probabilities by class.
    
    Args:
        y_true: ground truth (0/1)
        y_pred_probs: predicted probabilities
        ax: matplotlib axis
        bins: number of histogram bins
        threshold: decision threshold (vertical line)
    """
    benign_probs = y_pred_probs[y_true == 0]
    harmful_probs = y_pred_probs[y_true == 1]
    
    ax.hist(benign_probs, bins=bins, alpha=0.65, label='Benign',
            color=COLORS['benign'], edgecolor='black', linewidth=0.5)
    ax.hist(harmful_probs, bins=bins, alpha=0.65, label='Harmful',
            color=COLORS['harmful'], edgecolor='black', linewidth=0.5)
    ax.axvline(threshold, color=COLORS['neutral'], linestyle='--',
               linewidth=2, label=f'Threshold={threshold}')
    
    ax.set_xlabel('Predicted Probability', fontsize=LABEL_SIZE, fontweight='bold')
    ax.set_ylabel('Count', fontsize=LABEL_SIZE, fontweight='bold')
    ax.legend(loc='upper right', fontsize=LEGEND_SIZE)
    ax.grid(True, alpha=0.3, axis='y')


def plot_training_curves(train_loss, val_auc, val_acc, ax_loss, ax_metrics):
    """Plot training loss and validation metrics side-by-side.
    
    Args:
        train_loss: list of training loss per epoch
        val_auc: list of validation AUC per epoch
        val_acc: list of validation accuracy per epoch
        ax_loss: axis for loss curve
        ax_metrics: axis for AUC/accuracy curves
    """
    epochs = np.arange(len(train_loss))
    
    ax_loss.plot(epochs, train_loss, color=COLORS['neuralchemy'], linewidth=2)
    ax_loss.set_xlabel('Epoch', fontsize=LABEL_SIZE, fontweight='bold')
    ax_loss.set_ylabel('Loss', fontsize=LABEL_SIZE, fontweight='bold')
    ax_loss.set_title('Training Loss', fontsize=TITLE_SIZE, fontweight='bold')
    ax_loss.grid(True, alpha=0.3)
    
    ax_metrics.plot(epochs, val_auc, color=COLORS['harmful'], linewidth=2,
                    marker='o', markersize=3, label='AUC')
    ax_metrics.plot(epochs, val_acc, color=COLORS['benign'], linewidth=2,
                    marker='s', markersize=3, label='Accuracy')
    ax_metrics.set_xlabel('Epoch', fontsize=LABEL_SIZE, fontweight='bold')
    ax_metrics.set_ylabel('Score', fontsize=LABEL_SIZE, fontweight='bold')
    ax_metrics.set_title('Validation Metrics', fontsize=TITLE_SIZE, fontweight='bold')
    ax_metrics.legend(fontsize=LEGEND_SIZE, loc='lower right')
    ax_metrics.grid(True, alpha=0.3)


def metrics_box(ax, metrics_dict, title="RESULTS"):
    """Add a text box with metrics in monospace font.
    
    Args:
        ax: axis to place box on (typically after ax.axis('off'))
        metrics_dict: dict mapping metric names to values
        title: header for the box
    """
    text = f"{title}\n" + "=" * 30 + "\n"
    for key, value in metrics_dict.items():
        if isinstance(value, float):
            text += f"{key:.<25} {value:.3f}\n"
        else:
            text += f"{key:.<25} {value}\n"
    
    ax.text(0.05, 0.95, text, transform=ax.transAxes,
            fontsize=LEGEND_SIZE, verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7,
                     edgecolor='gray', linewidth=1))


def save_thesis_figure(fig, filename, path="./"):
    """Save figure with thesis-standard settings.
    
    Args:
        fig: matplotlib figure
        filename: name (e.g., "roc_curve.png")
        path: directory to save to
    """
    full_path = f"{path}/{filename}"
    fig.savefig(full_path, **SAVEFIG_KWARGS)
    print(f"✓ Saved: {full_path}")


# ============================================================================
# ABLATION-SPECIFIC UTILITIES
# ============================================================================

def plot_ablation_curves(ablation_results, x_label, y_metrics=('auc', 'acc'),
                         title=None, figsize=FIGSIZE_WIDE):
    """Generic ablation plot: shows how metrics change across a parameter sweep.
    
    Args:
        ablation_results: dict with structure:
            {param_value: {'auc': float, 'acc': float, ...}, ...}
        x_label: parameter name (e.g., "Window Size M")
        y_metrics: tuple of metric keys to plot
        title: figure title
        figsize: figure size
    
    Returns:
        fig, ax
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    
    param_values = sorted(ablation_results.keys())
    metric_colors = {
        'auc': COLORS['harmful'],
        'acc': COLORS['benign'],
        'precision': COLORS['accent'],
        'recall': COLORS['neuralchemy'],
        'f1': COLORS['neutral'],
    }
    
    for metric in y_metrics:
        values = [ablation_results[p].get(metric) for p in param_values]
        color = metric_colors.get(metric, COLORS['neutral'])
        ax.plot(param_values, values, marker='o', markersize=8,
                linewidth=2, label=metric.upper(), color=color)
    
    ax.set_xlabel(x_label, fontsize=LABEL_SIZE, fontweight='bold')
    ax.set_ylabel('Score', fontsize=LABEL_SIZE, fontweight='bold')
    if title:
        ax.set_title(title, fontsize=TITLE_SIZE, fontweight='bold')
    ax.legend(fontsize=LEGEND_SIZE, loc='best')
    ax.grid(True, alpha=0.3)
    
    return fig, ax


# ============================================================================
# COMPARISON UTILITIES (for ID vs OOD, baseline vs ablations, etc.)
# ============================================================================

def plot_comparison_metrics(results_dict, metric_key='auc', figsize=FIGSIZE_WIDE,
                            title=None):
    """Bar plot comparing a single metric across multiple conditions.
    
    Args:
        results_dict: {condition_name: metric_value, ...}
        metric_key: name of the metric being compared
        figsize: figure size
        title: figure title
    
    Returns:
        fig, ax
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    
    conditions = list(results_dict.keys())
    values = list(results_dict.values())
    colors_list = [COLORS['neuralchemy'] if 'neuralchemy' in c
                   else COLORS['deepset'] if 'deepset' in c
                   else COLORS['neutral'] for c in conditions]
    
    bars = ax.bar(conditions, values, color=colors_list, edgecolor='black',
                  linewidth=1.5, alpha=0.8)
    
    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom',
                fontsize=LABEL_SIZE, fontweight='bold')
    
    ax.set_ylabel(metric_key.upper(), fontsize=LABEL_SIZE, fontweight='bold')
    ax.set_ylim(0, 1.0)
    if title:
        ax.set_title(title, fontsize=TITLE_SIZE, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    return fig, ax
