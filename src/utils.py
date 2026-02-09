"""
Utility functions for the multi-organ prediction system
"""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt
import seaborn as sns


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> Dict:
    """
    Compute comprehensive metrics
    
    Args:
        y_true: Ground truth labels [num_samples, num_organs]
        y_pred: Predicted probabilities [num_samples, num_organs]
        threshold: Classification threshold
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    num_organs = y_true.shape[1]
    
    for i in range(num_organs):
        # AUROC and AUPRC
        try:
            auroc = roc_auc_score(y_true[:, i], y_pred[:, i])
            auprc = average_precision_score(y_true[:, i], y_pred[:, i])
        except:
            auroc, auprc = None, None
        
        # Binary predictions
        y_pred_binary = (y_pred[:, i] > threshold).astype(int)
        
        # Confusion matrix elements
        tp = np.sum((y_true[:, i] == 1) & (y_pred_binary == 1))
        tn = np.sum((y_true[:, i] == 0) & (y_pred_binary == 0))
        fp = np.sum((y_true[:, i] == 0) & (y_pred_binary == 1))
        fn = np.sum((y_true[:, i] == 1) & (y_pred_binary == 0))
        
        # Calculate metrics
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
        
        metrics[f'organ_{i}'] = {
            'auroc': auroc,
            'auprc': auprc,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'precision': precision,
            'f1': f1
        }
    
    return metrics


def calculate_early_warning_time(
    predictions: np.ndarray,
    labels: np.ndarray,
    timestamps: np.ndarray,
    threshold: float = 0.5
) -> Dict:
    """
    Calculate early warning time - how many hours before deterioration the model predicted
    
    Args:
        predictions: Model predictions over time [num_samples, seq_len, num_organs]
        labels: True labels over time [num_samples, seq_len, num_organs]
        timestamps: Timestamps for each prediction [num_samples, seq_len]
        threshold: Prediction threshold
        
    Returns:
        Dictionary with early warning statistics
    """
    
    early_warning_times = []
    
    for sample_idx in range(len(predictions)):
        for organ_idx in range(predictions.shape[-1]):
            # Find first deterioration
            deterioration_indices = np.where(labels[sample_idx, :, organ_idx] == 1)[0]
            
            if len(deterioration_indices) == 0:
                continue
            
            first_deterioration = deterioration_indices[0]
            
            # Find first positive prediction before deterioration
            prediction_indices = np.where(
                predictions[sample_idx, :first_deterioration, organ_idx] > threshold
            )[0]
            
            if len(prediction_indices) > 0:
                first_prediction = prediction_indices[0]
                warning_time = timestamps[sample_idx, first_deterioration] - timestamps[sample_idx, first_prediction]
                early_warning_times.append(warning_time)
    
    if early_warning_times:
        return {
            'mean_warning_time': np.mean(early_warning_times),
            'median_warning_time': np.median(early_warning_times),
            'std_warning_time': np.std(early_warning_times),
            'num_early_warnings': len(early_warning_times)
        }
    else:
        return {
            'mean_warning_time': 0,
            'median_warning_time': 0,
            'std_warning_time': 0,
            'num_early_warnings': 0
        }


def plot_feature_importance(
    feature_names: List[str],
    importance_scores: np.ndarray,
    organ_name: str,
    save_path: str = None,
    top_k: int = 20
):
    """
    Plot feature importance from SHAP or other methods
    
    Args:
        feature_names: List of feature names
        importance_scores: Importance scores [num_features]
        organ_name: Name of organ system
        save_path: Path to save figure
        top_k: Number of top features to show
    """
    
    # Get top k features
    top_indices = np.argsort(np.abs(importance_scores))[-top_k:]
    top_features = [feature_names[i] for i in top_indices]
    top_scores = importance_scores[top_indices]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['red' if score < 0 else 'blue' for score in top_scores]
    ax.barh(range(top_k), top_scores, color=colors, alpha=0.7)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels(top_features)
    ax.set_xlabel('Importance Score')
    ax.set_title(f'Top {top_k} Features for {organ_name} Prediction')
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def visualize_attention_weights(
    attention_weights: torch.Tensor,
    time_points: List[str],
    save_path: str = None
):
    """
    Visualize attention weights over time
    
    Args:
        attention_weights: Attention weights [num_heads, seq_len, seq_len]
        time_points: List of time point labels
        save_path: Path to save figure
    """
    
    # Average over heads
    avg_attention = attention_weights.mean(dim=0).cpu().numpy()
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    
    sns.heatmap(
        avg_attention,
        xticklabels=time_points,
        yticklabels=time_points,
        cmap='YlOrRd',
        ax=ax,
        cbar_kws={'label': 'Attention Weight'}
    )
    
    ax.set_xlabel('Key Position (Time)')
    ax.set_ylabel('Query Position (Time)')
    ax.set_title('Temporal Attention Weights')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def compute_calibration_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute calibration curve to assess prediction reliability
    
    Args:
        y_true: True labels [num_samples]
        y_pred: Predicted probabilities [num_samples]
        n_bins: Number of bins
        
    Returns:
        mean_predicted_value: Mean predicted probability in each bin
        fraction_of_positives: Actual positive fraction in each bin
    """
    
    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_pred, bins) - 1
    
    mean_predicted_value = np.zeros(n_bins)
    fraction_of_positives = np.zeros(n_bins)
    
    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() > 0:
            mean_predicted_value[i] = y_pred[mask].mean()
            fraction_of_positives[i] = y_true[mask].mean()
    
    return mean_predicted_value, fraction_of_positives


def plot_calibration_curves(
    predictions: Dict,
    labels: np.ndarray,
    organ_names: List[str],
    save_path: str = None
):
    """
    Plot calibration curves for all organs
    
    Args:
        predictions: Dictionary of predictions per organ
        labels: True labels [num_samples, num_organs]
        organ_names: List of organ names
        save_path: Path to save figure
    """
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    for i, organ in enumerate(organ_names):
        y_true = labels[:, i]
        y_pred = predictions[organ]
        
        mean_pred, frac_pos = compute_calibration_curve(y_true, y_pred)
        
        axes[i].plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
        axes[i].plot(mean_pred, frac_pos, 'o-', label='Model')
        axes[i].set_xlabel('Mean Predicted Probability')
        axes[i].set_ylabel('Fraction of Positives')
        axes[i].set_title(f'{organ.capitalize()} Calibration')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    
    axes[-1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def create_baseline_scores(data: np.ndarray, method: str = 'sofa') -> np.ndarray:
    """
    Create baseline early warning scores (SOFA, APACHE II) for comparison
    
    This is a simplified implementation - in practice, use actual clinical scores
    
    Args:
        data: Clinical data [num_samples, seq_len, num_features]
        method: 'sofa' or 'apache'
        
    Returns:
        Baseline scores [num_samples, num_organs]
    """
    
    # Placeholder implementation
    # In practice, this would calculate actual SOFA or APACHE II scores
    # based on the clinical criteria
    
    num_samples = data.shape[0]
    baseline_scores = np.random.rand(num_samples, 5)  # Random for demonstration
    
    return baseline_scores


def save_predictions(
    predictions: Dict,
    labels: np.ndarray,
    metadata: List[dict],
    save_path: str
):
    """
    Save predictions to CSV for further analysis
    
    Args:
        predictions: Dictionary of predictions per organ
        labels: True labels
        metadata: List of metadata dictionaries
        save_path: Path to save CSV
    """
    
    import pandas as pd
    
    # Prepare data
    data = []
    
    for i in range(len(labels)):
        row = metadata[i].copy() if i < len(metadata) else {}
        
        # Add predictions and labels
        for j, organ in enumerate(predictions.keys()):
            row[f'{organ}_pred'] = predictions[organ][i]
            row[f'{organ}_true'] = labels[i, j]
        
        data.append(row)
    
    # Create DataFrame and save
    df = pd.DataFrame(data)
    df.to_csv(save_path, index=False)
    
    print(f"Predictions saved to {save_path}")


class EarlyStopping:
    """Early stopping utility"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        
        return self.early_stop


if __name__ == "__main__":
    # Test utilities
    
    # Test metrics computation
    y_true = np.random.randint(0, 2, (100, 5))
    y_pred = np.random.rand(100, 5)
    
    metrics = compute_metrics(y_true, y_pred)
    print("Metrics:", metrics)
    
    # Test calibration curve
    mean_pred, frac_pos = compute_calibration_curve(y_true[:, 0], y_pred[:, 0])
    print(f"Calibration curve computed: {len(mean_pred)} bins")
