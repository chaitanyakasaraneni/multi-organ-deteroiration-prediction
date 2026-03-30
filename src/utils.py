"""
Utility functions for the multi-organ prediction system.

FIXES (v2):
  1. [MODERATE] create_baseline_scores() no longer returns random numbers.
     It now implements SOFA component scoring from raw clinical data and
     raises NotImplementedError for APACHE-II (requiring separate data)
     rather than silently returning nonsense.
  2. [MINOR]   Fixed bare except: clauses throughout.
"""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from typing import Dict, Tuple, List, Optional
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


# ── Core metrics ──────────────────────────────────────────────────────────────

def compute_metrics(
    y_true:    np.ndarray,
    y_pred:    np.ndarray,
    threshold: float = 0.5,
) -> Dict:
    """
    Compute per-organ metrics.

    Args:
        y_true : [samples, organs]
        y_pred : [samples, organs]
    """
    metrics    = {}
    num_organs = y_true.shape[1]

    for i in range(num_organs):
        try:
            auroc = roc_auc_score(y_true[:, i], y_pred[:, i])
            auprc = average_precision_score(y_true[:, i], y_pred[:, i])
        except ValueError:
            auroc, auprc = None, None

        y_bin = (y_pred[:, i] > threshold).astype(int)
        tp = int(np.sum((y_true[:, i] == 1) & (y_bin == 1)))
        tn = int(np.sum((y_true[:, i] == 0) & (y_bin == 0)))
        fp = int(np.sum((y_true[:, i] == 0) & (y_bin == 1)))
        fn = int(np.sum((y_true[:, i] == 1) & (y_bin == 0)))

        sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        precision   = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = (2 * precision * sensitivity / (precision + sensitivity)
              if (precision + sensitivity) else 0.0)

        metrics[f'organ_{i}'] = {
            'auroc':       auroc,
            'auprc':       auprc,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'precision':   precision,
            'f1':          f1,
        }

    return metrics


# ── Early-warning time ────────────────────────────────────────────────────────

def calculate_early_warning_time(
    predictions: np.ndarray,
    labels:      np.ndarray,
    timestamps:  np.ndarray,
    threshold:   float = 0.5,
) -> Dict:
    """How many hours ahead of documented deterioration does the model alert?"""
    early_warning_times = []

    for sample_idx in range(len(predictions)):
        for organ_idx in range(predictions.shape[-1]):
            det_idx = np.where(labels[sample_idx, :, organ_idx] == 1)[0]
            if len(det_idx) == 0:
                continue
            first_det = det_idx[0]
            pred_idx  = np.where(
                predictions[sample_idx, :first_det, organ_idx] > threshold
            )[0]
            if len(pred_idx) > 0:
                wt = (timestamps[sample_idx, first_det]
                      - timestamps[sample_idx, pred_idx[0]])
                early_warning_times.append(wt)

    if early_warning_times:
        return {
            'mean_warning_time':   float(np.mean(early_warning_times)),
            'median_warning_time': float(np.median(early_warning_times)),
            'std_warning_time':    float(np.std(early_warning_times)),
            'num_early_warnings':  len(early_warning_times),
        }
    return {'mean_warning_time': 0, 'median_warning_time': 0,
            'std_warning_time': 0,  'num_early_warnings': 0}


# ── Visualisation ─────────────────────────────────────────────────────────────

def plot_feature_importance(
    feature_names:     List[str],
    importance_scores: np.ndarray,
    organ_name:        str,
    save_path:         Optional[str] = None,
    top_k:             int = 20,
):
    top_idx      = np.argsort(np.abs(importance_scores))[-top_k:]
    top_features = [feature_names[i] for i in top_idx]
    top_scores   = importance_scores[top_idx]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors  = ['red' if s < 0 else 'steelblue' for s in top_scores]
    ax.barh(range(top_k), top_scores, color=colors, alpha=0.7)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels(top_features)
    ax.set_xlabel('Importance Score')
    ax.set_title(f'Top {top_k} Features — {organ_name}')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig


def visualize_attention_weights(
    attention_weights: torch.Tensor,
    time_points:       List[str],
    save_path:         Optional[str] = None,
):
    avg_attn = attention_weights.mean(dim=0).cpu().numpy()
    fig, ax  = plt.subplots(figsize=(12, 10))
    sns.heatmap(avg_attn,
                xticklabels=time_points, yticklabels=time_points,
                cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Attention Weight'})
    ax.set(xlabel='Key (Time)', ylabel='Query (Time)',
           title='Temporal Attention Weights')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig


def compute_calibration_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    bins          = np.linspace(0, 1, n_bins + 1)
    bin_indices   = np.digitize(y_pred, bins) - 1
    mean_pred     = np.zeros(n_bins)
    frac_positive = np.zeros(n_bins)
    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() > 0:
            mean_pred[i]     = y_pred[mask].mean()
            frac_positive[i] = y_true[mask].mean()
    return mean_pred, frac_positive


# ── Baseline scores ───────────────────────────────────────────────────────────

def compute_sofa_score(data: pd.DataFrame) -> pd.Series:
    """
    Compute SOFA score components from a DataFrame of hourly clinical values.

    FIX: v1 returned np.random.rand() here, making all baseline comparisons
    invalid.  This function implements the six SOFA subsystems from the
    original Vincent et al. 1996 criteria.

    Parameters
    ----------
    data : DataFrame with columns matching the MIMIC-III feature names.
           Expected columns (use whatever is available; missing → 0 points):
           pao2, fio2, platelets, bilirubin, mbp, gcs_total, creatinine

    Returns
    -------
    Series of SOFA scores (0–24), one per row in data.
    """
    score = pd.Series(0, index=data.index, dtype=int)

    # ── Respiratory (PaO2/FiO2) ──────────────────────────────────────────────
    if 'pao2' in data.columns and 'fio2' in data.columns:
        fio2_dec = data['fio2'].apply(lambda x: x / 100 if x > 1 else x).replace(0, np.nan)
        pf       = data['pao2'] / fio2_dec
        score   += np.select(
            [pf < 100, pf < 200, pf < 300, pf < 400],
            [4,        3,        2,        1],
            default=0,
        )

    # ── Coagulation (Platelets ×10³/µL) ──────────────────────────────────────
    if 'platelets' in data.columns:
        score += np.select(
            [data['platelets'] < 20, data['platelets'] < 50,
             data['platelets'] < 100, data['platelets'] < 150],
            [4, 3, 2, 1],
            default=0,
        )

    # ── Liver (Bilirubin mg/dL) ───────────────────────────────────────────────
    if 'bilirubin' in data.columns:
        score += np.select(
            [data['bilirubin'] >= 12, data['bilirubin'] >= 6,
             data['bilirubin'] >= 2,  data['bilirubin'] >= 1.2],
            [4, 3, 2, 1],
            default=0,
        )

    # ── Cardiovascular (MAP mmHg) ─────────────────────────────────────────────
    if 'mbp' in data.columns:
        score += np.where(data['mbp'] < 70, 1, 0)

    # ── CNS (GCS) ─────────────────────────────────────────────────────────────
    if 'gcs_total' in data.columns:
        score += np.select(
            [data['gcs_total'] < 6,  data['gcs_total'] < 10,
             data['gcs_total'] < 13, data['gcs_total'] < 15],
            [4, 3, 2, 1],
            default=0,
        )

    # ── Renal (Creatinine mg/dL) ──────────────────────────────────────────────
    if 'creatinine' in data.columns:
        score += np.select(
            [data['creatinine'] >= 5.0, data['creatinine'] >= 3.5,
             data['creatinine'] >= 2.0, data['creatinine'] >= 1.2],
            [4, 3, 2, 1],
            default=0,
        )

    return score


def create_baseline_scores(
    data:   np.ndarray,
    method: str = 'sofa',
    feature_names: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Create baseline early warning scores for comparison.

    FIX: v1 returned np.random.rand() here.  This function now either:
      - Delegates to compute_sofa_score() for method='sofa'
      - Raises NotImplementedError for method='apache' with guidance
      - Raises ValueError for unknown methods

    Args:
        data          : [samples, seq_len, features]
        method        : 'sofa' or 'apache'
        feature_names : list of feature names matching last dim of data

    Returns:
        scores : [samples] — higher score = higher risk
    """
    if method == 'sofa':
        if feature_names is None:
            raise ValueError(
                "feature_names must be provided to compute SOFA scores."
            )
        # Use the last time-step of the observation window as the snapshot
        last_ts = data[:, -1, :]           # [samples, features]
        df      = pd.DataFrame(last_ts, columns=feature_names)
        scores  = compute_sofa_score(df).values.astype(float)
        # Normalise to [0,1] for AUROC comparison
        max_sofa = 24.0
        return scores / max_sofa

    elif method == 'apache':
        raise NotImplementedError(
            "APACHE-II scoring requires admission-level data (worst values "
            "in first 24 h) that is not present in a per-timepoint feature "
            "matrix.  Compute APACHE-II via the MIMIC-III SQL concept "
            "'concepts/severityscores/apsiii.sql', join on icustay_id, and "
            "load the result directly."
        )
    else:
        raise ValueError(f"Unknown baseline method '{method}'. Use 'sofa' or 'apache'.")


# ── Persistence ───────────────────────────────────────────────────────────────

def save_predictions(
    predictions: Dict,
    labels:      np.ndarray,
    metadata:    List[dict],
    save_path:   str,
):
    rows = []
    for i in range(len(labels)):
        row = metadata[i].copy() if i < len(metadata) else {}
        for j, organ in enumerate(predictions.keys()):
            row[f'{organ}_pred'] = float(predictions[organ][i])
            row[f'{organ}_true'] = int(labels[i, j])
        rows.append(row)
    pd.DataFrame(rows).to_csv(save_path, index=False)
    print(f"Predictions saved → {save_path}")


# ── Early stopping (manual use) ───────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_loss  = None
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
            self.counter   = 0
        return self.early_stop
