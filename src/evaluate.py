"""
Evaluation script for Multi-Organ Deterioration Prediction.

FIXES (v2):
  1. [MODERATE] Removed all debug print statements left from development.
  2. [MODERATE] Simplified and hardened model output handling — the evaluate()
     method now expects the model to return (predictions_dict, attention_weights)
     and raises a clear error if the contract is broken, rather than silently
     trying multiple formats.
  3. [MODERATE] Added bootstrap confidence interval computation for AUROC,
     needed to fill the 'XX' placeholders in paper Table 2.
  4. [MINOR]   Fixed bare `except:` clauses to catch specific exceptions.
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
    confusion_matrix, f1_score,
)
from typing import Dict, Optional
import yaml
from pathlib import Path
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train import ICUDataset, MultiOrganPredictionModule
from torch.utils.data import DataLoader


def bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple:
    """
    Compute bootstrap confidence interval for AUROC.

    Returns (lower_bound, upper_bound).
    """
    rng    = np.random.default_rng(seed)
    scores = []
    n      = len(y_true)

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt  = y_true[idx]
        yp  = y_pred[idx]
        # Skip bootstrap sample if only one class present
        if len(np.unique(yt)) < 2:
            continue
        scores.append(roc_auc_score(yt, yp))

    alpha = 1 - ci
    lower = np.percentile(scores, 100 * alpha / 2)
    upper = np.percentile(scores, 100 * (1 - alpha / 2))
    return lower, upper


class ModelEvaluator:
    """Comprehensive model evaluation."""

    def __init__(self, config: dict, model_path: str):
        self.config      = config
        self.device      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.organ_names = ['cardiovascular', 'respiratory', 'renal',
                            'hepatic', 'neurological']
        self.model       = self._load_model(model_path)
        self.model.eval()

    def _load_model(self, model_path: str) -> MultiOrganPredictionModule:
        print(f"Loading model from: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)

        if 'hyper_parameters' in checkpoint:
            self.config = checkpoint['hyper_parameters']
            print(f"  input_dim from checkpoint: "
                  f"{self.config.get('model', {}).get('input_dim', 'unknown')}")
        else:
            print("Warning: no hyper_parameters in checkpoint — using config file.")

        model = MultiOrganPredictionModule.load_from_checkpoint(
            model_path, config=self.config, map_location=self.device
        )
        model.to(self.device)
        model.eval()
        print(f"Model loaded on {self.device}")
        return model

    # ── Inference ─────────────────────────────────────────────────────────────
    def evaluate(self, test_loader: DataLoader) -> Dict:
        """Run inference on test_loader and collect predictions."""
        all_preds  = {organ: [] for organ in self.organ_names}
        all_labels = []

        print(f"Evaluating on {len(test_loader)} batches...")

        with torch.no_grad():
            for batch in test_loader:
                features = batch['features'].to(self.device)
                labels   = batch['labels'].cpu().numpy()

                # The inner model (MultiOrganLSTM) returns (predictions_dict, attn)
                outputs = self.model.model(features)

                if not (isinstance(outputs, tuple) and len(outputs) == 2
                        and isinstance(outputs[0], dict)):
                    raise TypeError(
                        f"Expected model to return (dict, tensor), got {type(outputs)}. "
                        "Check MultiOrganLSTM.forward() signature."
                    )

                predictions, _ = outputs   # unpack; ignore attention here

                for organ in self.organ_names:
                    if organ not in predictions:
                        raise KeyError(
                            f"Organ key '{organ}' missing from model output. "
                            f"Available keys: {list(predictions.keys())}"
                        )
                    all_preds[organ].append(predictions[organ].cpu().numpy())

                all_labels.append(labels)

        for organ in self.organ_names:
            all_preds[organ] = np.concatenate(all_preds[organ])
        all_labels = np.concatenate(all_labels)

        print(f"Prediction shape: {all_preds['cardiovascular'].shape}")
        print(f"Labels shape:     {all_labels.shape}")

        metrics = self.compute_all_metrics(all_preds, all_labels)
        return {
            'metrics':     metrics,
            'predictions': all_preds,
            'labels':      all_labels,
        }

    # ── Metrics ───────────────────────────────────────────────────────────────
    def compute_all_metrics(
        self,
        predictions: Dict,
        labels:      np.ndarray,
        n_bootstrap: int = 1000,
    ) -> Dict:
        metrics = {}

        for i, organ in enumerate(self.organ_names):
            y_true = labels[:, i]
            y_pred = predictions[organ]

            print(f"\n{organ.capitalize()}:")
            print(f"  Prevalence: {y_true.mean()*100:.1f}%")

            # AUROC + bootstrap CI
            try:
                auroc      = roc_auc_score(y_true, y_pred)
                ci_lo, ci_hi = bootstrap_auroc_ci(y_true, y_pred, n_bootstrap)
                metrics[f'{organ}_auroc']    = auroc
                metrics[f'{organ}_auroc_ci'] = (ci_lo, ci_hi)
                print(f"  AUROC: {auroc:.3f}  (95% CI {ci_lo:.3f}–{ci_hi:.3f})")
            except ValueError as e:
                print(f"  AUROC: could not compute ({e})")
                metrics[f'{organ}_auroc'] = None

            # AUPRC
            try:
                auprc = average_precision_score(y_true, y_pred)
                metrics[f'{organ}_auprc'] = auprc
                print(f"  AUPRC: {auprc:.3f}")
            except ValueError as e:
                print(f"  AUPRC: could not compute ({e})")
                metrics[f'{organ}_auprc'] = None

            # Binary metrics at 0.5 threshold
            y_bin = (y_pred > 0.5).astype(int)
            cm    = confusion_matrix(y_true, y_bin)

            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
            else:
                tn = fp = fn = tp = 0
                if cm.shape == (1, 1):
                    if y_true[0] == 0:
                        tn = int(cm[0, 0])
                    else:
                        tp = int(cm[0, 0])

            metrics[f'{organ}_sensitivity'] = tp / (tp + fn) if (tp + fn) else 0.0
            metrics[f'{organ}_specificity'] = tn / (tn + fp) if (tn + fp) else 0.0
            metrics[f'{organ}_ppv']         = tp / (tp + fp) if (tp + fp) else 0.0
            metrics[f'{organ}_npv']         = tn / (tn + fn) if (tn + fn) else 0.0
            metrics[f'{organ}_f1']          = f1_score(y_true, y_bin, zero_division=0)
            metrics[f'{organ}_prevalence']  = float(y_true.mean())

        # Averages
        valid_aurocs = [v for k, v in metrics.items()
                        if k.endswith('_auroc') and not k.endswith('_ci') and v is not None]
        valid_auprcs = [v for k, v in metrics.items()
                        if k.endswith('_auprc') and v is not None]
        metrics['avg_auroc'] = float(np.mean(valid_aurocs)) if valid_aurocs else None
        metrics['avg_auprc'] = float(np.mean(valid_auprcs)) if valid_auprcs else None
        metrics['avg_f1']    = float(np.mean(
            [v for k, v in metrics.items() if k.endswith('_f1')]
        ))

        print(f"\nAverage AUROC: {metrics['avg_auroc']:.3f}")
        print(f"Average AUPRC: {metrics['avg_auprc']:.3f}")
        print(f"Average F1:    {metrics['avg_f1']:.3f}")
        return metrics

    # ── Plots ─────────────────────────────────────────────────────────────────
    def plot_roc_curves(self, predictions, labels, save_path=None):
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        for i, organ in enumerate(self.organ_names):
            y_true, y_pred = labels[:, i], predictions[organ]
            try:
                fpr, tpr, _ = roc_curve(y_true, y_pred)
                auroc = roc_auc_score(y_true, y_pred)
                axes[i].plot(fpr, tpr, linewidth=2, label=f'AUROC = {auroc:.3f}')
                axes[i].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
            except ValueError:
                axes[i].text(0.5, 0.5, 'Cannot compute ROC', ha='center', va='center')
            axes[i].set(xlabel='FPR', ylabel='TPR',
                        title=f'{organ.capitalize()} System')
            axes[i].legend(); axes[i].grid(alpha=0.3)
        axes[-1].axis('off')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curves → {save_path}")
        return fig

    def plot_precision_recall_curves(self, predictions, labels, save_path=None):
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        for i, organ in enumerate(self.organ_names):
            y_true, y_pred = labels[:, i], predictions[organ]
            try:
                precision, recall, _ = precision_recall_curve(y_true, y_pred)
                auprc = average_precision_score(y_true, y_pred)
                axes[i].plot(recall, precision, linewidth=2, label=f'AUPRC = {auprc:.3f}')
                axes[i].axhline(y=y_true.mean(), color='k', linestyle='--',
                                linewidth=1, label='Random')
            except ValueError:
                axes[i].text(0.5, 0.5, 'Cannot compute PR', ha='center', va='center')
            axes[i].set(xlabel='Recall', ylabel='Precision',
                        title=f'{organ.capitalize()} System')
            axes[i].legend(); axes[i].grid(alpha=0.3)
        axes[-1].axis('off')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PR curves → {save_path}")
        return fig

    def plot_confusion_matrices(self, predictions, labels, save_path=None):
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        for i, organ in enumerate(self.organ_names):
            y_true = labels[:, i]
            y_pred = (predictions[organ] > 0.5).astype(int)
            cm = confusion_matrix(y_true, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                        xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
            axes[i].set(xlabel='Predicted', ylabel='Actual',
                        title=f'{organ.capitalize()} System')
        axes[-1].axis('off')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrices → {save_path}")
        return fig

    def create_metrics_table(self, metrics: Dict, save_path=None) -> pd.DataFrame:
        rows = []
        for organ in self.organ_names:
            auroc    = metrics.get(f'{organ}_auroc')
            ci       = metrics.get(f'{organ}_auroc_ci', (None, None))
            ci_str   = (f"{ci[0]:.3f}–{ci[1]:.3f}" if ci[0] is not None else 'N/A')
            rows.append({
                'Organ System':  organ.capitalize(),
                'AUROC':         f"{auroc:.3f}" if auroc else 'N/A',
                '95% CI':        ci_str,
                'AUPRC':         f"{metrics.get(f'{organ}_auprc', 0):.3f}",
                'Sensitivity':   f"{metrics.get(f'{organ}_sensitivity', 0):.3f}",
                'Specificity':   f"{metrics.get(f'{organ}_specificity', 0):.3f}",
                'PPV':           f"{metrics.get(f'{organ}_ppv', 0):.3f}",
                'NPV':           f"{metrics.get(f'{organ}_npv', 0):.3f}",
                'F1':            f"{metrics.get(f'{organ}_f1', 0):.3f}",
                'Prevalence (%)': f"{metrics.get(f'{organ}_prevalence', 0)*100:.1f}",
            })
        rows.append({
            'Organ System': 'Average',
            'AUROC':        f"{metrics.get('avg_auroc', 0):.3f}",
            '95% CI':       '—',
            'AUPRC':        f"{metrics.get('avg_auprc', 0):.3f}",
            'Sensitivity':  '—', 'Specificity': '—',
            'PPV': '—', 'NPV': '—',
            'F1':           f"{metrics.get('avg_f1', 0):.3f}",
            'Prevalence (%)': '—',
        })
        df = pd.DataFrame(rows)
        if save_path:
            df.to_csv(save_path, index=False)
            print(f"Metrics table → {save_path}")
        return df


def main(config_path, model_path, data_path, output_dir):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path  = Path(data_path)
    X_test     = np.load(data_path / 'X_test.npy')
    y_test     = np.load(data_path / 'y_test.npy')
    print(f"Test data: X={X_test.shape}, y={y_test.shape}")

    test_loader = DataLoader(
        ICUDataset(X_test, y_test),
        batch_size=config.get('training', {}).get('batch_size', 64),
        shuffle=False, num_workers=0,
    )

    evaluator = ModelEvaluator(config, model_path)
    results   = evaluator.evaluate(test_loader)

    metrics_df = evaluator.create_metrics_table(
        results['metrics'], save_path=output_dir / 'metrics.csv'
    )
    print("\n", metrics_df.to_string(index=False))

    evaluator.plot_roc_curves(
        results['predictions'], results['labels'],
        save_path=output_dir / 'roc_curves.png'
    )
    evaluator.plot_precision_recall_curves(
        results['predictions'], results['labels'],
        save_path=output_dir / 'pr_curves.png'
    )
    evaluator.plot_confusion_matrices(
        results['predictions'], results['labels'],
        save_path=output_dir / 'confusion_matrices.png'
    )

    # Serialise metrics (convert CI tuples to lists for JSON)
    def _serialise(v):
        if isinstance(v, tuple):  return list(v)
        if isinstance(v, float):  return round(v, 6)
        return v

    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump({k: _serialise(v) for k, v in results['metrics'].items()}, f, indent=2)

    print(f"\nAll results → {output_dir}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/model_config.yaml')
    p.add_argument('--model', required=True)
    p.add_argument('--data',  default='data/preprocessed/')
    p.add_argument('--output', default='results/evaluation/')
    args = p.parse_args()
    main(args.config, args.model, args.data, args.output)
