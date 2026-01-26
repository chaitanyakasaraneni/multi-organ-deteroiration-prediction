"""
Evaluation script for Multi-Organ Deterioration Prediction
Computes comprehensive metrics and generates visualizations
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report, f1_score
)
from typing import Dict, Tuple, List
import yaml
from pathlib import Path
import json

from model import get_model
from train import ICUDataset
from torch.utils.data import DataLoader


class ModelEvaluator:
    """Comprehensive model evaluation"""
    
    def __init__(self, config: dict, model_path: str):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.eval()
        
        self.organ_names = ['cardiovascular', 'respiratory', 'renal', 'hepatic', 'neurological']
        
    def _load_model(self, model_path: str):
        """Load trained model"""
        from train import MultiOrganPredictionModule
        
        model = MultiOrganPredictionModule.load_from_checkpoint(
            model_path,
            config=self.config
        )
        model.to(self.device)
        return model
    
    def evaluate(self, test_loader: DataLoader) -> Dict:
        """
        Run comprehensive evaluation
        
        Returns:
            Dictionary of metrics and predictions
        """
        all_predictions = {organ: [] for organ in self.organ_names}
        all_labels = []
        all_attention_weights = []
        
        with torch.no_grad():
            for batch in test_loader:
                features = batch['features'].to(self.device)
                labels = batch['labels'].cpu().numpy()
                
                # Forward pass
                predictions, attention_weights = self.model.model(features)
                
                # Store predictions
                for organ in self.organ_names:
                    all_predictions[organ].append(predictions[organ].cpu().numpy())
                
                all_labels.append(labels)
                
                if attention_weights is not None:
                    all_attention_weights.append(attention_weights.cpu().numpy())
        
        # Concatenate results
        for organ in self.organ_names:
            all_predictions[organ] = np.concatenate(all_predictions[organ])
        all_labels = np.concatenate(all_labels)
        
        # Compute metrics
        metrics = self.compute_all_metrics(all_predictions, all_labels)
        
        results = {
            'metrics': metrics,
            'predictions': all_predictions,
            'labels': all_labels,
            'attention_weights': all_attention_weights if all_attention_weights else None
        }
        
        return results
    
    def compute_all_metrics(self, predictions: Dict, labels: np.ndarray) -> Dict:
        """Compute all evaluation metrics"""
        
        metrics = {}
        
        for i, organ in enumerate(self.organ_names):
            y_true = labels[:, i]
            y_pred = predictions[organ]
            
            # AUROC
            try:
                auroc = roc_auc_score(y_true, y_pred)
                metrics[f'{organ}_auroc'] = auroc
            except ValueError:
                metrics[f'{organ}_auroc'] = None
            
            # AUPRC
            try:
                auprc = average_precision_score(y_true, y_pred)
                metrics[f'{organ}_auprc'] = auprc
            except ValueError:
                metrics[f'{organ}_auprc'] = None
            
            # Threshold at 0.5 for binary metrics
            y_pred_binary = (y_pred > 0.5).astype(int)
            
            # Confusion matrix
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()
            
            metrics[f'{organ}_sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
            metrics[f'{organ}_specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics[f'{organ}_ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0  # Precision
            metrics[f'{organ}_npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0
            
            # F1 score
            f1 = f1_score(y_true, y_pred_binary)
            metrics[f'{organ}_f1'] = f1
            
            # Prevalence
            metrics[f'{organ}_prevalence'] = y_true.mean()
        
        # Average metrics across organs
        metrics['avg_auroc'] = np.mean([v for k, v in metrics.items() if k.endswith('_auroc') and v is not None])
        metrics['avg_auprc'] = np.mean([v for k, v in metrics.items() if k.endswith('_auprc') and v is not None])
        metrics['avg_f1'] = np.mean([v for k, v in metrics.items() if k.endswith('_f1')])
        
        return metrics
    
    def plot_roc_curves(self, predictions: Dict, labels: np.ndarray, save_path: str = None):
        """Plot ROC curves for all organs"""
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, organ in enumerate(self.organ_names):
            y_true = labels[:, i]
            y_pred = predictions[organ]
            
            fpr, tpr, _ = roc_curve(y_true, y_pred)
            auroc = roc_auc_score(y_true, y_pred)
            
            axes[i].plot(fpr, tpr, linewidth=2, label=f'AUROC = {auroc:.3f}')
            axes[i].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
            axes[i].set_xlabel('False Positive Rate')
            axes[i].set_ylabel('True Positive Rate')
            axes[i].set_title(f'{organ.capitalize()} System')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        # Remove extra subplot
        axes[-1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curves saved to {save_path}")
        
        return fig
    
    def plot_precision_recall_curves(self, predictions: Dict, labels: np.ndarray, save_path: str = None):
        """Plot Precision-Recall curves for all organs"""
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, organ in enumerate(self.organ_names):
            y_true = labels[:, i]
            y_pred = predictions[organ]
            
            precision, recall, _ = precision_recall_curve(y_true, y_pred)
            auprc = average_precision_score(y_true, y_pred)
            
            axes[i].plot(recall, precision, linewidth=2, label=f'AUPRC = {auprc:.3f}')
            axes[i].axhline(y=y_true.mean(), color='k', linestyle='--', linewidth=1, label='Random')
            axes[i].set_xlabel('Recall')
            axes[i].set_ylabel('Precision')
            axes[i].set_title(f'{organ.capitalize()} System')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        axes[-1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PR curves saved to {save_path}")
        
        return fig
    
    def plot_confusion_matrices(self, predictions: Dict, labels: np.ndarray, save_path: str = None):
        """Plot confusion matrices for all organs"""
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, organ in enumerate(self.organ_names):
            y_true = labels[:, i]
            y_pred = (predictions[organ] > 0.5).astype(int)
            
            cm = confusion_matrix(y_true, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                       xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
            axes[i].set_title(f'{organ.capitalize()} System')
        
        axes[-1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrices saved to {save_path}")
        
        return fig
    
    def create_metrics_table(self, metrics: Dict, save_path: str = None) -> pd.DataFrame:
        """Create comprehensive metrics table"""
        
        rows = []
        for organ in self.organ_names:
            row = {
                'Organ System': organ.capitalize(),
                'AUROC': metrics.get(f'{organ}_auroc', None),
                'AUPRC': metrics.get(f'{organ}_auprc', None),
                'Sensitivity': metrics.get(f'{organ}_sensitivity', None),
                'Specificity': metrics.get(f'{organ}_specificity', None),
                'PPV': metrics.get(f'{organ}_ppv', None),
                'NPV': metrics.get(f'{organ}_npv', None),
                'F1': metrics.get(f'{organ}_f1', None),
                'Prevalence': metrics.get(f'{organ}_prevalence', None)
            }
            rows.append(row)
        
        # Add average row
        rows.append({
            'Organ System': 'Average',
            'AUROC': metrics.get('avg_auroc', None),
            'AUPRC': metrics.get('avg_auprc', None),
            'F1': metrics.get('avg_f1', None),
            'Sensitivity': None,
            'Specificity': None,
            'PPV': None,
            'NPV': None,
            'Prevalence': None
        })
        
        df = pd.DataFrame(rows)
        
        if save_path:
            df.to_csv(save_path, index=False, float_format='%.3f')
            print(f"Metrics table saved to {save_path}")
        
        return df
    
    def compare_with_baselines(self, predictions: Dict, labels: np.ndarray, baseline_scores: Dict = None):
        """
        Compare model performance with baseline scores (SOFA, APACHE II)
        
        Args:
            predictions: Model predictions
            labels: True labels
            baseline_scores: Dictionary with baseline predictions
        """
        
        if baseline_scores is None:
            print("No baseline scores provided. Skipping comparison.")
            return None
        
        comparison = []
        
        for i, organ in enumerate(self.organ_names):
            y_true = labels[:, i]
            y_pred_model = predictions[organ]
            
            # Model AUROC
            model_auroc = roc_auc_score(y_true, y_pred_model)
            
            # Baseline comparisons
            row = {'Organ': organ.capitalize(), 'Model': model_auroc}
            
            for baseline_name, baseline_pred in baseline_scores.items():
                if isinstance(baseline_pred, dict) and organ in baseline_pred:
                    baseline_auroc = roc_auc_score(y_true, baseline_pred[organ])
                    row[baseline_name] = baseline_auroc
            
            comparison.append(row)
        
        df_comparison = pd.DataFrame(comparison)
        return df_comparison


def main(config_path: str, model_path: str, data_path: str, output_dir: str):
    """Main evaluation function"""
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load test data
    print("Loading test data...")
    data_path = Path(data_path)
    X_test = np.load(data_path / 'X_test.npy')
    y_test = np.load(data_path / 'y_test.npy')
    
    test_dataset = ICUDataset(X_test, y_test)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False
    )
    
    # Initialize evaluator
    print("Initializing evaluator...")
    evaluator = ModelEvaluator(config, model_path)
    
    # Run evaluation
    print("Running evaluation...")
    results = evaluator.evaluate(test_loader)
    
    # Print metrics
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    
    metrics_df = evaluator.create_metrics_table(
        results['metrics'],
        save_path=output_dir / 'metrics.csv'
    )
    print("\n", metrics_df.to_string(index=False))
    
    # Generate plots
    print("\nGenerating visualizations...")
    evaluator.plot_roc_curves(
        results['predictions'],
        results['labels'],
        save_path=output_dir / 'roc_curves.png'
    )
    
    evaluator.plot_precision_recall_curves(
        results['predictions'],
        results['labels'],
        save_path=output_dir / 'pr_curves.png'
    )
    
    evaluator.plot_confusion_matrices(
        results['predictions'],
        results['labels'],
        save_path=output_dir / 'confusion_matrices.png'
    )
    
    # Save metrics as JSON
    with open(output_dir / 'metrics.json', 'w') as f:
        # Convert numpy types to native Python types
        metrics_serializable = {
            k: float(v) if v is not None else None
            for k, v in results['metrics'].items()
        }
        json.dump(metrics_serializable, f, indent=2)
    
    print(f"\nAll results saved to {output_dir}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/model_config.yaml')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--data', type=str, default='data/preprocessed/')
    parser.add_argument('--output', type=str, default='results/evaluation/')
    
    args = parser.parse_args()
    
    results = main(args.config, args.model, args.data, args.output)
