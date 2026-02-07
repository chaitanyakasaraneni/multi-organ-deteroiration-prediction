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
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train import ICUDataset, MultiOrganPredictionModule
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
        """Load trained model with correct hyperparameters from checkpoint"""
        
        print(f"Loading model from: {model_path}")
        
        # Load checkpoint to get the saved hyperparameters
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Get hyperparameters from checkpoint if available
        if 'hyper_parameters' in checkpoint:
            print("Loading hyperparameters from checkpoint...")
            # The hyperparameters IS the config (not nested under 'config')
            saved_config = checkpoint['hyper_parameters']
            
            # Use the saved config
            self.config = saved_config
            
            if 'model' in saved_config and 'input_dim' in saved_config['model']:
                print(f"  Input dim from checkpoint: {saved_config['model']['input_dim']}")
            else:
                print("  Warning: Could not find input_dim in checkpoint")
        else:
            print("Warning: No hyperparameters in checkpoint, using config file")
            print(f"  This may cause dimension mismatch!")
        
        # Now load the model with correct config
        model = MultiOrganPredictionModule.load_from_checkpoint(
            model_path,
            config=self.config,
            map_location=self.device
        )
        model.to(self.device)
        model.eval()
        
        print(f"Model loaded successfully on {self.device}")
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
        
        print(f"Evaluating on {len(test_loader)} batches...")
        
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                if i % 100 == 0:
                    print(f"  Processing batch {i}/{len(test_loader)}...")
                
                features = batch['features'].to(self.device)
                labels = batch['labels'].cpu().numpy()
                
                # Forward pass - call the inner model directly
                # PyTorch Lightning wraps the actual model in self.model.model
                if hasattr(self.model, 'model'):
                    # Get predictions from the wrapped model
                    outputs = self.model.model(features)
                else:
                    # Fallback to regular forward
                    outputs = self.model(features)
                
                # Debug: print output structure on first batch
                if i == 0:
                    print(f"\n  Debug - Model output type: {type(outputs)}")
                    if isinstance(outputs, tuple):
                        print(f"  Debug - Tuple length: {len(outputs)}")
                        for idx, item in enumerate(outputs):
                            print(f"    Element {idx}: type={type(item)}, ", end='')
                            if isinstance(item, torch.Tensor):
                                print(f"shape={item.shape}")
                            elif isinstance(item, dict):
                                print(f"keys={list(item.keys())}")
                            else:
                                print(f"value={item}")
                    elif isinstance(outputs, torch.Tensor):
                        print(f"  Debug - Tensor shape: {outputs.shape}")
                    elif isinstance(outputs, dict):
                        print(f"  Debug - Dict keys: {list(outputs.keys())}")
                        for key, val in outputs.items():
                            if isinstance(val, torch.Tensor):
                                print(f"    {key}: shape={val.shape}")
                            elif isinstance(val, dict):
                                print(f"    {key}: dict with {len(val)} items")
                    print()
                
                # Handle different output formats
                if isinstance(outputs, dict):
                    # Dict output - look for predictions key
                    if 'predictions' in outputs:
                        predictions = outputs['predictions']
                    else:
                        # Might be dict of organ predictions
                        predictions = outputs
                elif isinstance(outputs, tuple):
                    # Tuple output - usually (predictions, attention) or (loss, predictions)
                    predictions = outputs[0] if len(outputs) > 0 else outputs
                else:
                    predictions = outputs
                
                # Store predictions per organ
                for j, organ in enumerate(self.organ_names):
                    if isinstance(predictions, dict) and organ in predictions:
                        # Predictions is a dict with organ keys
                        pred = predictions[organ].cpu().numpy()
                    elif isinstance(predictions, torch.Tensor):
                        # Predictions is a tensor [batch, 5]
                        if predictions.dim() == 2 and predictions.shape[1] == 5:
                            pred = predictions[:, j].cpu().numpy()
                        elif predictions.dim() == 1:
                            # Single prediction per sample
                            pred = predictions.cpu().numpy()
                        else:
                            raise ValueError(f"Unexpected prediction shape: {predictions.shape}")
                    else:
                        raise ValueError(f"Unexpected prediction type: {type(predictions)}")
                    
                    all_predictions[organ].append(pred)
                
                all_labels.append(labels)
        
        # Concatenate results
        for organ in self.organ_names:
            all_predictions[organ] = np.concatenate(all_predictions[organ])
        all_labels = np.concatenate(all_labels)
        
        print(f"Predictions shape: {all_predictions['cardiovascular'].shape}")
        print(f"Labels shape: {all_labels.shape}")
        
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
        
        print("\nComputing metrics per organ:")
        for i, organ in enumerate(self.organ_names):
            y_true = labels[:, i]
            y_pred = predictions[organ]
            
            print(f"\n{organ.capitalize()}:")
            print(f"  True positives: {y_true.sum()}/{len(y_true)} ({y_true.mean()*100:.1f}%)")
            
            # AUROC
            try:
                auroc = roc_auc_score(y_true, y_pred)
                metrics[f'{organ}_auroc'] = auroc
                print(f"  AUROC: {auroc:.3f}")
            except ValueError as e:
                print(f"  AUROC: Could not compute ({e})")
                metrics[f'{organ}_auroc'] = None
            
            # AUPRC
            try:
                auprc = average_precision_score(y_true, y_pred)
                metrics[f'{organ}_auprc'] = auprc
                print(f"  AUPRC: {auprc:.3f}")
            except ValueError as e:
                print(f"  AUPRC: Could not compute ({e})")
                metrics[f'{organ}_auprc'] = None
            
            # Threshold at 0.5 for binary metrics
            y_pred_binary = (y_pred > 0.5).astype(int)
            
            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred_binary)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
            else:
                # Handle edge cases
                tn = fp = fn = tp = 0
                if cm.shape == (1, 1):
                    if y_true[0] == 0:
                        tn = cm[0, 0]
                    else:
                        tp = cm[0, 0]
            
            metrics[f'{organ}_sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
            metrics[f'{organ}_specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics[f'{organ}_ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0  # Precision
            metrics[f'{organ}_npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0
            
            # F1 score
            f1 = f1_score(y_true, y_pred_binary, zero_division=0)
            metrics[f'{organ}_f1'] = f1
            print(f"  F1: {f1:.3f}")
            
            # Prevalence
            metrics[f'{organ}_prevalence'] = y_true.mean()
        
        # Average metrics across organs
        valid_aurocs = [v for k, v in metrics.items() if k.endswith('_auroc') and v is not None]
        valid_auprcs = [v for k, v in metrics.items() if k.endswith('_auprc') and v is not None]
        
        metrics['avg_auroc'] = np.mean(valid_aurocs) if valid_aurocs else None
        metrics['avg_auprc'] = np.mean(valid_auprcs) if valid_auprcs else None
        metrics['avg_f1'] = np.mean([v for k, v in metrics.items() if k.endswith('_f1')])
        
        print(f"\nAverage AUROC: {metrics['avg_auroc']:.3f}")
        print(f"Average AUPRC: {metrics['avg_auprc']:.3f}")
        print(f"Average F1: {metrics['avg_f1']:.3f}")
        
        return metrics
    
    def plot_roc_curves(self, predictions: Dict, labels: np.ndarray, save_path: str = None):
        """Plot ROC curves for all organs"""
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, organ in enumerate(self.organ_names):
            y_true = labels[:, i]
            y_pred = predictions[organ]
            
            try:
                fpr, tpr, _ = roc_curve(y_true, y_pred)
                auroc = roc_auc_score(y_true, y_pred)
                
                axes[i].plot(fpr, tpr, linewidth=2, label=f'AUROC = {auroc:.3f}')
                axes[i].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
                axes[i].set_xlabel('False Positive Rate')
                axes[i].set_ylabel('True Positive Rate')
                axes[i].set_title(f'{organ.capitalize()} System')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
            except:
                axes[i].text(0.5, 0.5, 'Could not compute ROC', ha='center', va='center')
                axes[i].set_title(f'{organ.capitalize()} System')
        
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
            
            try:
                precision, recall, _ = precision_recall_curve(y_true, y_pred)
                auprc = average_precision_score(y_true, y_pred)
                
                axes[i].plot(recall, precision, linewidth=2, label=f'AUPRC = {auprc:.3f}')
                axes[i].axhline(y=y_true.mean(), color='k', linestyle='--', linewidth=1, label='Random')
                axes[i].set_xlabel('Recall')
                axes[i].set_ylabel('Precision')
                axes[i].set_title(f'{organ.capitalize()} System')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
            except:
                axes[i].text(0.5, 0.5, 'Could not compute PR', ha='center', va='center')
                axes[i].set_title(f'{organ.capitalize()} System')
        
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
            print(f"\nMetrics table saved to {save_path}")
        
        return df


def main(config_path: str, model_path: str, data_path: str, output_dir: str):
    """Main evaluation function"""
    
    # Load config
    print("Loading configuration...")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load test data
    print("\nLoading test data...")
    data_path = Path(data_path)
    X_test = np.load(data_path / 'X_test.npy')
    y_test = np.load(data_path / 'y_test.npy')
    
    print(f"Test data: X={X_test.shape}, y={y_test.shape}")
    
    test_dataset = ICUDataset(X_test, y_test)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.get('training', {}).get('batch_size', 64),
        shuffle=False,
        num_workers=0  # Set to 0 for debugging
    )
    
    # Initialize evaluator
    print("\nInitializing evaluator...")
    evaluator = ModelEvaluator(config, model_path)
    
    # Run evaluation
    print("\n" + "="*80)
    print("RUNNING EVALUATION")
    print("="*80)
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
    print("\nSaving results...")
    with open(output_dir / 'metrics.json', 'w') as f:
        # Convert numpy types to native Python types
        metrics_serializable = {
            k: float(v) if v is not None else None
            for k, v in results['metrics'].items()
        }
        json.dump(metrics_serializable, f, indent=2)
    
    print(f"\n" + "="*80)
    print(f"All results saved to {output_dir}")
    print("="*80)
    
    print("\nFiles created:")
    print(f"  - {output_dir / 'metrics.csv'}")
    print(f"  - {output_dir / 'metrics.json'}")
    print(f"  - {output_dir / 'roc_curves.png'}")
    print(f"  - {output_dir / 'pr_curves.png'}")
    print(f"  - {output_dir / 'confusion_matrices.png'}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate trained multi-organ prediction model')
    parser.add_argument('--config', type=str, default='configs/model_config.yaml',
                      help='Path to config file')
    parser.add_argument('--model', type=str, required=True,
                      help='Path to trained model checkpoint (.ckpt file)')
    parser.add_argument('--data', type=str, default='data/preprocessed/',
                      help='Directory containing test data')
    parser.add_argument('--output', type=str, default='results/evaluation/',
                      help='Output directory for results')
    
    args = parser.parse_args()
    
    print("="*80)
    print("Multi-Organ Deterioration Prediction - Model Evaluation")
    print("="*80)
    print(f"Config: {args.config}")
    print(f"Model: {args.model}")
    print(f"Data: {args.data}")
    print(f"Output: {args.output}")
    print("="*80)
    
    results = main(args.config, args.model, args.data, args.output)
