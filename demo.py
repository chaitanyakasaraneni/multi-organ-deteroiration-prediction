"""
Quick Start Demo - End-to-End Pipeline
Demonstrates the complete workflow with synthetic data
"""

import sys
import yaml
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append('src')

from data_preprocessing import MIMICPreprocessor, create_synthetic_data
from train import train_model
from evaluate import main as evaluate_model


def run_demo():
    """Run complete demo pipeline"""
    
    print("="*80)
    print("MULTI-ORGAN DETERIORATION PREDICTION - DEMO")
    print("="*80)
    
    # Load configuration
    print("\n1. Loading configuration...")
    with open('configs/model_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create directories
    Path('data/preprocessed').mkdir(parents=True, exist_ok=True)
    Path('checkpoints').mkdir(parents=True, exist_ok=True)
    Path('results').mkdir(parents=True, exist_ok=True)
    Path('logs').mkdir(parents=True, exist_ok=True)
    
    # Step 1: Generate synthetic data
    print("\n2. Generating synthetic data...")
    print("   (In production, this would load MIMIC-III data)")
    
    X, y, metadata = create_synthetic_data(
        num_samples=2000,
        seq_len=config['data']['observation_window'],
        num_features=len(config['features']['vitals']) + 
                     len(config['features']['labs']) + 
                     len(config['features']['derived']) + 
                     len(config['features']['treatments'])
    )
    
    # Step 2: Preprocess data
    print("\n3. Preprocessing data...")
    preprocessor = MIMICPreprocessor(config)
    
    X_train, X_val, X_test, y_train, y_val, y_test, meta_train, meta_val, meta_test = \
        preprocessor.split_data(X, y, metadata)
    
    # Normalize
    X_train = preprocessor.normalize_features(X_train, fit=True)
    X_val = preprocessor.normalize_features(X_val, fit=False)
    X_test = preprocessor.normalize_features(X_test, fit=False)
    
    # Save preprocessed data
    data = {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'meta_train': meta_train,
        'meta_val': meta_val,
        'meta_test': meta_test
    }
    
    preprocessor.save_preprocessed_data(data, 'data/preprocessed')
    
    print(f"\n   Data shapes:")
    print(f"   Train: {X_train.shape}")
    print(f"   Val: {X_val.shape}")
    print(f"   Test: {X_test.shape}")
    
    # Print class distribution
    print(f"\n   Class distribution (training set):")
    organ_names = ['Cardiovascular', 'Respiratory', 'Renal', 'Hepatic', 'Neurological']
    for i, organ in enumerate(organ_names):
        prevalence = y_train[:, i].mean()
        print(f"   {organ}: {prevalence:.1%} ({int(prevalence * len(y_train))}/{len(y_train)} positive)")
    
    # Step 3: Train model
    print("\n4. Training model...")
    print("   (This will take a few minutes with CPU, faster with GPU)")
    
    # Reduce epochs for demo
    config['training']['epochs'] = 10
    config['training']['early_stopping_patience'] = 5
    
    model, trainer = train_model(config, 'data/preprocessed')
    
    # Step 4: Evaluate model
    print("\n5. Evaluating model...")
    
    # Get best checkpoint
    checkpoint_dir = Path('checkpoints')
    checkpoints = list(checkpoint_dir.glob('*.ckpt'))
    
    if checkpoints:
        # Get the latest checkpoint
        best_checkpoint = max(checkpoints, key=lambda p: p.stat().st_mtime)
        print(f"   Using checkpoint: {best_checkpoint}")
        
        # Run evaluation
        results = evaluate_model(
            config_path='configs/model_config.yaml',
            model_path=str(best_checkpoint),
            data_path='data/preprocessed',
            output_dir='results/demo'
        )
        
        print("\n" + "="*80)
        print("DEMO COMPLETE!")
        print("="*80)
        print("\nResults saved to:")
        print("  - Metrics: results/demo/metrics.csv")
        print("  - ROC curves: results/demo/roc_curves.png")
        print("  - PR curves: results/demo/pr_curves.png")
        print("  - Confusion matrices: results/demo/confusion_matrices.png")
        print("\nModel checkpoint:")
        print(f"  - {best_checkpoint}")
        
        # Print summary metrics
        print("\n" + "="*80)
        print("PERFORMANCE SUMMARY")
        print("="*80)
        
        for organ in organ_names:
            organ_lower = organ.lower()
            auroc = results['metrics'].get(f'{organ_lower}_auroc')
            auprc = results['metrics'].get(f'{organ_lower}_auprc')
            f1 = results['metrics'].get(f'{organ_lower}_f1')
            
            if auroc:
                print(f"\n{organ} System:")
                print(f"  AUROC: {auroc:.3f}")
                print(f"  AUPRC: {auprc:.3f}")
                print(f"  F1 Score: {f1:.3f}")
        
        avg_auroc = results['metrics'].get('avg_auroc')
        if avg_auroc:
            print(f"\nAverage AUROC: {avg_auroc:.3f}")
        
    else:
        print("\n   Warning: No checkpoints found. Training may have failed.")
    
    print("\n" + "="*80)
    print("Next steps:")
    print("  1. Replace synthetic data with real MIMIC-III data")
    print("  2. Tune hyperparameters in configs/model_config.yaml")
    print("  3. Train for more epochs (50-100)")
    print("  4. Add SHAP explanations for clinical interpretability")
    print("  5. Compare with SOFA/APACHE II baselines")
    print("="*80)


if __name__ == "__main__":
    try:
        run_demo()
    except Exception as e:
        print(f"\n\nError during demo: {e}")
        import traceback
        traceback.print_exc()
        print("\nPlease ensure all dependencies are installed:")
        print("  pip install -r requirements.txt")
