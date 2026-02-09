"""
Train model on MIMIC-III data
"""

import yaml
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import from src directory
from src.train import ICUDataset, MultiOrganPredictionModule

import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl

def main():
    # Load configuration - USE MODEL_CONFIG.YAML
    print("Loading configuration...")
    with open('configs/model_config.yaml', 'r') as f:  # ← Changed to model_config
        config = yaml.safe_load(f)
    
    # Load data
    print("Loading MIMIC-III data...")
    X = np.load('data/preprocessed/X_features.npy')
    y = np.load('data/preprocessed/y_labels.npy')
    with open('data/preprocessed/metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)
    
    print(f"\nData shape: X={X.shape}, y={y.shape}")
    print(f"\nClass distribution:")
    organ_names = ['Cardiovascular', 'Respiratory', 'Renal', 'Hepatic', 'Neurological']
    for i, organ in enumerate(organ_names):
        pos_count = y[:, i].sum()
        total = len(y)
        pct = (pos_count / total) * 100
        print(f"  {organ:15s}: {int(pos_count):7,} / {total:7,} ({pct:5.1f}%)")
    
    # Split data
    print("\nSplitting data...")
    indices = np.arange(len(X))
    train_idx, temp_idx = train_test_split(indices, test_size=0.3, random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42)
    
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    
    # Normalize features
    print("Normalizing features...")
    scaler = StandardScaler()
    
    n_samples, seq_len, n_features = X_train.shape
    X_train_flat = X_train.reshape(-1, n_features)
    X_train_flat = scaler.fit_transform(X_train_flat)
    X_train = X_train_flat.reshape(n_samples, seq_len, n_features)
    
    X_val_flat = X_val.reshape(-1, n_features)
    X_val_flat = scaler.transform(X_val_flat)
    X_val = X_val_flat.reshape(X_val.shape[0], seq_len, n_features)
    
    X_test_flat = X_test.reshape(-1, n_features)
    X_test_flat = scaler.transform(X_test_flat)
    X_test = X_test_flat.reshape(X_test.shape[0], seq_len, n_features)
    
    # Save scaler and processed data
    print("Saving scaler and processed data...")
    os.makedirs('data/preprocessed', exist_ok=True)
    
    with open('data/preprocessed/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    np.save('data/preprocessed/X_train.npy', X_train)
    np.save('data/preprocessed/X_val.npy', X_val)
    np.save('data/preprocessed/X_test.npy', X_test)
    np.save('data/preprocessed/y_train.npy', y_train)
    np.save('data/preprocessed/y_val.npy', y_val)
    np.save('data/preprocessed/y_test.npy', y_test)
    
    print(f"\nData splits:")
    print(f"  Train: {X_train.shape}")
    print(f"  Val:   {X_val.shape}")
    print(f"  Test:  {X_test.shape}")
    
    # Update config with actual input dimension
    print("\nUpdating model configuration...")
    config['model']['input_dim'] = n_features
    
    print(f"  Input dim: {config['model']['input_dim']}")
    print(f"  Hidden dim: {config['model']['hidden_dim']}")
    print(f"  Num layers: {config['model']['num_layers']}")
    print(f"  Dropout: {config['model']['dropout']}")
    
    # Create datasets
    print("\nCreating datasets...")
    train_dataset = ICUDataset(X_train, y_train)
    val_dataset = ICUDataset(X_val, y_val)
    
    batch_size = config['training']['batch_size']
    print(f"Batch size: {batch_size}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches:   {len(val_loader)}")
    
    # Initialize model
    print("\nInitializing model...")
    model = MultiOrganPredictionModule(config)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Setup callbacks
    from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
    from pytorch_lightning.loggers import TensorBoardLogger
    
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    checkpoint_callback = ModelCheckpoint(
        dirpath='checkpoints/',
        filename='mimic-{epoch:02d}-{val_loss:.3f}',
        monitor='val_loss',
        mode='min',
        save_top_k=3,
        save_last=True
    )
    
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=config['training']['early_stopping_patience'],
        mode='min',
        verbose=True
    )
    
    logger = TensorBoardLogger('logs/', name='mimic_training')
    
    # Trainer
    print("\nSetting up trainer...")
    trainer = pl.Trainer(
        max_epochs=config['training']['epochs'],
        accelerator='auto',
        devices=1,
        callbacks=[checkpoint_callback, early_stopping],
        logger=logger,
        gradient_clip_val=config['training']['gradient_clip'],
        log_every_n_steps=50,
        enable_progress_bar=True
    )
    
    # Train
    print("\n" + "="*70)
    print("Starting training...")
    print("="*70)
    print(f"Max epochs: {config['training']['epochs']}")
    print(f"Early stopping patience: {config['training']['early_stopping_patience']}")
    print(f"Gradient clipping: {config['training']['gradient_clip']}")
    print("="*70 + "\n")
    
    trainer.fit(model, train_loader, val_loader)
    
    print("\n" + "="*70)
    print("Training complete!")
    print("="*70)
    print(f"Best model: {checkpoint_callback.best_model_path}")
    print(f"Best val_loss: {checkpoint_callback.best_model_score:.4f}")
    
    print("\nTo monitor training:")
    print("  tensorboard --logdir logs/")
    print("\nTo evaluate model:")
    print(f"  python src/evaluate.py --model {checkpoint_callback.best_model_path}")

if __name__ == "__main__":
    main()
