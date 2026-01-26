"""
Training script for Multi-Organ Deterioration Prediction
Uses PyTorch Lightning for clean training loops
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
import numpy as np
from typing import Dict, Tuple
import yaml
from pathlib import Path

from model import get_model
from utils import compute_metrics


class ICUDataset(Dataset):
    """PyTorch Dataset for ICU temporal data"""
    
    def __init__(self, X: np.ndarray, y: np.ndarray, metadata: list = None):
        """
        Args:
            X: [num_samples, seq_len, num_features]
            y: [num_samples, num_organs]
            metadata: list of dicts with metadata
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.metadata = metadata if metadata is not None else [{}] * len(X)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return {
            'features': self.X[idx],
            'labels': self.y[idx],
            'metadata': self.metadata[idx]
        }


class MultiOrganPredictionModule(pl.LightningModule):
    """PyTorch Lightning module for training"""
    
    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters(config)
        self.config = config
        
        # Build model
        self.model = get_model(config['model'])
        
        # Loss function
        self.criterion = self._get_loss_function()
        
        # Metrics storage
        self.training_step_outputs = []
        self.validation_step_outputs = []
        
    def _get_loss_function(self):
        """Get loss function with class weights if specified"""
        loss_type = self.config['training'].get('loss', 'bce')
        
        if loss_type == 'weighted_bce':
            # Placeholder - would compute from data
            pos_weight = torch.ones(5)  # One per organ
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            return nn.BCELoss()
    
    def forward(self, x):
        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        """Single training step"""
        features = batch['features']
        labels = batch['labels']
        
        # Forward pass
        predictions, attention_weights = self.model(features)
        
        # Compute loss for each organ
        total_loss = 0
        organ_losses = {}
        
        organ_names = list(predictions.keys())
        for i, organ_name in enumerate(organ_names):
            organ_pred = predictions[organ_name]
            organ_label = labels[:, i]
            
            # BCE loss expects logits, but our model outputs sigmoid
            # So we use BCELoss instead of BCEWithLogitsLoss
            loss = nn.functional.binary_cross_entropy(
                organ_pred, organ_label
            )
            
            organ_losses[f'train_loss_{organ_name}'] = loss
            total_loss += loss
        
        # Average loss across organs
        total_loss = total_loss / len(organ_names)
        
        # Log losses
        self.log('train_loss', total_loss, prog_bar=True)
        for organ, loss in organ_losses.items():
            self.log(organ, loss)
        
        # Store outputs
        self.training_step_outputs.append({
            'loss': total_loss,
            'predictions': {k: v.detach() for k, v in predictions.items()},
            'labels': labels.detach()
        })
        
        return total_loss
    
    def validation_step(self, batch, batch_idx):
        """Single validation step"""
        features = batch['features']
        labels = batch['labels']
        
        # Forward pass
        predictions, attention_weights = self.model(features)
        
        # Compute loss
        total_loss = 0
        organ_losses = {}
        
        organ_names = list(predictions.keys())
        for i, organ_name in enumerate(organ_names):
            organ_pred = predictions[organ_name]
            organ_label = labels[:, i]
            
            loss = nn.functional.binary_cross_entropy(
                organ_pred, organ_label
            )
            
            organ_losses[f'val_loss_{organ_name}'] = loss
            total_loss += loss
        
        total_loss = total_loss / len(organ_names)
        
        # Log losses
        self.log('val_loss', total_loss, prog_bar=True)
        for organ, loss in organ_losses.items():
            self.log(organ, loss)
        
        # Store outputs
        self.validation_step_outputs.append({
            'loss': total_loss,
            'predictions': {k: v.detach() for k, v in predictions.items()},
            'labels': labels.detach()
        })
        
        return total_loss
    
    def on_train_epoch_end(self):
        """Compute epoch-level metrics for training"""
        if len(self.training_step_outputs) == 0:
            return
        
        # Aggregate predictions and labels
        all_preds = {organ: [] for organ in self.training_step_outputs[0]['predictions'].keys()}
        all_labels = []
        
        for output in self.training_step_outputs:
            for organ, pred in output['predictions'].items():
                all_preds[organ].append(pred.cpu().numpy())
            all_labels.append(output['labels'].cpu().numpy())
        
        # Concatenate
        for organ in all_preds:
            all_preds[organ] = np.concatenate(all_preds[organ])
        all_labels = np.concatenate(all_labels)
        
        # Compute metrics
        metrics = self._compute_epoch_metrics(all_preds, all_labels, prefix='train')
        
        for metric_name, value in metrics.items():
            self.log(metric_name, value)
        
        # Clear outputs
        self.training_step_outputs.clear()
    
    def on_validation_epoch_end(self):
        """Compute epoch-level metrics for validation"""
        if len(self.validation_step_outputs) == 0:
            return
        
        # Aggregate predictions and labels
        all_preds = {organ: [] for organ in self.validation_step_outputs[0]['predictions'].keys()}
        all_labels = []
        
        for output in self.validation_step_outputs:
            for organ, pred in output['predictions'].items():
                all_preds[organ].append(pred.cpu().numpy())
            all_labels.append(output['labels'].cpu().numpy())
        
        # Concatenate
        for organ in all_preds:
            all_preds[organ] = np.concatenate(all_preds[organ])
        all_labels = np.concatenate(all_labels)
        
        # Compute metrics
        metrics = self._compute_epoch_metrics(all_preds, all_labels, prefix='val')
        
        for metric_name, value in metrics.items():
            self.log(metric_name, value)
        
        # Clear outputs
        self.validation_step_outputs.clear()
    
    def _compute_epoch_metrics(self, predictions: dict, labels: np.ndarray, prefix: str) -> dict:
        """Compute metrics for the epoch"""
        from sklearn.metrics import roc_auc_score, average_precision_score
        
        metrics = {}
        organ_names = list(predictions.keys())
        
        for i, organ_name in enumerate(organ_names):
            y_true = labels[:, i]
            y_pred = predictions[organ_name]
            
            try:
                auroc = roc_auc_score(y_true, y_pred)
                auprc = average_precision_score(y_true, y_pred)
                
                metrics[f'{prefix}_auroc_{organ_name}'] = auroc
                metrics[f'{prefix}_auprc_{organ_name}'] = auprc
            except:
                # Handle case where all labels are same class
                pass
        
        # Average metrics
        auroc_scores = [v for k, v in metrics.items() if 'auroc' in k]
        if auroc_scores:
            metrics[f'{prefix}_auroc_avg'] = np.mean(auroc_scores)
        
        return metrics
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler"""
        optimizer_name = self.config['training'].get('optimizer', 'AdamW')
        lr = self.config['training']['learning_rate']
        weight_decay = self.config['training'].get('weight_decay', 0.0001)
        
        if optimizer_name == 'AdamW':
            optimizer = optim.AdamW(
                self.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'Adam':
            optimizer = optim.Adam(
                self.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        
        # Learning rate scheduler
        scheduler_name = self.config['training'].get('scheduler', 'ReduceLROnPlateau')
        
        if scheduler_name == 'ReduceLROnPlateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=0.5,
                patience=self.config['training'].get('scheduler_patience', 5),
                verbose=True
            )
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'monitor': 'val_loss'
                }
            }
        else:
            return optimizer


def train_model(config: dict, data_path: str):
    """
    Main training function
    
    Args:
        config: configuration dictionary
        data_path: path to preprocessed data
    """
    
    # Set random seeds
    pl.seed_everything(config['data']['random_seed'])
    
    # Load preprocessed data
    print(f"Loading data from {data_path}")
    data = {}
    data_path = Path(data_path)
    
    for npy_file in data_path.glob("*.npy"):
        key = npy_file.stem
        data[key] = np.load(npy_file)
    
    # Create datasets
    train_dataset = ICUDataset(
        data['X_train'],
        data['y_train'],
        data.get('meta_train')
    )
    val_dataset = ICUDataset(
        data['X_val'],
        data['y_val'],
        data.get('meta_val')
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Update config with actual input dimension
    config['model']['input_dim'] = data['X_train'].shape[-1]
    
    # Initialize model
    model = MultiOrganPredictionModule(config)
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=config['experiment']['checkpoint_dir'],
        filename='multi-organ-{epoch:02d}-{val_loss:.3f}',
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
    
    # Logger
    logger = TensorBoardLogger(
        save_dir=config['experiment']['log_dir'],
        name=config['experiment']['name']
    )
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=config['training']['epochs'],
        accelerator='auto',
        devices=1,
        callbacks=[checkpoint_callback, early_stopping],
        logger=logger,
        gradient_clip_val=config['training'].get('gradient_clip', 1.0),
        log_every_n_steps=10,
        deterministic=True
    )
    
    # Train
    print("Starting training...")
    trainer.fit(model, train_loader, val_loader)
    
    print(f"\nTraining complete!")
    print(f"Best model: {checkpoint_callback.best_model_path}")
    print(f"Best val_loss: {checkpoint_callback.best_model_score:.4f}")
    
    return model, trainer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/model_config.yaml')
    parser.add_argument('--data', type=str, default='data/preprocessed/')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Train
    model, trainer = train_model(config, args.data)
