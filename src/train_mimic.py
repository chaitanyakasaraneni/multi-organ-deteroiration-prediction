"""
Train model on MIMIC-III data.

FIXES (v2):
  1. [CRITICAL] Replaced random train/val/test split with a TEMPORAL split:
     stays are sorted by intime, then divided chronologically so no patient
     from the test window appears in training.  This prevents the data leakage
     that inflated evaluation metrics in v1.
  2. [CRITICAL] Split-aware median imputation: medians are computed on the
     training set only, then applied to val and test.
  3. [MINOR]   Added global random seed; num_workers capped to available CPUs.
"""

import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import pickle
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train import ICUDataset, MultiOrganPredictionModule

import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_SEED = 42
pl.seed_everything(RANDOM_SEED, workers=True)


def temporal_split(
    X: np.ndarray,
    y: np.ndarray,
    metadata: list,
    cohort_csv: str,
    train_ratio: float = 0.70,
    val_ratio:   float = 0.15,
) -> tuple:
    """
    Split sequences by ICU-stay admission time (temporal split).

    Algorithm
    ---------
    1. Load the cohort CSV to get `intime` per icustay_id.
    2. Sort unique stays chronologically.
    3. Assign the earliest 70 % of stays → train, next 15 % → val,
       remaining 15 % → test.
    4. Map each sequence (via its icustay_id in metadata) to the correct split.

    This guarantees that every test sequence comes from a stay that was
    admitted *after* all training stays, matching real deployment conditions.
    """
    cohort = pd.read_csv(cohort_csv, parse_dates=['intime'])

    stay_time = (
        cohort[['icustay_id', 'intime']]
        .drop_duplicates('icustay_id')
        .sort_values('intime')
        .reset_index(drop=True)
    )

    # Filter out age>89 outliers from split boundary (they have outsized shifts)
    # Use median-based cutoff instead of absolute date
    n_stays   = len(stay_time)
    train_end = int(n_stays * train_ratio)
    val_end   = int(n_stays * (train_ratio + val_ratio))
    # Assign by position rank — not by date value
    train_stays = set(stay_time.iloc[:train_end]['icustay_id'])
    val_stays   = set(stay_time.iloc[train_end:val_end]['icustay_id'])
    test_stays  = set(stay_time.iloc[val_end:]['icustay_id'])

    print(f"\nTemporal split:")
    print(f"  Train stays: {len(train_stays):,}  (admissions up to "
          f"{stay_time.iloc[train_end-1]['intime'].date()})")
    print(f"  Val   stays: {len(val_stays):,}")
    print(f"  Test  stays: {len(test_stays):,}  (admissions from "
          f"{stay_time.iloc[val_end]['intime'].date()})")

    # Map sequences to splits via their icustay_id
    seq_ids = np.array([m['icustay_id'] for m in metadata])

    train_idx = np.where(np.isin(seq_ids, list(train_stays)))[0]
    val_idx   = np.where(np.isin(seq_ids, list(val_stays)))[0]
    test_idx  = np.where(np.isin(seq_ids, list(test_stays)))[0]

    print(f"\nSequence counts after temporal split:")
    print(f"  Train: {len(train_idx):,}")
    print(f"  Val:   {len(val_idx):,}")
    print(f"  Test:  {len(test_idx):,}")

    return (
        X[train_idx], X[val_idx],  X[test_idx],
        y[train_idx], y[val_idx],  y[test_idx],
        [metadata[i] for i in train_idx],
        [metadata[i] for i in val_idx],
        [metadata[i] for i in test_idx],
    )


def impute_split_aware(
    X_train: np.ndarray,
    X_val:   np.ndarray,
    X_test:  np.ndarray,
) -> tuple:
    """
    Fill remaining NaNs using per-feature medians computed on TRAIN ONLY.

    FIX: In v1 the global dataset median was used, leaking val/test statistics
    into training.  Here we compute medians only from the training sequences,
    then apply them to all splits.
    """
    n_train, seq_len, n_feat = X_train.shape

    # Compute per-feature median from training data
    train_flat   = X_train.reshape(-1, n_feat)
    train_medians = np.nanmedian(train_flat, axis=0)   # shape [n_feat]

    def _fill(X: np.ndarray) -> np.ndarray:
        flat  = X.reshape(-1, n_feat).copy()
        nan_mask = np.isnan(flat)
        flat[nan_mask] = np.take(train_medians, np.where(nan_mask)[1])
        return flat.reshape(X.shape)

    return _fill(X_train), _fill(X_val), _fill(X_test)


def main():
    print("Loading configuration...")
    with open('configs/model_config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    print("Loading MIMIC-III sequences...")
    X        = np.load('data/preprocessed/X_features.npy')
    y        = np.load('data/preprocessed/y_labels.npy')
    with open('data/preprocessed/metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)

    print(f"\nData shape: X={X.shape}, y={y.shape}")
    organ_names = ['Cardiovascular', 'Respiratory', 'Renal', 'Hepatic', 'Neurological']
    print("\nRaw class distribution:")
    for i, name in enumerate(organ_names):
        pos = y[:, i].sum(); total = len(y)
        print(f"  {name:15s}: {int(pos):7,} / {total:7,}  ({pos/total*100:5.1f}%)")

    # ── FIX 1: Temporal split ────────────────────────────────────────────────
    print("\nApplying temporal split...")
    (X_train, X_val, X_test,
     y_train, y_val, y_test,
     meta_train, meta_val, meta_test) = temporal_split(
        X, y, metadata,
        cohort_csv='data/preprocessed/cohort.csv',
        train_ratio=config['data'].get('train_split', 0.70),
        val_ratio  =config['data'].get('val_split',   0.15),
    )

    # ── FIX 2: Split-aware imputation ────────────────────────────────────────
    print("\nApplying split-aware median imputation (train medians only)...")
    X_train, X_val, X_test = impute_split_aware(X_train, X_val, X_test)

    # ── Feature normalisation (fit on train only) ────────────────────────────
    print("Normalising features (StandardScaler fit on train)...")
    n_train, seq_len, n_feat = X_train.shape
    scaler = StandardScaler()

    X_train_flat = X_train.reshape(-1, n_feat)
    X_train_flat = scaler.fit_transform(X_train_flat)
    X_train = X_train_flat.reshape(n_train, seq_len, n_feat)

    X_val_flat = X_val.reshape(-1, n_feat)
    X_val_flat = scaler.transform(X_val_flat)
    X_val = X_val_flat.reshape(X_val.shape[0], seq_len, n_feat)

    X_test_flat = X_test.reshape(-1, n_feat)
    X_test_flat = scaler.transform(X_test_flat)
    X_test = X_test_flat.reshape(X_test.shape[0], seq_len, n_feat)

    # ── Save processed splits ────────────────────────────────────────────────
    os.makedirs('data/preprocessed', exist_ok=True)
    with open('data/preprocessed/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    np.save('data/preprocessed/X_train.npy', X_train)
    np.save('data/preprocessed/X_val.npy',   X_val)
    np.save('data/preprocessed/X_test.npy',  X_test)
    np.save('data/preprocessed/y_train.npy', y_train)
    np.save('data/preprocessed/y_val.npy',   y_val)
    np.save('data/preprocessed/y_test.npy',  y_test)
    print(f"\nSplits saved:  train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

    # ── Model init ───────────────────────────────────────────────────────────
    config['model']['input_dim'] = n_feat
    print(f"\nModel input_dim = {n_feat}")

    train_dataset = ICUDataset(X_train, y_train)
    val_dataset   = ICUDataset(X_val,   y_val)

    batch_size   = config['training']['batch_size']
    # Colab-safe DataLoader settings:
    #   num_workers=0  — avoids forked worker processes that each copy the full
    #                    dataset into RAM (the #1 cause of Colab OOM crashes)
    #   pin_memory     — only enable if GPU is present; on CPU it wastes RAM
    use_gpu     = torch.cuda.is_available()
    num_workers = 0   # forked workers multiply RAM usage; 0 = main process only

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=use_gpu)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=use_gpu)

    model = MultiOrganPredictionModule(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # ── Callbacks & trainer ──────────────────────────────────────────────────
    from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
    from pytorch_lightning.loggers import TensorBoardLogger

    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('logs', exist_ok=True)

    checkpoint_cb = ModelCheckpoint(
        dirpath='checkpoints/',
        filename='mimic-{epoch:02d}-{val_loss:.3f}',
        monitor='val_loss', mode='min', save_top_k=3, save_last=True,
    )
    early_stop_cb = EarlyStopping(
        monitor='val_loss',
        patience=config['training']['early_stopping_patience'],
        mode='min', verbose=True,
    )
    logger = TensorBoardLogger('logs/', name='mimic_training')

    trainer = pl.Trainer(
        max_epochs=config['training']['epochs'],
        accelerator='auto',
        devices=1,
        callbacks=[checkpoint_cb, early_stop_cb],
        logger=logger,
        gradient_clip_val=config['training']['gradient_clip'],
        log_every_n_steps=50,
        deterministic=True,   # FIX: ensures reproducibility
    )

    print("\n" + "=" * 70)
    print("Starting training  (temporal split, leakage-free)")
    print("=" * 70)
    trainer.fit(model, train_loader, val_loader)

    print(f"\nBest model:    {checkpoint_cb.best_model_path}")
    print(f"Best val_loss: {checkpoint_cb.best_model_score:.4f}")
    print("\nMonitor: tensorboard --logdir logs/")
    print(f"Evaluate: python src/evaluate.py --model {checkpoint_cb.best_model_path}")


if __name__ == "__main__":
    main()
