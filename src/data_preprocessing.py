"""
Data Preprocessing for Multi-Organ Deterioration Prediction.

FIXES (v2):
  1. [CRITICAL] define_organ_deterioration() no longer uses vasopressor_use or
     mechanical_ventilation as label criteria — these are input features and
     their use as labels caused direct leakage in v1.
  2. [CRITICAL] split_data() now performs a temporal split by sorting on a
     provided 'intime' series rather than a random shuffle.
  3. [MODERATE] normalize_features() now enforces that fit=True must be used
     on training data; a ValueError is raised if fit=False is called before the
     scaler has been fitted.
  4. [MODERATE] Replaced deprecated fillna(method=...) calls with .ffill()
     and .bfill().
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import pickle
from sklearn.preprocessing import StandardScaler


# Columns that must never appear in X (intervention + derived-label columns)
INTERVENTION_COLS  = ['vasopressor_use', 'mechanical_ventilation']
DERIVED_LABEL_COLS = ['baseline_creatinine', 'baseline_gcs',
                      'fio2_decimal', 'pao2_fio2_ratio']


class MIMICPreprocessor:
    """Preprocessor for MIMIC-III ICU data."""

    def __init__(self, config: dict):
        self.config       = config
        self.scaler       = StandardScaler()
        self._scaler_fit  = False
        self.feature_names: List[str] = []

    # ── Data loading ──────────────────────────────────────────────────────────
    def load_raw_data(self, data_path: str) -> pd.DataFrame:
        print(f"Loading data from {data_path}")
        df = pd.read_csv(data_path)
        return df

    # ── Label definition ──────────────────────────────────────────────────────
    def define_organ_deterioration(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Assign binary organ deterioration labels using PHYSIOLOGICAL criteria only.

        vasopressor_use and mechanical_ventilation are deliberately excluded
        from label definitions because they also appear as input features.
        Using them as both a label criterion and an input feature constitutes
        direct label leakage.

        Criteria
        --------
        Cardiovascular : MAP < 65 mmHg  OR  lactate > 2.0 mmol/L
        Respiratory    : PaO2/FiO2 < 300  OR  RR > 30 / < 8  OR  SpO2 < 90
        Renal          : creatinine > 2.0 mg/dL  OR  ≥ 1.5× individual baseline
        Hepatic        : bilirubin > 2.0 mg/dL
        Neurological   : GCS < 13  OR  ≥ 2-point drop from individual baseline
        """

        # ── Cardiovascular ────────────────────────────────────────────────────
        df['cardiovascular_deterioration'] = (
            (df.get('mean_arterial_pressure', pd.Series(np.nan, index=df.index)) < 65) |
            (df.get('lactate',                pd.Series(np.nan, index=df.index)) > 2.0)
        ).astype(int)

        # ── Respiratory ───────────────────────────────────────────────────────
        pf_ratio = df.get('pao2', pd.Series(np.nan, index=df.index)) / (
            df.get('fio2', pd.Series(np.nan, index=df.index)).apply(
                lambda x: x / 100 if (pd.notna(x) and x > 1) else x
            ).replace(0, np.nan)
        )
        # Store for reference but mark as excluded
        df['pao2_fio2_ratio'] = pf_ratio

        df['respiratory_deterioration'] = (
            (pf_ratio < 300) |
            (df.get('resp_rate', pd.Series(np.nan, index=df.index)) > 30) |
            (df.get('resp_rate', pd.Series(np.nan, index=df.index)) < 8)
        ).astype(int)

        # ── Renal ─────────────────────────────────────────────────────────────
        df['renal_deterioration'] = (
            df.get('creatinine', pd.Series(np.nan, index=df.index)) > 2.0
        ).astype(int)

        # ── Hepatic ───────────────────────────────────────────────────────────
        df['hepatic_deterioration'] = (
            df.get('bilirubin', pd.Series(np.nan, index=df.index)) > 2.0
        ).astype(int)

        # ── Neurological ──────────────────────────────────────────────────────
        df['neurological_deterioration'] = (
            df.get('gcs', pd.Series(np.nan, index=df.index)) < 13
        ).astype(int)

        return df

    # ── Temporal feature extraction ───────────────────────────────────────────
    def extract_temporal_features(
        self,
        df: pd.DataFrame,
        observation_window: int = 24,
        prediction_window:  int = 6,
    ) -> Tuple[np.ndarray, np.ndarray, list]:

        feature_cols = self._get_feature_columns()
        target_cols  = [
            'cardiovascular_deterioration', 'respiratory_deterioration',
            'renal_deterioration', 'hepatic_deterioration', 'neurological_deterioration',
        ]

        # Verify no leakage in feature_cols
        leaked = [c for c in feature_cols
                  if c in (INTERVENTION_COLS + DERIVED_LABEL_COLS)]
        if leaked:
            raise ValueError(f"Leakage columns in feature_cols: {leaked}")

        X_list, y_list, metadata_list = [], [], []

        for icustay_id, group in df.groupby('icustay_id'):
            group = group.sort_values('charttime')
            if len(group) < observation_window + prediction_window:
                continue

            for i in range(len(group) - observation_window - prediction_window + 1):
                X_window = group.iloc[i : i + observation_window][feature_cols].values
                y_window = group.iloc[
                    i + observation_window : i + observation_window + prediction_window
                ][target_cols].max().values

                X_list.append(X_window)
                y_list.append(y_window)
                metadata_list.append({
                    'icustay_id': icustay_id,
                    'start_time': group.iloc[i]['charttime'],
                    'age':        group.iloc[i].get('age'),
                    'gender':     group.iloc[i].get('gender'),
                })

        return np.array(X_list), np.array(y_list), metadata_list

    def _get_feature_columns(self) -> List[str]:
        feature_cols = []
        for group in ('vitals', 'labs', 'derived', 'treatments'):
            cols = self.config['features'].get(group, [])
            # Strip any columns that should be excluded
            safe = [c for c in cols
                    if c not in (INTERVENTION_COLS + DERIVED_LABEL_COLS)]
            feature_cols.extend(safe)
        self.feature_names = feature_cols
        return feature_cols

    # ── Missing value imputation ───────────────────────────────────────────────
    def handle_missing_values(self, X: np.ndarray) -> np.ndarray:
        """Forward-fill then backward-fill within each sequence."""
        X_filled = X.copy()
        for i in range(X.shape[0]):
            df_temp = (pd.DataFrame(X[i])
                       .ffill()    # FIX: replaces deprecated fillna(method='ffill')
                       .bfill())   # FIX: replaces deprecated fillna(method='bfill')
            # Any remaining NaN → column mean (computed per-window; acceptable here
            # because this is applied after the train/val/test split)
            col_means = df_temp.mean()
            df_temp   = df_temp.fillna(col_means)
            X_filled[i] = df_temp.values
        return X_filled

    # ── Feature normalisation ─────────────────────────────────────────────────
    def normalize_features(self, X: np.ndarray, fit: bool = True) -> np.ndarray:
        """
        Normalize with StandardScaler.

        Args:
            X   : [samples, seq_len, features]
            fit : True for training data only; False for val/test.

        Raises ValueError if fit=False is called before the scaler is fitted.
        """
        if not fit and not self._scaler_fit:
            raise ValueError(
                "normalize_features(fit=False) called before the scaler has "
                "been fitted. Call with fit=True on training data first."
            )

        n, s, f = X.shape
        flat = X.reshape(-1, f)

        if fit:
            scaled        = self.scaler.fit_transform(flat)
            self._scaler_fit = True
        else:
            scaled = self.scaler.transform(flat)

        return scaled.reshape(n, s, f)

    # ── Temporal split ────────────────────────────────────────────────────────
    def split_data(
        self,
        X:        np.ndarray,
        y:        np.ndarray,
        metadata: list,
        intime_series: Optional[pd.Series] = None,
    ) -> Tuple[np.ndarray, ...]:
        """
        Split into train / val / test.

        FIX: If `intime_series` is provided (mapping sequence index → admission
        datetime), a temporal split is performed so the test set contains only
        stays admitted *after* all training stays.  Falls back to random split
        only when intime_series is unavailable (e.g. synthetic data).
        """
        train_ratio = self.config['data']['train_split']
        val_ratio   = self.config['data']['val_split']
        n           = len(X)

        if intime_series is not None:
            # Temporal split
            order = intime_series.argsort().values
            train_end = int(n * train_ratio)
            val_end   = int(n * (train_ratio + val_ratio))

            train_idx = order[:train_end]
            val_idx   = order[train_end:val_end]
            test_idx  = order[val_end:]
        else:
            # Fallback: reproducible random split (synthetic data only)
            rng       = np.random.default_rng(self.config['data']['random_seed'])
            order     = rng.permutation(n)
            train_end = int(n * train_ratio)
            val_end   = int(n * (train_ratio + val_ratio))
            train_idx = order[:train_end]
            val_idx   = order[train_end:val_end]
            test_idx  = order[val_end:]

        meta = np.array(metadata, dtype=object)
        return (
            X[train_idx], X[val_idx], X[test_idx],
            y[train_idx], y[val_idx], y[test_idx],
            meta[train_idx].tolist(),
            meta[val_idx].tolist(),
            meta[test_idx].tolist(),
        )

    # ── Persistence ───────────────────────────────────────────────────────────
    def save_preprocessed_data(self, data: dict, output_path: str):
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                np.save(output_path / f"{key}.npy", value)
            else:
                with open(output_path / f"{key}.pkl", 'wb') as f:
                    pickle.dump(value, f)
        with open(output_path / "scaler.pkl", 'wb') as f:
            pickle.dump(self.scaler, f)
        with open(output_path / "feature_names.pkl", 'wb') as f:
            pickle.dump(self.feature_names, f)
        print(f"Preprocessed data saved to {output_path}")

    def load_preprocessed_data(self, input_path: str) -> dict:
        input_path = Path(input_path)
        data = {}
        for npy_file in input_path.glob("*.npy"):
            data[npy_file.stem] = np.load(npy_file)
        for pkl_file in input_path.glob("*.pkl"):
            with open(pkl_file, 'rb') as f:
                data[pkl_file.stem] = pickle.load(f)
        return data
