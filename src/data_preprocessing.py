"""
Data Preprocessing for Multi-Organ Deterioration Prediction
Handles MIMIC-III data extraction, cleaning, and feature engineering
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class MIMICPreprocessor:
    """Preprocessor for MIMIC-III ICU data"""
    
    def __init__(self, config: dict):
        self.config = config
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def load_raw_data(self, data_path: str) -> pd.DataFrame:
        """
        Load raw MIMIC-III data
        In practice, this would query MIMIC-III database
        For now, assumes preprocessed CSV
        """
        # This is a placeholder - actual implementation would query MIMIC-III
        # using SQL or use preprocessed data
        print(f"Loading data from {data_path}")
        
        # Example structure of expected data
        # Columns: subject_id, hadm_id, icustay_id, charttime, feature1, feature2, ...
        df = pd.read_csv(data_path)
        return df
    
    def define_organ_deterioration(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Define organ deterioration labels based on clinical criteria
        
        Criteria:
        - Cardiovascular: MAP < 65 mmHg OR vasopressor use OR lactate > 2
        - Respiratory: PaO2/FiO2 < 300 OR mechanical ventilation
        - Renal: Creatinine > 2.0 mg/dL OR urine output < 0.5 mL/kg/hr
        - Hepatic: Bilirubin > 2.0 mg/dL
        - Neurological: GCS < 13
        """
        
        # Cardiovascular deterioration
        df['cardiovascular_deterioration'] = (
            (df['mean_arterial_pressure'] < 65) |
            (df['vasopressor_use'] == 1) |
            (df['lactate'] > 2.0)
        ).astype(int)
        
        # Respiratory deterioration
        df['pao2_fio2_ratio'] = df['pao2'] / (df['fio2'] / 100)
        df['respiratory_deterioration'] = (
            (df['pao2_fio2_ratio'] < 300) |
            (df['mechanical_ventilation'] == 1)
        ).astype(int)
        
        # Renal deterioration
        df['renal_deterioration'] = (
            (df['creatinine'] > 2.0) |
            (df['urine_output'] < 0.5)
        ).astype(int)
        
        # Hepatic deterioration
        df['hepatic_deterioration'] = (df['bilirubin'] > 2.0).astype(int)
        
        # Neurological deterioration
        df['neurological_deterioration'] = (df['gcs'] < 13).astype(int)
        
        return df
    
    def extract_temporal_features(
        self,
        df: pd.DataFrame,
        observation_window: int = 24,
        prediction_window: int = 6
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract temporal sequences for training
        
        Args:
            df: DataFrame with time-series data
            observation_window: hours of observation (input)
            prediction_window: hours ahead to predict (target)
            
        Returns:
            X: [num_samples, seq_len, num_features]
            y: [num_samples, num_organs]
            metadata: [num_samples, metadata_features]
        """
        
        feature_cols = self._get_feature_columns()
        target_cols = [
            'cardiovascular_deterioration',
            'respiratory_deterioration',
            'renal_deterioration',
            'hepatic_deterioration',
            'neurological_deterioration'
        ]
        
        # Group by ICU stay
        grouped = df.groupby('icustay_id')
        
        X_list = []
        y_list = []
        metadata_list = []
        
        for icustay_id, group in grouped:
            group = group.sort_values('charttime')
            
            # Ensure minimum length
            if len(group) < observation_window + prediction_window:
                continue
            
            # Create sliding windows
            for i in range(len(group) - observation_window - prediction_window + 1):
                # Input: observation window
                X_window = group.iloc[i:i+observation_window][feature_cols].values
                
                # Target: any deterioration in prediction window
                y_window = group.iloc[
                    i+observation_window:i+observation_window+prediction_window
                ][target_cols].max().values
                
                # Metadata
                metadata = {
                    'icustay_id': icustay_id,
                    'start_time': group.iloc[i]['charttime'],
                    'age': group.iloc[i]['age'],
                    'gender': group.iloc[i]['gender']
                }
                
                X_list.append(X_window)
                y_list.append(y_window)
                metadata_list.append(metadata)
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        return X, y, metadata_list
    
    def _get_feature_columns(self) -> List[str]:
        """Define feature columns based on config"""
        feature_cols = []
        
        # Vital signs
        vitals = self.config['features'].get('vitals', [])
        feature_cols.extend(vitals)
        
        # Lab values
        labs = self.config['features'].get('labs', [])
        feature_cols.extend(labs)
        
        # Derived features
        derived = self.config['features'].get('derived', [])
        feature_cols.extend(derived)
        
        # Treatment indicators
        treatments = self.config['features'].get('treatments', [])
        feature_cols.extend(treatments)
        
        self.feature_names = feature_cols
        return feature_cols
    
    def handle_missing_values(self, X: np.ndarray) -> np.ndarray:
        """
        Handle missing values using forward fill and mean imputation
        
        Strategy:
        1. Forward fill within each sequence (carry forward last observation)
        2. Backward fill for leading NaNs
        3. Fill remaining with feature mean
        """
        X_filled = X.copy()
        
        for i in range(X.shape[0]):  # For each sample
            # Forward fill
            df_temp = pd.DataFrame(X[i])
            df_temp = df_temp.fillna(method='ffill')
            # Backward fill
            df_temp = df_temp.fillna(method='bfill')
            # Mean fill
            df_temp = df_temp.fillna(df_temp.mean())
            
            X_filled[i] = df_temp.values
        
        return X_filled
    
    def normalize_features(self, X: np.ndarray, fit: bool = True) -> np.ndarray:
        """
        Normalize features using StandardScaler
        
        Args:
            X: [num_samples, seq_len, num_features]
            fit: whether to fit the scaler (True for train, False for val/test)
        """
        num_samples, seq_len, num_features = X.shape
        
        # Reshape for scaling: [num_samples * seq_len, num_features]
        X_reshaped = X.reshape(-1, num_features)
        
        if fit:
            X_scaled = self.scaler.fit_transform(X_reshaped)
        else:
            X_scaled = self.scaler.transform(X_reshaped)
        
        # Reshape back
        X_scaled = X_scaled.reshape(num_samples, seq_len, num_features)
        
        return X_scaled
    
    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        metadata: List[dict]
    ) -> Tuple[np.ndarray, ...]:
        """Split data into train/val/test sets"""
        
        train_ratio = self.config['data']['train_split']
        val_ratio = self.config['data']['val_split']
        random_seed = self.config['data']['random_seed']
        
        # First split: train vs (val + test)
        X_train, X_temp, y_train, y_temp, meta_train, meta_temp = train_test_split(
            X, y, metadata,
            test_size=(1 - train_ratio),
            random_state=random_seed,
            stratify=y[:, 0]  # Stratify on cardiovascular deterioration
        )
        
        # Second split: val vs test
        val_test_ratio = val_ratio / (val_ratio + (1 - train_ratio - val_ratio))
        X_val, X_test, y_val, y_test, meta_val, meta_test = train_test_split(
            X_temp, y_temp, meta_temp,
            test_size=(1 - val_test_ratio),
            random_state=random_seed,
            stratify=y_temp[:, 0]
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test, meta_train, meta_val, meta_test
    
    def save_preprocessed_data(self, data: dict, output_path: str):
        """Save preprocessed data to disk"""
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save numpy arrays
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                np.save(output_path / f"{key}.npy", value)
            else:
                with open(output_path / f"{key}.pkl", 'wb') as f:
                    pickle.dump(value, f)
        
        # Save scaler
        with open(output_path / "scaler.pkl", 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save feature names
        with open(output_path / "feature_names.pkl", 'wb') as f:
            pickle.dump(self.feature_names, f)
        
        print(f"Preprocessed data saved to {output_path}")
    
    def load_preprocessed_data(self, input_path: str) -> dict:
        """Load preprocessed data from disk"""
        input_path = Path(input_path)
        
        data = {}
        
        # Load numpy arrays
        for npy_file in input_path.glob("*.npy"):
            key = npy_file.stem
            data[key] = np.load(npy_file)
        
        # Load pickle files
        for pkl_file in input_path.glob("*.pkl"):
            key = pkl_file.stem
            with open(pkl_file, 'rb') as f:
                data[key] = pickle.load(f)
        
        return data
    
    def preprocess_pipeline(self, raw_data_path: str, output_path: str):
        """
        Complete preprocessing pipeline
        
        Steps:
        1. Load raw data
        2. Define organ deterioration labels
        3. Extract temporal features
        4. Handle missing values
        5. Normalize features
        6. Split into train/val/test
        7. Save processed data
        """
        
        print("Starting preprocessing pipeline...")
        
        # Load raw data
        df = self.load_raw_data(raw_data_path)
        print(f"Loaded {len(df)} records")
        
        # Define labels
        df = self.define_organ_deterioration(df)
        print("Defined organ deterioration labels")
        
        # Extract temporal features
        X, y, metadata = self.extract_temporal_features(
            df,
            observation_window=self.config['data']['observation_window'],
            prediction_window=self.config['data']['prediction_window']
        )
        print(f"Extracted {len(X)} temporal sequences")
        print(f"Input shape: {X.shape}, Target shape: {y.shape}")
        
        # Handle missing values
        X = self.handle_missing_values(X)
        print("Handled missing values")
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test, meta_train, meta_val, meta_test = \
            self.split_data(X, y, metadata)
        
        # Normalize features (fit on train only)
        X_train = self.normalize_features(X_train, fit=True)
        X_val = self.normalize_features(X_val, fit=False)
        X_test = self.normalize_features(X_test, fit=False)
        print("Normalized features")
        
        # Prepare data dictionary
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
        
        # Save
        self.save_preprocessed_data(data, output_path)
        
        print("\nPreprocessing complete!")
        print(f"Train set: {len(X_train)} samples")
        print(f"Val set: {len(X_val)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        # Print class distribution
        print("\nClass distribution (train set):")
        organ_names = ['Cardiovascular', 'Respiratory', 'Renal', 'Hepatic', 'Neurological']
        for i, organ in enumerate(organ_names):
            pos_rate = y_train[:, i].mean()
            print(f"  {organ}: {pos_rate:.2%} positive")
        
        return data


def create_synthetic_data(num_samples: int = 1000, seq_len: int = 24, num_features: int = 30):
    """
    Create synthetic data for testing
    Use this for initial development before MIMIC-III access
    """
    print(f"Creating synthetic data: {num_samples} samples")
    
    X = np.random.randn(num_samples, seq_len, num_features)
    
    # Add some temporal patterns
    for i in range(num_samples):
        trend = np.linspace(0, 1, seq_len)
        X[i, :, 0] += trend * np.random.randn()
    
    # Create correlated labels with some temporal dependence
    y = np.zeros((num_samples, 5))
    
    # Cardiovascular ~ mean of first feature
    y[:, 0] = (X[:, :, 0].mean(axis=1) > 0.2).astype(int)
    
    # Respiratory ~ variance of second feature
    y[:, 1] = (X[:, :, 1].std(axis=1) > 1.2).astype(int)
    
    # Renal ~ combination
    y[:, 2] = ((X[:, :, 2].mean(axis=1) + X[:, :, 3].mean(axis=1)) > 0.5).astype(int)
    
    # Hepatic and Neurological ~ random with some correlation
    y[:, 3] = np.random.binomial(1, 0.15, num_samples)
    y[:, 4] = np.logical_or(y[:, 0], np.random.binomial(1, 0.2, num_samples)).astype(int)
    
    metadata = [{'icustay_id': i, 'age': np.random.randint(18, 90)} for i in range(num_samples)]
    
    print(f"Synthetic data created. Shapes: X={X.shape}, y={y.shape}")
    print("\nClass distribution:")
    organ_names = ['Cardiovascular', 'Respiratory', 'Renal', 'Hepatic', 'Neurological']
    for i, organ in enumerate(organ_names):
        print(f"  {organ}: {y[:, i].mean():.2%}")
    
    return X, y, metadata


if __name__ == "__main__":
    # Test with synthetic data
    import yaml
    
    with open('../configs/model_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create synthetic data
    X, y, metadata = create_synthetic_data(num_samples=1000)
    
    # Test preprocessor
    preprocessor = MIMICPreprocessor(config)
    
    # Split
    X_train, X_val, X_test, y_train, y_val, y_test, _, _, _ = preprocessor.split_data(X, y, metadata)
    
    # Normalize
    X_train = preprocessor.normalize_features(X_train, fit=True)
    X_val = preprocessor.normalize_features(X_val, fit=False)
    
    print(f"\nFinal shapes:")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_val: {X_val.shape}, y_val: {y_val.shape}")
    print(f"X_test: {X_test.shape}, y_test: {y_test.shape}")
