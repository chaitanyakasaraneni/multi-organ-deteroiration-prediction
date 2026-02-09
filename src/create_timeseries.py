"""
Create time-series sequences for model training
Fixed to work with actual extract_mimic_data.py output
"""

import pandas as pd
import numpy as np
from glob import glob
import os

def merge_all_features():
    """Merge vitals, labs, and other features"""
    
    print("Loading cohort...")
    cohort = pd.read_csv('data/preprocessed/cohort.csv')
    print(f"Cohort size: {len(cohort)} ICU stays")
    
    # Load and merge all vitals batches
    print("Loading vitals...")
    vital_files = sorted(glob('data/preprocessed/vitals_batch_*.csv'))
    if vital_files:
        vitals = pd.concat([pd.read_csv(f) for f in vital_files], ignore_index=True)
        print(f"Loaded {len(vitals)} vital sign records")
    else:
        print("Warning: No vitals files found")
        vitals = pd.DataFrame()
    
    # Load and merge all lab batches
    print("Loading labs...")
    lab_files = sorted(glob('data/preprocessed/labs_batch_*.csv'))
    if lab_files:
        labs = pd.concat([pd.read_csv(f) for f in lab_files], ignore_index=True)
        print(f"Loaded {len(labs)} lab records")
    else:
        print("Warning: No lab files found")
        labs = pd.DataFrame()
    
    # Create hour bins from hours_since_admission
    print("Creating hourly bins...")
    if not vitals.empty:
        vitals['hour_bin'] = vitals['hours_since_admission'].apply(lambda x: int(x) if pd.notna(x) else np.nan)
    
    if not labs.empty:
        labs['hour_bin'] = labs['hours_since_admission'].apply(lambda x: int(x) if pd.notna(x) else np.nan)
    
    # Aggregate to hourly means (handle multiple measurements per hour)
    print("Aggregating to hourly data...")
    
    if not vitals.empty:
        # Drop non-numeric columns before aggregation
        vitals_clean = vitals.copy()
        # Keep only icustay_id, hour_bin, and numeric columns
        non_numeric_cols = vitals_clean.select_dtypes(exclude=[np.number]).columns
        cols_to_drop = [col for col in non_numeric_cols if col not in ['icustay_id', 'hour_bin']]
        print(f"  Dropping non-numeric columns from vitals: {cols_to_drop}")
        vitals_clean = vitals_clean.drop(columns=cols_to_drop)
        
        # Also drop hours_since_admission (we have hour_bin now)
        if 'hours_since_admission' in vitals_clean.columns:
            vitals_clean = vitals_clean.drop(columns=['hours_since_admission'])
        
        # Ensure icustay_id is numeric for groupby
        vitals_clean['icustay_id'] = vitals_clean['icustay_id'].astype(int)
        vitals_clean['hour_bin'] = vitals_clean['hour_bin'].astype(int)
        
        # Group by icustay_id and hour_bin, take mean of measurements
        vitals_hourly = vitals_clean.groupby(['icustay_id', 'hour_bin'], as_index=False).mean()
        print(f"  Vitals aggregated shape: {vitals_hourly.shape}")
        print(f"  Vitals columns after groupby: {vitals_hourly.columns.tolist()[:5]}...")
    else:
        vitals_hourly = pd.DataFrame(columns=['icustay_id', 'hour_bin'])
    
    if not labs.empty:
        # Drop non-numeric columns before aggregation
        labs_clean = labs.copy()
        non_numeric_cols = labs_clean.select_dtypes(exclude=[np.number]).columns
        cols_to_drop = [col for col in non_numeric_cols if col not in ['icustay_id', 'hour_bin']]
        print(f"  Dropping non-numeric columns from labs: {cols_to_drop}")
        labs_clean = labs_clean.drop(columns=cols_to_drop)
        
        # Also drop hours_since_admission
        if 'hours_since_admission' in labs_clean.columns:
            labs_clean = labs_clean.drop(columns=['hours_since_admission'])
        
        # Ensure icustay_id is numeric for groupby
        labs_clean['icustay_id'] = labs_clean['icustay_id'].astype(int)
        labs_clean['hour_bin'] = labs_clean['hour_bin'].astype(int)
        
        labs_hourly = labs_clean.groupby(['icustay_id', 'hour_bin'], as_index=False).mean()
        print(f"  Labs aggregated shape: {labs_hourly.shape}")
        print(f"  Labs columns after groupby: {labs_hourly.columns.tolist()[:5]}...")
    else:
        labs_hourly = pd.DataFrame(columns=['icustay_id', 'hour_bin'])
    
    # Merge vitals and labs
    print("Merging vitals and labs...")
    print(f"  Vitals columns: {vitals_hourly.columns.tolist()}")
    print(f"  Labs columns: {labs_hourly.columns.tolist()}")
    
    if not vitals_hourly.empty and not labs_hourly.empty:
        merged = vitals_hourly.merge(labs_hourly, on=['icustay_id', 'hour_bin'], how='outer')
    elif not vitals_hourly.empty:
        merged = vitals_hourly
    elif not labs_hourly.empty:
        merged = labs_hourly
    else:
        raise ValueError("No data loaded! Check that extraction created vitals and labs files.")
    
    print(f"Merged data shape: {merged.shape}")
    print(f"Columns after merge: {merged.columns.tolist()}")
    
    # Verify icustay_id is present
    if 'icustay_id' not in merged.columns:
        raise ValueError("ERROR: icustay_id column missing after vitals/labs merge!")
    
    # Create complete time grid (0-72 hours for each ICU stay)
    print("Creating complete time grid...")
    icustay_ids = cohort['icustay_id'].unique()
    
    complete_grid = []
    for icustay_id in icustay_ids:
        for hour in range(73):  # 0-72 hours
            complete_grid.append({'icustay_id': int(icustay_id), 'hour_bin': hour})
    
    grid_df = pd.DataFrame(complete_grid)
    print(f"Time grid size: {len(grid_df)} records")
    print(f"Grid columns: {grid_df.columns.tolist()}")
    
    # Ensure data types match for merge
    grid_df['icustay_id'] = grid_df['icustay_id'].astype(int)
    grid_df['hour_bin'] = grid_df['hour_bin'].astype(int)
    merged['icustay_id'] = merged['icustay_id'].astype(int)
    merged['hour_bin'] = merged['hour_bin'].astype(int)
    
    # Merge with actual data - ensure icustay_id is preserved
    print(f"Before grid merge - merged has icustay_id: {'icustay_id' in merged.columns}")
    print(f"Before grid merge - grid_df has icustay_id: {'icustay_id' in grid_df.columns}")
    
    result = grid_df.merge(merged, on=['icustay_id', 'hour_bin'], how='left')
    
    print(f"After grid merge - result has icustay_id: {'icustay_id' in result.columns}")
    print(f"Result shape: {result.shape}")
    print(f"Result columns: {result.columns.tolist()}")
    
    # Verify icustay_id is still present
    if 'icustay_id' not in result.columns:
        raise ValueError("ERROR: icustay_id column lost during grid merge!")
    
    print(f"First few rows of result:")
    print(result[['icustay_id', 'hour_bin']].head(10))
    
    # Sort by icustay_id and hour
    result = result.sort_values(['icustay_id', 'hour_bin']).reset_index(drop=True)
    
    # Forward fill missing values (within each ICU stay)
    print("Forward filling missing values...")
    
    # Get list of columns to forward fill (exclude ID columns)
    fill_cols = [col for col in result.columns if col not in ['icustay_id', 'hour_bin']]
    
    # Forward fill only the data columns, grouped by icustay_id
    result[fill_cols] = result.groupby('icustay_id')[fill_cols].fillna(method='ffill')
    
    # Verify icustay_id is still there
    if 'icustay_id' not in result.columns:
        raise ValueError("ERROR: icustay_id lost during forward fill!")
    
    # Fill remaining NaNs with cohort median
    print("Filling remaining NaNs with median...")
    for col in fill_cols:
        if result[col].dtype in ['float64', 'int64']:
            median_val = result[col].median()
            result[col].fillna(median_val, inplace=True)
    
    print(f"Final merged data shape: {result.shape}")
    print(f"Final columns: {result.columns.tolist()[:10]}...")
    print(f"Missing values remaining: {result.isnull().sum().sum()}")
    
    # Final verification
    if 'icustay_id' not in result.columns:
        raise ValueError("ERROR: icustay_id lost during preprocessing!")
    
    return result

def define_organ_deterioration(df):
    """
    Define organ deterioration labels based on clinical criteria
    """
    
    print("\nDefining organ deterioration criteria...")
    
    # Verify required columns exist
    print(f"Input dataframe shape: {df.shape}")
    print(f"Columns present: {df.columns.tolist()[:10]}...")
    
    if 'icustay_id' not in df.columns:
        raise ValueError("ERROR: icustay_id column missing from input dataframe!")
    
    if 'hour_bin' not in df.columns:
        raise ValueError("ERROR: hour_bin column missing from input dataframe!")
    
    # Initialize all deterioration columns
    df['cardiovascular_deterioration'] = 0
    df['respiratory_deterioration'] = 0
    df['renal_deterioration'] = 0
    df['hepatic_deterioration'] = 0
    df['neurological_deterioration'] = 0
    
    # Cardiovascular deterioration
    # MAP < 65 mmHg OR lactate > 2.0
    if 'mbp' in df.columns:
        cardio_map = (df['mbp'] < 65)
        df.loc[cardio_map, 'cardiovascular_deterioration'] = 1
        print(f"  Cardiovascular (MAP<65): {cardio_map.sum()} timepoints")
    
    if 'lactate' in df.columns:
        cardio_lactate = (df['lactate'] > 2.0)
        df.loc[cardio_lactate, 'cardiovascular_deterioration'] = 1
        print(f"  Cardiovascular (lactate>2): {cardio_lactate.sum()} timepoints")
    
    # Respiratory deterioration
    # PaO2/FiO2 < 300 (if both available)
    if 'pao2' in df.columns and 'fio2' in df.columns:
        # Handle FiO2 - might be as decimal (0-1) or percentage (0-100)
        df['fio2_decimal'] = df['fio2'].apply(lambda x: x/100 if x > 1 else x)
        df['pao2_fio2_ratio'] = df['pao2'] / df['fio2_decimal']
        resp_pf = (df['pao2_fio2_ratio'] < 300)
        df.loc[resp_pf, 'respiratory_deterioration'] = 1
        print(f"  Respiratory (P/F<300): {resp_pf.sum()} timepoints")
    
    # Respiratory rate extremes
    if 'resp_rate' in df.columns:
        resp_rr = ((df['resp_rate'] > 30) | (df['resp_rate'] < 8))
        df.loc[resp_rr, 'respiratory_deterioration'] = 1
        print(f"  Respiratory (RR abnormal): {resp_rr.sum()} timepoints")
    
    # Renal deterioration (simplified)
    # Creatinine > 2.0 mg/dL (proper implementation needs baseline comparison)
    if 'creatinine' in df.columns:
        renal_cr = (df['creatinine'] > 2.0)
        df.loc[renal_cr, 'renal_deterioration'] = 1
        print(f"  Renal (Cr>2.0): {renal_cr.sum()} timepoints")
    
    # Better approach: creatinine increase from baseline
    # Calculate baseline (median of first 6 hours per patient)
    if 'creatinine' in df.columns:
        baseline_cr = df[df['hour_bin'] < 6].groupby('icustay_id')['creatinine'].median()
        df = df.merge(baseline_cr.rename('baseline_creatinine'), on='icustay_id', how='left')
        renal_increase = (df['creatinine'] >= df['baseline_creatinine'] * 1.5)
        df.loc[renal_increase, 'renal_deterioration'] = 1
        print(f"  Renal (Cr ≥1.5x baseline): {renal_increase.sum()} timepoints")
    
    # Hepatic deterioration
    if 'bilirubin' in df.columns:
        hepatic_bili = (df['bilirubin'] > 2.0)
        df.loc[hepatic_bili, 'hepatic_deterioration'] = 1
        print(f"  Hepatic (bili>2.0): {hepatic_bili.sum()} timepoints")
    
    if 'alt' in df.columns:
        hepatic_alt = (df['alt'] > 120)  # 3x upper normal (~40)
        df.loc[hepatic_alt, 'hepatic_deterioration'] = 1
        print(f"  Hepatic (ALT>120): {hepatic_alt.sum()} timepoints")
    
    if 'ast' in df.columns:
        hepatic_ast = (df['ast'] > 120)
        df.loc[hepatic_ast, 'hepatic_deterioration'] = 1
        print(f"  Hepatic (AST>120): {hepatic_ast.sum()} timepoints")
    
    # Neurological deterioration
    if 'gcs_total' in df.columns:
        neuro_gcs = (df['gcs_total'] < 13)
        df.loc[neuro_gcs, 'neurological_deterioration'] = 1
        print(f"  Neurological (GCS<13): {neuro_gcs.sum()} timepoints")
        
        # GCS decrease from baseline
        baseline_gcs = df[df['hour_bin'] < 6].groupby('icustay_id')['gcs_total'].median()
        df = df.merge(baseline_gcs.rename('baseline_gcs'), on='icustay_id', how='left')
        neuro_decrease = (df['gcs_total'] <= df['baseline_gcs'] - 2)
        df.loc[neuro_decrease, 'neurological_deterioration'] = 1
        print(f"  Neurological (GCS decrease ≥2): {neuro_decrease.sum()} timepoints")
    
    # Print overall statistics
    print("\nOverall deterioration prevalence:")
    print(f"  Cardiovascular: {df['cardiovascular_deterioration'].sum()} / {len(df)} ({df['cardiovascular_deterioration'].mean()*100:.1f}%)")
    print(f"  Respiratory: {df['respiratory_deterioration'].sum()} / {len(df)} ({df['respiratory_deterioration'].mean()*100:.1f}%)")
    print(f"  Renal: {df['renal_deterioration'].sum()} / {len(df)} ({df['renal_deterioration'].mean()*100:.1f}%)")
    print(f"  Hepatic: {df['hepatic_deterioration'].sum()} / {len(df)} ({df['hepatic_deterioration'].mean()*100:.1f}%)")
    print(f"  Neurological: {df['neurological_deterioration'].sum()} / {len(df)} ({df['neurological_deterioration'].mean()*100:.1f}%)")
    
    return df

def create_sequences(df, observation_window=24, prediction_window=6):
    """
    Create sliding window sequences
    
    Parameters:
        df: DataFrame with hourly data
        observation_window: hours of input data (default 24)
        prediction_window: hours ahead to predict (default 6)
    
    Returns:
        X: [num_samples, observation_window, num_features]
        y: [num_samples, 5] - one per organ system
        metadata: list of dicts with icustay_id and hour_bin
    """
    
    print(f"\nCreating sequences (observation={observation_window}h, prediction={prediction_window}h)...")
    
    # Define feature columns (exclude ID and target columns)
    exclude_cols = ['icustay_id', 'hour_bin', 'cardiovascular_deterioration', 
                    'respiratory_deterioration', 'renal_deterioration', 
                    'hepatic_deterioration', 'neurological_deterioration',
                    'baseline_creatinine', 'baseline_gcs', 'fio2_decimal', 
                    'pao2_fio2_ratio', 'hours_since_admission']
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    print(f"Using {len(feature_cols)} features: {feature_cols[:10]}...")
    
    target_cols = [
        'cardiovascular_deterioration', 'respiratory_deterioration',
        'renal_deterioration', 'hepatic_deterioration', 'neurological_deterioration'
    ]
    
    X_list = []
    y_list = []
    metadata_list = []
    
    # Group by ICU stay
    grouped = df.groupby('icustay_id')
    total_stays = len(grouped)
    
    print(f"Processing {total_stays} ICU stays...")
    
    for idx, (icustay_id, group) in enumerate(grouped):
        if idx % 1000 == 0:
            print(f"  Processed {idx}/{total_stays} stays ({len(X_list)} sequences so far)...")
        
        group = group.sort_values('hour_bin').reset_index(drop=True)
        
        # Create sliding windows
        max_start_hour = len(group) - observation_window - prediction_window
        
        for i in range(max_start_hour + 1):
            # Input: observation_window hours of features
            X_window = group.iloc[i:i+observation_window][feature_cols].values
            
            # Skip if any NaN in input window (shouldn't happen after imputation, but check)
            if np.isnan(X_window).any():
                continue
            
            # Target: max deterioration in prediction_window
            y_window_data = group.iloc[
                i+observation_window:i+observation_window+prediction_window
            ][target_cols]
            
            # If prediction window is empty, skip
            if len(y_window_data) == 0:
                continue
            
            y_window = y_window_data.max().values
            
            X_list.append(X_window)
            y_list.append(y_window)
            metadata_list.append({
                'icustay_id': icustay_id,
                'hour_bin': group.iloc[i]['hour_bin'],
                'prediction_hour': group.iloc[i+observation_window]['hour_bin']
            })
    
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    
    print(f"\nSequence creation complete:")
    print(f"  Total sequences: {len(X)}")
    print(f"  Input shape: {X.shape}")
    print(f"  Target shape: {y.shape}")
    print(f"  Features per timepoint: {X.shape[2]}")
    
    return X, y, metadata_list, feature_cols

if __name__ == "__main__":
    
    # Check if processed data directory exists
    if not os.path.exists('data/preprocessed'):
        print("Error: data/preprocessed directory not found!")
        print("Please run extract_mimic_data.py first.")
        exit(1)
    
    # Check if cohort file exists
    if not os.path.exists('data/preprocessed/cohort.csv'):
        print("Error: cohort.csv not found!")
        print("Please run extract_mimic_data.py first.")
        exit(1)
    
    print("="*70)
    print("MIMIC-III Time Series Creation")
    print("="*70)
    
    # Merge features
    print("\n[1/4] Merging features...")
    df = merge_all_features()
    
    # Save merged data for inspection
    print("\nSaving merged data for inspection...")
    df.to_csv('data/preprocessed/merged_hourly_data.csv', index=False)
    print(f"Saved to: data/preprocessed/merged_hourly_data.csv")
    
    # Define deterioration
    print("\n[2/4] Defining organ deterioration...")
    df = define_organ_deterioration(df)
    
    # Save with deterioration labels
    df.to_csv('data/preprocessed/merged_with_labels.csv', index=False)
    print(f"Saved to: data/preprocessed/merged_with_labels.csv")
    
    # Create sequences
    print("\n[3/4] Creating sequences...")
    X, y, metadata, feature_names = create_sequences(
        df, 
        observation_window=24, 
        prediction_window=6
    )
    
    print("\n[4/4] Saving sequences...")
    
    # Save arrays
    np.save('data/preprocessed/X_features.npy', X)
    np.save('data/preprocessed/y_labels.npy', y)
    
    # Save metadata and feature names
    import pickle
    with open('data/preprocessed/metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
    
    with open('data/preprocessed/feature_names.pkl', 'wb') as f:
        pickle.dump(feature_names, f)
    
    print(f"\nSaved files:")
    print(f"  X_features.npy: {X.shape}")
    print(f"  y_labels.npy: {y.shape}")
    print(f"  metadata.pkl: {len(metadata)} entries")
    print(f"  feature_names.pkl: {len(feature_names)} features")
    
    # Print class distribution
    print("\n" + "="*70)
    print("Class Distribution in Sequences:")
    print("="*70)
    organ_names = ['Cardiovascular', 'Respiratory', 'Renal', 'Hepatic', 'Neurological']
    for i, organ in enumerate(organ_names):
        positive = y[:, i].sum()
        total = len(y)
        pct = (positive / total) * 100
        print(f"{organ:15} : {int(positive):6,} / {total:6,} ({pct:5.1f}%)")
    
    print("\n" + "="*70)
    print("✓ Data preprocessing complete!")
    print("="*70)
    print("\nNext step: Run train_mimic.py to train the model")
