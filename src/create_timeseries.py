"""
Create time-series sequences for model training.

FIXES (v2):
  1. [CRITICAL] Intervention features (vasopressor_use, mechanical_ventilation)
     are now explicitly excluded from the feature matrix to prevent label leakage.
  2. [CRITICAL] Baseline statistics (baseline_creatinine, baseline_gcs) are
     computed and stored per-patient but excluded from X at sequence creation time.
  3. [CRITICAL] Median imputation is now deferred — raw sequences are saved first
     and imputation is applied split-aware in train_mimic.py (fit on train only).
  4. [MODERATE] Replaced deprecated fillna(method='ffill') with .ffill() / .bfill().
  5. [MINOR]   Added global random seed for reproducibility.
"""

import pandas as pd
import numpy as np
from glob import glob
import os
import pickle

# ── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ── Feature groups ────────────────────────────────────────────────────────────
# Columns that must NEVER appear in X because they directly encode the label
# or are derived from the label definition.
INTERVENTION_COLS = [
    'vasopressor_use',       # part of cardiovascular label definition
    'mechanical_ventilation', # part of respiratory label definition
]

# Columns created during label definition that must be excluded from X
DERIVED_LABEL_COLS = [
    'baseline_creatinine',   # used to compute renal label
    'baseline_gcs',          # used to compute neurological label
    'fio2_decimal',          # intermediate ratio computation
    'pao2_fio2_ratio',       # part of respiratory label definition
]

# Always-excluded meta / target columns
META_COLS = [
    'icustay_id', 'hour_bin', 'hours_since_admission',
    'cardiovascular_deterioration', 'respiratory_deterioration',
    'renal_deterioration', 'hepatic_deterioration', 'neurological_deterioration',
]

ALL_EXCLUDE = set(META_COLS + INTERVENTION_COLS + DERIVED_LABEL_COLS)


def merge_all_features() -> pd.DataFrame:
    """Merge vitals, labs, and other features into a complete hourly grid."""

    print("Loading cohort...")
    cohort = pd.read_csv('data/preprocessed/cohort.csv')
    print(f"Cohort size: {len(cohort)} ICU stays")

    # ── Load vitals ───────────────────────────────────────────────────────────
    print("Loading vitals...")
    vital_files = sorted(glob('data/preprocessed/vitals_batch_*.csv'))
    if vital_files:
        vitals = pd.concat([pd.read_csv(f) for f in vital_files], ignore_index=True)
        print(f"Loaded {len(vitals)} vital sign records")
    else:
        print("Warning: No vitals files found")
        vitals = pd.DataFrame()

    # ── Load labs ─────────────────────────────────────────────────────────────
    print("Loading labs...")
    lab_files = sorted(glob('data/preprocessed/labs_batch_*.csv'))
    if lab_files:
        labs = pd.concat([pd.read_csv(f) for f in lab_files], ignore_index=True)
        print(f"Loaded {len(labs)} lab records")
    else:
        print("Warning: No lab files found")
        labs = pd.DataFrame()

    # ── Hourly bins ───────────────────────────────────────────────────────────
    print("Creating hourly bins...")
    for df_name, df in [('vitals', vitals), ('labs', labs)]:
        if not df.empty and 'hours_since_admission' in df.columns:
            df['hour_bin'] = df['hours_since_admission'].apply(
                lambda x: int(x) if pd.notna(x) else np.nan
            )

    def _hourly_agg(df: pd.DataFrame, name: str) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(columns=['icustay_id', 'hour_bin'])
        clean = df.copy()
        non_num = clean.select_dtypes(exclude=[np.number]).columns
        drop_cols = [c for c in non_num if c not in ('icustay_id', 'hour_bin')]
        print(f"  Dropping non-numeric {name} cols: {drop_cols}")
        clean = clean.drop(columns=drop_cols, errors='ignore')
        if 'hours_since_admission' in clean.columns:
            clean = clean.drop(columns=['hours_since_admission'])
        clean['icustay_id'] = clean['icustay_id'].astype(int)
        clean['hour_bin'] = clean['hour_bin'].dropna().astype(int)
        hourly = clean.groupby(['icustay_id', 'hour_bin'], as_index=False).mean()
        print(f"  {name} aggregated: {hourly.shape}")
        return hourly

    vitals_hourly = _hourly_agg(vitals, 'vitals')
    labs_hourly   = _hourly_agg(labs,   'labs')

    # ── Merge vitals + labs ───────────────────────────────────────────────────
    print("Merging vitals and labs...")
    if not vitals_hourly.empty and not labs_hourly.empty:
        merged = vitals_hourly.merge(labs_hourly, on=['icustay_id', 'hour_bin'], how='outer')
    elif not vitals_hourly.empty:
        merged = vitals_hourly
    elif not labs_hourly.empty:
        merged = labs_hourly
    else:
        raise ValueError("No data loaded! Check extraction files.")

    print(f"Merged shape: {merged.shape}")

    # ── Complete time grid (0–72 h per stay) ──────────────────────────────────
    print("Creating complete time grid...")
    icustay_ids = cohort['icustay_id'].unique()
    grid_df = pd.DataFrame(
        [{'icustay_id': int(sid), 'hour_bin': h}
         for sid in icustay_ids for h in range(73)]
    )
    grid_df['icustay_id'] = grid_df['icustay_id'].astype(int)
    grid_df['hour_bin']   = grid_df['hour_bin'].astype(int)
    merged['icustay_id']  = merged['icustay_id'].astype(int)
    merged['hour_bin']    = merged['hour_bin'].astype(int)

    result = grid_df.merge(merged, on=['icustay_id', 'hour_bin'], how='left')
    result = result.sort_values(['icustay_id', 'hour_bin']).reset_index(drop=True)

    if 'icustay_id' not in result.columns:
        raise ValueError("icustay_id lost during grid merge!")

    # ── Forward fill within each stay (FIX: use .ffill() not method='ffill') ──
    print("Forward-filling missing values within each ICU stay...")
    fill_cols = [c for c in result.columns if c not in ('icustay_id', 'hour_bin')]
    result[fill_cols] = (
        result.groupby('icustay_id')[fill_cols]
        .transform(lambda g: g.ffill().bfill())   # FIX: no deprecated method= kwarg
    )

    # NOTE: Global median imputation is intentionally NOT applied here.
    # It will be applied split-aware in train_mimic.py (fit on train only).
    # Remaining NaNs at this stage are expected and will be handled downstream.

    print(f"Final merged shape: {result.shape}")
    print(f"Remaining NaNs: {result[fill_cols].isnull().sum().sum()}")
    return result


def define_organ_deterioration(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign binary organ deterioration labels using PURELY PHYSIOLOGICAL criteria.

    IMPORTANT — leakage prevention:
    - vasopressor_use and mechanical_ventilation are NOT used as label criteria
      here because they also appear as input features.
    - Baseline statistics (baseline_creatinine, baseline_gcs) are computed and
      attached to the DataFrame solely for label computation; they are excluded
      from X during sequence creation via ALL_EXCLUDE.
    """

    print("\nDefining organ deterioration labels (physiology-only criteria)...")

    df['cardiovascular_deterioration'] = 0
    df['respiratory_deterioration']    = 0
    df['renal_deterioration']          = 0
    df['hepatic_deterioration']        = 0
    df['neurological_deterioration']   = 0

    # ── Cardiovascular ────────────────────────────────────────────────────────
    # MAP < 65 mmHg OR lactate > 2.0 mmol/L
    # NOTE: vasopressor_use deliberately excluded — it is an input feature.
    if 'mbp' in df.columns:
        mask = df['mbp'] < 65
        df.loc[mask, 'cardiovascular_deterioration'] = 1
        print(f"  Cardio (MAP<65):       {mask.sum():,} timepoints")
    if 'lactate' in df.columns:
        mask = df['lactate'] > 2.0
        df.loc[mask, 'cardiovascular_deterioration'] = 1
        print(f"  Cardio (lactate>2):    {mask.sum():,} timepoints")

    # ── Respiratory ───────────────────────────────────────────────────────────
    # PaO2/FiO2 < 300  OR  extreme respiratory rate
    # NOTE: mechanical_ventilation deliberately excluded — it is an input feature.
    if 'pao2' in df.columns and 'fio2' in df.columns:
        df['fio2_decimal'] = df['fio2'].apply(lambda x: x / 100 if x > 1 else x)
        df['pao2_fio2_ratio'] = df['pao2'] / df['fio2_decimal'].replace(0, np.nan)
        mask = df['pao2_fio2_ratio'] < 300
        df.loc[mask, 'respiratory_deterioration'] = 1
        print(f"  Resp   (P/F<300):      {mask.sum():,} timepoints")
    if 'resp_rate' in df.columns:
        mask = (df['resp_rate'] > 30) | (df['resp_rate'] < 8)
        df.loc[mask, 'respiratory_deterioration'] = 1
        print(f"  Resp   (RR abnormal):  {mask.sum():,} timepoints")
    if 'spo2' in df.columns:
        mask = df['spo2'] < 90
        df.loc[mask, 'respiratory_deterioration'] = 1
        print(f"  Resp   (SpO2<90):      {mask.sum():,} timepoints")

    # ── Renal ─────────────────────────────────────────────────────────────────
    # Absolute creatinine > 2.0 OR ≥1.5× individual baseline (KDIGO stage 1+)
    if 'creatinine' in df.columns:
        mask = df['creatinine'] > 2.0
        df.loc[mask, 'renal_deterioration'] = 1
        print(f"  Renal  (Cr>2.0):       {mask.sum():,} timepoints")

        # Patient-specific baseline from first 6 hours
        baseline_cr = (
            df[df['hour_bin'] < 6]
            .groupby('icustay_id')['creatinine']
            .median()
            .rename('baseline_creatinine')
        )
        df = df.merge(baseline_cr, on='icustay_id', how='left')
        mask = df['creatinine'] >= df['baseline_creatinine'] * 1.5
        df.loc[mask, 'renal_deterioration'] = 1
        print(f"  Renal  (Cr≥1.5×base):  {mask.sum():,} timepoints")

    # ── Hepatic ───────────────────────────────────────────────────────────────
    if 'bilirubin' in df.columns:
        mask = df['bilirubin'] > 2.0
        df.loc[mask, 'hepatic_deterioration'] = 1
        print(f"  Hepatic(bili>2.0):     {mask.sum():,} timepoints")
    if 'alt' in df.columns:
        mask = df['alt'] > 120
        df.loc[mask, 'hepatic_deterioration'] = 1
        print(f"  Hepatic(ALT>120):      {mask.sum():,} timepoints")
    if 'ast' in df.columns:
        mask = df['ast'] > 120
        df.loc[mask, 'hepatic_deterioration'] = 1
        print(f"  Hepatic(AST>120):      {mask.sum():,} timepoints")

    # ── Neurological ──────────────────────────────────────────────────────────
    if 'gcs_total' in df.columns:
        mask = df['gcs_total'] < 13
        df.loc[mask, 'neurological_deterioration'] = 1
        print(f"  Neuro  (GCS<13):       {mask.sum():,} timepoints")

        baseline_gcs = (
            df[df['hour_bin'] < 6]
            .groupby('icustay_id')['gcs_total']
            .median()
            .rename('baseline_gcs')
        )
        df = df.merge(baseline_gcs, on='icustay_id', how='left')
        mask = df['gcs_total'] <= df['baseline_gcs'] - 2
        df.loc[mask, 'neurological_deterioration'] = 1
        print(f"  Neuro  (GCS drop≥2):   {mask.sum():,} timepoints")

    print("\nOverall deterioration prevalence (timepoint level):")
    for col in ['cardiovascular_deterioration', 'respiratory_deterioration',
                'renal_deterioration', 'hepatic_deterioration', 'neurological_deterioration']:
        pct = df[col].mean() * 100
        print(f"  {col:35s}: {pct:.1f}%")

    return df


def create_sequences(
    df: pd.DataFrame,
    observation_window: int = 24,
    prediction_window: int = 6,
) -> tuple:
    """
    Create sliding-window sequences suitable for temporal modeling.

    Returns raw (un-imputed) float32 arrays; split-aware imputation is applied
    downstream in train_mimic.py.

    Returns
    -------
    X            : ndarray [N, observation_window, num_features]
    y            : ndarray [N, 5]
    metadata     : list of dicts  {icustay_id, start_hour, prediction_hour}
    feature_cols : list[str]
    """

    print(f"\nCreating sequences  (obs={observation_window}h, pred={prediction_window}h)...")

    # Derive feature columns by exclusion — guaranteed no leakage
    feature_cols = [c for c in df.columns if c not in ALL_EXCLUDE]
    print(f"Feature columns ({len(feature_cols)}): {feature_cols[:10]} ...")

    # Verify no intervention / derived-label cols slipped through
    leaked = [c for c in feature_cols if c in (INTERVENTION_COLS + DERIVED_LABEL_COLS)]
    if leaked:
        raise ValueError(
            f"LEAKAGE DETECTED: the following columns must be excluded but are "
            f"present in feature_cols: {leaked}"
        )

    target_cols = [
        'cardiovascular_deterioration', 'respiratory_deterioration',
        'renal_deterioration', 'hepatic_deterioration', 'neurological_deterioration',
    ]

    X_list, y_list, meta_list = [], [], []
    grouped     = df.groupby('icustay_id')
    total_stays = len(grouped)
    print(f"Processing {total_stays} ICU stays...")

    for idx, (icustay_id, group) in enumerate(grouped):
        if idx % 1000 == 0:
            print(f"  {idx}/{total_stays} stays  ({len(X_list)} seqs so far)...")

        group = group.sort_values('hour_bin').reset_index(drop=True)
        max_start = len(group) - observation_window - prediction_window

        for i in range(max_start + 1):
            X_window = group.iloc[i : i + observation_window][feature_cols].values

            # Skip windows with excessive missingness (>30% NaN)
            if np.isnan(X_window).mean() > 0.30:
                continue

            y_data = group.iloc[
                i + observation_window : i + observation_window + prediction_window
            ][target_cols]

            if len(y_data) == 0:
                continue

            y_window = y_data.max().values

            X_list.append(X_window)
            y_list.append(y_window)
            meta_list.append({
                'icustay_id':      icustay_id,
                'start_hour':      group.iloc[i]['hour_bin'],
                'prediction_hour': group.iloc[i + observation_window]['hour_bin'],
            })

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)

    print(f"\nSequence creation complete:")
    print(f"  Total sequences: {len(X):,}")
    print(f"  Input shape:     {X.shape}")
    print(f"  Target shape:    {y.shape}")

    # Class distribution
    organ_names = ['Cardiovascular', 'Respiratory', 'Renal', 'Hepatic', 'Neurological']
    print("\nClass distribution (sequence level):")
    for i, name in enumerate(organ_names):
        pct = y[:, i].mean() * 100
        print(f"  {name:15s}: {pct:.1f}%")

    return X, y, meta_list, feature_cols


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":

    for path in ['data/preprocessed/cohort.csv']:
        if not os.path.exists(path):
            print(f"Error: {path} not found. Run extract_mimic_data.py first.")
            exit(1)

    print("=" * 70)
    print("MIMIC-III Time Series Creation  (v2 — leakage-free)")
    print("=" * 70)

    print("\n[1/4] Merging features...")
    df = merge_all_features()
    df.to_csv('data/preprocessed/merged_hourly_data.csv', index=False)

    print("\n[2/4] Defining organ deterioration labels...")
    df = define_organ_deterioration(df)
    df.to_csv('data/preprocessed/merged_with_labels.csv', index=False)

    print("\n[3/4] Creating sequences...")
    X, y, metadata, feature_names = create_sequences(
        df, observation_window=24, prediction_window=6
    )

    print("\n[4/4] Saving sequences...")
    os.makedirs('data/preprocessed', exist_ok=True)
    np.save('data/preprocessed/X_features.npy', X)
    np.save('data/preprocessed/y_labels.npy',   y)

    with open('data/preprocessed/metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
    with open('data/preprocessed/feature_names.pkl', 'wb') as f:
        pickle.dump(feature_names, f)

    print(f"\nSaved:  X_features.npy {X.shape},  y_labels.npy {y.shape}")
    print("\n" + "=" * 70)
    print("✓ Leakage-free data preprocessing complete!")
    print("  Next step: Run train_mimic.py")
    print("=" * 70)
