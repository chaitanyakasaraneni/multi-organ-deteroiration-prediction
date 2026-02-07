"""
MIMIC-III Data Extraction for Multi-Organ Deterioration Prediction
Extracts cohort and features from MIMIC-III database
"""

import pandas as pd
import numpy as np
from datetime import timedelta
import psycopg2
from tqdm import tqdm

class MIMICExtractor:
    """Extract data from MIMIC-III database"""
    
    def __init__(self, db_config):
        """
        db_config: dict with keys 'dbname', 'user', 'password', 'host'
        """
        self.conn = psycopg2.connect(**db_config)
        
    def extract_cohort(self, min_age=18, min_los_hours=48):
        """
        Extract ICU stays meeting inclusion criteria
        
        Returns: DataFrame with icustay_id, subject_id, hadm_id, etc.
        """
        
        query = f"""
        WITH eligible_stays AS (
            SELECT 
                ie.icustay_id,
                ie.subject_id,
                ie.hadm_id,
                ie.intime,
                ie.outtime,
                EXTRACT(EPOCH FROM (ie.outtime - ie.intime))/3600 as los_hours,
                EXTRACT(YEAR FROM ie.intime) - EXTRACT(YEAR FROM p.dob) as age,
                p.gender,
                a.admission_type,
                a.hospital_expire_flag
            FROM icustays ie
            INNER JOIN patients p ON ie.subject_id = p.subject_id
            INNER JOIN admissions a ON ie.hadm_id = a.hadm_id
            WHERE EXTRACT(YEAR FROM ie.intime) - EXTRACT(YEAR FROM p.dob) >= {min_age}
            AND EXTRACT(EPOCH FROM (ie.outtime - ie.intime))/3600 >= {min_los_hours}
        )
        SELECT * FROM eligible_stays
        ORDER BY intime;
        """
        
        print("Extracting cohort...")
        cohort = pd.read_sql_query(query, self.conn)
        print(f"Found {len(cohort)} eligible ICU stays")
        
        return cohort
    
    def extract_vitals(self, icustay_ids, hours_from_admission=72):
        """
        Extract vital signs for given ICU stays
        
        Parameters:
            icustay_ids: list of icustay_id values
            hours_from_admission: extract first N hours of data
        """
        
        # ItemIDs for vital signs
        itemids = {
            'heart_rate': [211, 220045],
            'sbp': [51, 442, 455, 6701, 220179, 220050],
            'dbp': [8368, 8440, 8441, 8555, 220180, 220051],
            'mbp': [456, 52, 6702, 443, 220052, 220181, 225312],
            'resp_rate': [615, 618, 220210, 224690],
            'temperature': [223761, 678],
            'spo2': [646, 220277],
            'gcs_total': [198, 226755, 227013]
        }
        
        all_vitals = []
        
        for vital_name, itemid_list in itemids.items():
            itemid_str = ','.join(map(str, itemid_list))
            icustay_str = ','.join(map(str, icustay_ids))
            
            query = f"""
            SELECT 
                ce.icustay_id,
                ce.charttime,
                ce.valuenum as {vital_name},
                EXTRACT(EPOCH FROM (ce.charttime - ie.intime))/3600 as hours_since_admission
            FROM chartevents ce
            INNER JOIN icustays ie ON ce.icustay_id = ie.icustay_id
            WHERE ce.icustay_id IN ({icustay_str})
            AND ce.itemid IN ({itemid_str})
            AND ce.valuenum IS NOT NULL
            AND EXTRACT(EPOCH FROM (ce.charttime - ie.intime))/3600 <= {hours_from_admission}
            AND EXTRACT(EPOCH FROM (ce.charttime - ie.intime))/3600 >= 0
            ORDER BY ce.icustay_id, ce.charttime;
            """
            
            print(f"Extracting {vital_name}...")
            df = pd.read_sql_query(query, self.conn)
            all_vitals.append(df)
        
        # Merge all vitals
        vitals = all_vitals[0]
        for df in all_vitals[1:]:
            vitals = vitals.merge(df, on=['icustay_id', 'charttime', 'hours_since_admission'], how='outer')
        
        return vitals
    
    def extract_labs(self, icustay_ids, hours_from_admission=72):
        """Extract laboratory results"""
        
        itemids = {
            'creatinine': [50912],
            'bun': [51006],
            'sodium': [50983],
            'potassium': [50971],
            'chloride': [50902],
            'bicarbonate': [50882],
            'bilirubin': [50885],
            'alt': [50861],
            'ast': [50878],
            'albumin': [50862],
            'wbc': [51301],
            'hemoglobin': [51222],
            'platelets': [51265],
            'inr': [51237],
            'lactate': [50813],
            'ph': [50820],
            'pao2': [50821],
            'paco2': [50818]
        }
        
        all_labs = []
        icustay_str = ','.join(map(str, icustay_ids))
        
        for lab_name, itemid_list in itemids.items():
            itemid_str = ','.join(map(str, itemid_list))
            
            query = f"""
            SELECT 
                ie.icustay_id,
                le.charttime,
                le.valuenum as {lab_name},
                EXTRACT(EPOCH FROM (le.charttime - ie.intime))/3600 as hours_since_admission
            FROM labevents le
            INNER JOIN icustays ie ON le.hadm_id = ie.hadm_id
            WHERE ie.icustay_id IN ({icustay_str})
            AND le.itemid IN ({itemid_str})
            AND le.valuenum IS NOT NULL
            AND EXTRACT(EPOCH FROM (le.charttime - ie.intime))/3600 <= {hours_from_admission}
            AND EXTRACT(EPOCH FROM (le.charttime - ie.intime))/3600 >= 0
            ORDER BY ie.icustay_id, le.charttime;
            """
            
            print(f"Extracting {lab_name}...")
            df = pd.read_sql_query(query, self.conn)
            all_labs.append(df)
        
        # Merge all labs
        labs = all_labs[0]
        for df in all_labs[1:]:
            labs = labs.merge(df, on=['icustay_id', 'charttime', 'hours_since_admission'], how='outer')
        
        return labs
    
    def extract_ventilator_settings(self, icustay_ids, hours_from_admission=72):
        """Extract mechanical ventilation data"""
        
        itemids = {
            'fio2': [3420, 3422, 223835],
            'peep': [505, 506, 220339, 224700],
            'tidal_volume': [639, 654, 681, 682, 683, 684, 224685],
            'peak_pressure': [218, 535],
            'minute_ventilation': [224687]
        }
        
        # Similar extraction as vitals...
        # Implementation omitted for brevity
        pass
    
    def create_hourly_bins(self, df, icustay_ids):
        """
        Convert irregular time-series to hourly bins
        
        Parameters:
            df: DataFrame with columns [icustay_id, hours_since_admission, feature1, feature2, ...]
            icustay_ids: list of icustay_ids
        
        Returns:
            DataFrame with hourly aggregated features
        """
        
        df['hour_bin'] = df['hours_since_admission'].apply(lambda x: int(x))
        
        # Aggregate per hour (mean)
        hourly = df.groupby(['icustay_id', 'hour_bin']).mean().reset_index()
        
        # Create complete time grid (0-72 hours for each ICU stay)
        complete_grid = []
        for icustay_id in icustay_ids:
            for hour in range(73):
                complete_grid.append({'icustay_id': icustay_id, 'hour_bin': hour})
        
        grid_df = pd.DataFrame(complete_grid)
        
        # Merge with hourly data
        result = grid_df.merge(hourly, on=['icustay_id', 'hour_bin'], how='left')
        
        return result

# Usage
if __name__ == "__main__":
    # Database configuration
    db_config = {
        'dbname': 'mimic',
        'user': 'kc.kasaraneni',
        'password': '',
        'host': 'localhost'
    }
    
    # Initialize extractor
    extractor = MIMICExtractor(db_config)
    
    # Extract cohort
    cohort = extractor.extract_cohort(min_age=18, min_los_hours=48)
    cohort.to_csv('data/preprocessed/cohort.csv', index=False)
    
    # Extract features (in batches to avoid memory issues)
    batch_size = 1000
    icustay_ids = cohort['icustay_id'].tolist()
    
    for i in range(0, len(icustay_ids), batch_size):
        batch_ids = icustay_ids[i:i+batch_size]
        print(f"Processing batch {i//batch_size + 1}/{len(icustay_ids)//batch_size + 1}")
        
        vitals = extractor.extract_vitals(batch_ids)
        labs = extractor.extract_labs(batch_ids)
        
        # Save batch
        vitals.to_csv(f'data/preprocessed/vitals_batch_{i}.csv', index=False)
        labs.to_csv(f'data/preprocessed/labs_batch_{i}.csv', index=False)
