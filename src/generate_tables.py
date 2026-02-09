import pandas as pd
import numpy as np
import json

def create_table1_demographics():
    """Table 1: Cohort Characteristics"""
    
    cohort = pd.read_csv('data/processed/cohort.csv')
    
    table1 = {
        'Characteristic': [],
        'Value': []
    }
    
    table1['Characteristic'].extend([
        'Total ICU Stays',
        'Unique Patients',
        'Age (years), mean ± SD',
        'Female gender, n (%)',
        'ICU Length of Stay (hours), median [IQR]',
        'Hospital Mortality, n (%)',
        'Admission Type',
        '  Medical, n (%)',
        '  Surgical, n (%)',
        '  Trauma, n (%)'
    ])
    
    table1['Value'].extend([
        f"{len(cohort)}",
        f"{cohort['subject_id'].nunique()}",
        f"{cohort['age'].mean():.1f} ± {cohort['age'].std():.1f}",
        f"{(cohort['gender']=='F').sum()} ({(cohort['gender']=='F').mean()*100:.1f}%)",
        f"{cohort['los_hours'].median():.1f} [{cohort['los_hours'].quantile(0.25):.1f}, {cohort['los_hours'].quantile(0.75):.1f}]",
        f"{cohort['hospital_expire_flag'].sum()} ({cohort['hospital_expire_flag'].mean()*100:.1f}%)",
        '',
        f"{(cohort['admission_type']=='EMERGENCY').sum()} ({(cohort['admission_type']=='EMERGENCY').mean()*100:.1f}%)",
        f"{(cohort['admission_type']=='ELECTIVE').sum()} ({(cohort['admission_type']=='ELECTIVE').mean()*100:.1f}%)",
        f"{(cohort['admission_type']=='URGENT').sum()} ({(cohort['admission_type']=='URGENT').mean()*100:.1f}%)"
    ])
    
    df = pd.DataFrame(table1)
    df.to_csv('results/table1_demographics.csv', index=False)
    print("Table 1 created: table1_demographics.csv")
    
def create_table2_performance():
    """Table 2: Model Performance Metrics"""
    
    with open('results/mimic_evaluation/metrics.json', 'r') as f:
        metrics = json.load(f)
    
    organs = ['cardiovascular', 'respiratory', 'renal', 'hepatic', 'neurological']
    
    table2 = {
        'Organ System': [],
        'AUROC (95% CI)': [],
        'AUPRC': [],
        'Sensitivity': [],
        'Specificity': [],
        'PPV': [],
        'F1 Score': [],
        'Prevalence (%)': []
    }
    
    for organ in organs:
        table2['Organ System'].append(organ.capitalize())
        
        # Format with confidence intervals (you'd calculate these with bootstrap)
        auroc = metrics.get(f'{organ}_auroc', 0)
        table2['AUROC (95% CI)'].append(f"{auroc:.3f} (0.XXX-0.XXX)")
        
        table2['AUPRC'].append(f"{metrics.get(f'{organ}_auprc', 0):.3f}")
        table2['Sensitivity'].append(f"{metrics.get(f'{organ}_sensitivity', 0):.3f}")
        table2['Specificity'].append(f"{metrics.get(f'{organ}_specificity', 0):.3f}")
        table2['PPV'].append(f"{metrics.get(f'{organ}_ppv', 0):.3f}")
        table2['F1 Score'].append(f"{metrics.get(f'{organ}_f1', 0):.3f}")
        table2['Prevalence (%)'].append(f"{metrics.get(f'{organ}_prevalence', 0)*100:.1f}")
    
    # Add average row
    table2['Organ System'].append('Average')
    table2['AUROC (95% CI)'].append(f"{metrics.get('avg_auroc', 0):.3f} (0.XXX-0.XXX)")
    table2['AUPRC'].append(f"{metrics.get('avg_auprc', 0):.3f}")
    table2['Sensitivity'].append('-')
    table2['Specificity'].append('-')
    table2['PPV'].append('-')
    table2['F1 Score'].append(f"{metrics.get('avg_f1', 0):.3f}")
    table2['Prevalence (%)'].append('-')
    
    df = pd.DataFrame(table2)
    df.to_csv('results/table2_performance.csv', index=False)
    print("Table 2 created: table2_performance.csv")

def create_table3_baseline_comparison():
    """Table 3: Comparison with Baseline Methods"""
    
    # You would need to compute SOFA/APACHE predictions
    # This is a template
    
    table3 = {
        'Method': ['Our Model', 'SOFA Score', 'APACHE II', 'Logistic Regression', 'Single-Organ LSTM'],
        'Cardiovascular AUROC': [0.XXX, 0.XXX, 0.XXX, 0.XXX, 0.XXX],
        'Respiratory AUROC': [0.XXX, 0.XXX, 0.XXX, 0.XXX, 0.XXX],
        'Renal AUROC': [0.XXX, 0.XXX, 0.XXX, 0.XXX, 0.XXX],
        'Hepatic AUROC': [0.XXX, 0.XXX, 0.XXX, 0.XXX, 0.XXX],
        'Neurological AUROC': [0.XXX, 0.XXX, 0.XXX, 0.XXX, 0.XXX],
        'Average AUROC': [0.XXX, 0.XXX, 0.XXX, 0.XXX, 0.XXX]
    }
    
    df = pd.DataFrame(table3)
    df.to_csv('results/table3_baseline_comparison.csv', index=False)
    print("Table 3 created: table3_baseline_comparison.csv")

if __name__ == "__main__":
    create_table1_demographics()
    create_table2_performance()
    create_table3_baseline_comparison()
    print("\nAll tables generated in results/")