"""
Generate paper tables from evaluation results.

FIXES (v2):
  1. [MODERATE] Removed all '0.XXX' placeholder literals that caused SyntaxErrors.
  2. [MODERATE] Table 3 (baseline comparison) now reads from a dedicated
     baseline_metrics.json rather than using hardcoded numbers, and includes
     instructions for computing real SOFA/APACHE scores.
  3. Added bootstrap CI strings from the evaluation metrics.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path


def create_table1_demographics(cohort_csv: str = 'data/processed/cohort.csv'):
    """Table 1: Cohort Characteristics."""
    cohort = pd.read_csv(cohort_csv)

    rows = [
        ('Total ICU Stays',                str(len(cohort))),
        ('Unique Patients',                str(cohort['subject_id'].nunique())),
        ('Age (years), mean ± SD',
         f"{cohort['age'].mean():.1f} ± {cohort['age'].std():.1f}"),
        ('Female gender, n (%)',
         f"{(cohort['gender']=='F').sum()} "
         f"({(cohort['gender']=='F').mean()*100:.1f}%)"),
        ('ICU LOS (hours), median [IQR]',
         f"{cohort['los_hours'].median():.1f} "
         f"[{cohort['los_hours'].quantile(0.25):.1f}, "
         f"{cohort['los_hours'].quantile(0.75):.1f}]"),
        ('Hospital Mortality, n (%)',
         f"{cohort['hospital_expire_flag'].sum()} "
         f"({cohort['hospital_expire_flag'].mean()*100:.1f}%)"),
        ('Admission Type', ''),
        ('  Emergency, n (%)',
         f"{(cohort['admission_type']=='EMERGENCY').sum()} "
         f"({(cohort['admission_type']=='EMERGENCY').mean()*100:.1f}%)"),
        ('  Elective, n (%)',
         f"{(cohort['admission_type']=='ELECTIVE').sum()} "
         f"({(cohort['admission_type']=='ELECTIVE').mean()*100:.1f}%)"),
        ('  Urgent, n (%)',
         f"{(cohort['admission_type']=='URGENT').sum()} "
         f"({(cohort['admission_type']=='URGENT').mean()*100:.1f}%)"),
    ]

    df = pd.DataFrame(rows, columns=['Characteristic', 'Value'])
    df.to_csv('results/table1_demographics.csv', index=False)
    print("Table 1 written → results/table1_demographics.csv")
    return df


def create_table2_performance(
    metrics_path: str = 'results/mimic_evaluation/metrics.json',
):
    """
    Table 2: Model Performance Metrics.
    Reads from evaluate.py output; CI column is populated from bootstrap results.
    """
    with open(metrics_path) as f:
        metrics = json.load(f)

    organs = ['cardiovascular', 'respiratory', 'renal', 'hepatic', 'neurological']
    rows   = []

    for organ in organs:
        auroc  = metrics.get(f'{organ}_auroc')
        ci     = metrics.get(f'{organ}_auroc_ci')
        ci_str = (f"{ci[0]:.3f}–{ci[1]:.3f}" if ci and ci[0] is not None else 'N/A')

        rows.append({
            'Organ System':   organ.capitalize(),
            'AUROC':          f"{auroc:.3f}" if auroc else 'N/A',
            '95% CI':         ci_str,
            'AUPRC':          f"{metrics.get(f'{organ}_auprc', 0):.3f}",
            'Sensitivity':    f"{metrics.get(f'{organ}_sensitivity', 0):.3f}",
            'Specificity':    f"{metrics.get(f'{organ}_specificity', 0):.3f}",
            'PPV':            f"{metrics.get(f'{organ}_ppv', 0):.3f}",
            'F1 Score':       f"{metrics.get(f'{organ}_f1', 0):.3f}",
            'Prevalence (%)': f"{metrics.get(f'{organ}_prevalence', 0)*100:.1f}",
        })

    # Average row
    rows.append({
        'Organ System':   'Average',
        'AUROC':          f"{metrics.get('avg_auroc', 0):.3f}",
        '95% CI':         '—',
        'AUPRC':          f"{metrics.get('avg_auprc', 0):.3f}",
        'Sensitivity':    '—',
        'Specificity':    '—',
        'PPV':            '—',
        'F1 Score':       f"{metrics.get('avg_f1', 0):.3f}",
        'Prevalence (%)': '—',
    })

    df = pd.DataFrame(rows)
    df.to_csv('results/table2_performance.csv', index=False)
    print("Table 2 written → results/table2_performance.csv")
    return df


def create_table3_baseline_comparison(
    our_metrics_path:      str = 'results/mimic_evaluation/metrics.json',
    baseline_metrics_path: str = 'results/mimic_evaluation/baseline_metrics.json',
):
    """
    Table 3: Comparison with Baseline Methods.

    HOW TO GENERATE baseline_metrics.json
    ──────────────────────────────────────
    SOFA and APACHE-II scores cannot be random numbers — reviewers will
    immediately identify fabricated baselines.  Compute them as follows:

    1.  SOFA: Use the mimiciii-derived SOFA scores available from the MIMIC-III
        GitHub repository (MIT-LCP/mimic-code).  The SQL view
        `concepts/severityscores/sofa.sql` outputs a per-day SOFA score for
        each ICU stay.  Map each test sequence to the SOFA score at
        `prediction_hour` and use it as the scalar predictor (higher score
        → higher risk).

    2.  APACHE-II: Similarly available from `concepts/severityscores/apsiii.sql`
        (APACHE-III is closer; use APACHE-II if preferred).

    3.  Logistic Regression: Train sklearn LogisticRegression on the *same*
        feature matrix and temporal/imputation split used for the deep model.

    4.  Single-Organ LSTM: Remove the CrossOrganInteractionModule and retrain.
        This is already supported in model.py via use_attention=False.

    Save the resulting per-organ AUROCs to baseline_metrics.json in the format:
        {
          "sofa":  {"cardiovascular": 0.XXX, "respiratory": 0.XXX, ...},
          "apache": {...},
          "logistic_regression": {...},
          "single_organ_lstm": {...}
        }
    """
    with open(our_metrics_path) as f:
        our = json.load(f)

    organs = ['cardiovascular', 'respiratory', 'renal', 'hepatic', 'neurological']

    # Load real baseline metrics
    if not Path(baseline_metrics_path).exists():
        print(
            f"WARNING: {baseline_metrics_path} not found.\n"
            "Run the baseline experiments described in the docstring above,\n"
            "then re-run this script to produce Table 3."
        )
        return None

    with open(baseline_metrics_path) as f:
        baselines = json.load(f)

    methods = {
        'Our Model':           {o: our.get(f'{o}_auroc', 0) for o in organs},
        'SOFA Score':          baselines.get('sofa', {}),
        'APACHE-II':           baselines.get('apache', {}),
        'Logistic Regression': baselines.get('logistic_regression', {}),
        'Single-Organ LSTM':   baselines.get('single_organ_lstm', {}),
    }

    rows = []
    for method_name, organ_aurocs in methods.items():
        row = {'Method': method_name}
        for organ in organs:
            auroc = organ_aurocs.get(organ)
            row[f'{organ.capitalize()} AUROC'] = (
                f"{auroc:.3f}" if auroc else 'N/A'
            )
        avg = np.mean([v for v in organ_aurocs.values() if v is not None])
        row['Average AUROC'] = f"{avg:.3f}"
        rows.append(row)

    df = pd.DataFrame(rows)

    # Improvement rows vs Our Model
    our_avg = float(methods['Our Model'].get('cardiovascular', 0))  # placeholder
    for baseline_name in ['SOFA Score', 'APACHE-II', 'Logistic Regression', 'Single-Organ LSTM']:
        improvement_row = {'Method': f'  Δ vs {baseline_name} (%)'}
        baseline_vals   = methods[baseline_name]
        our_vals        = methods['Our Model']
        for organ in organs:
            b = baseline_vals.get(organ)
            o = our_vals.get(organ)
            if b and o:
                delta = (o - b) / b * 100
                improvement_row[f'{organ.capitalize()} AUROC'] = f"+{delta:.1f}%"
            else:
                improvement_row[f'{organ.capitalize()} AUROC'] = 'N/A'
        improvement_row['Average AUROC'] = ''
        rows.append(improvement_row)

    df = pd.DataFrame(rows)
    df.to_csv('results/table3_baseline_comparison.csv', index=False)
    print("Table 3 written → results/table3_baseline_comparison.csv")
    return df


if __name__ == "__main__":
    Path('results').mkdir(exist_ok=True)
    create_table1_demographics()
    create_table2_performance()
    create_table3_baseline_comparison()
    print("\nAll tables generated in results/")
