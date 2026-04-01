# AI-Driven Early-Warning System for Predicting Multi-Organ Deterioration in Critical Care Patients

## Overview
This repository contains the implementation of a deep learning-based early warning system for predicting multi-organ deterioration in ICU patients. The system leverages temporal clinical data to provide early detection of organ dysfunction across multiple systems (cardiovascular, respiratory, renal, hepatic, and neurological).

![Proposed System Architecture](images/architecture.png)

## System Architecture
- **Input**: Time-series clinical data (vitals, lab values, treatments)
- **Model**: Bidirectional LSTM with attention mechanism
- **Output**: Multi-label predictions for organ-specific deterioration risk
- **Explainability**: SHAP values and attention weights for clinical interpretability

## Key Features
- Multi-organ simultaneous prediction (5 organ systems)
- Temporal attention mechanism for identifying critical time windows
- Integration with existing clinical scores (SOFA, APACHE II)
- Real-time prediction capability
- Explainable predictions for clinical decision support

## Dataset
- MIMIC-III Clinical Database (https://mimic.mit.edu/)
- ICU stays > 24 hours
- Focus on first 48 hours of ICU admission

## Citation
```
Indian Patent Application No. 202541133409
"AI-Driven Early-Warning System for Predicting Multi-Organ Deterioration in Critical Care Patients"
Filed: December 30, 2025
```

## Requirements
See requirements.txt for full dependencies.

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Preprocess data
python src/data_preprocessing.py

# Train model
python src/train.py --config configs/model_config.yaml

# Evaluate
python src/evaluate.py --model checkpoints/best_model.pt
```

## Project Structure
```
multi_organ_prediction/
├── data/                   # Data directory (not included)
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
├── configs/
│   └── model_config.yaml
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   └── 02_model_evaluation.ipynb
├── results/
└── requirements.txt
```

## Performance Metrics
- AUROC for each organ system
- Early warning time (hours before deterioration)
- Sensitivity/Specificity at clinical thresholds
- Comparison with SOFA, APACHE II, and other baselines

## Authors
Chaitanya Krishna Kasaraneni, Sarmista Thalapaneni

## License
Research use only. A patent application has been filed and is currently published under Indian Patent Application No. `202541133409`.
