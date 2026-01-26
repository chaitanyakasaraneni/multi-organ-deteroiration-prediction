#!/bin/bash

# Multi-Organ Deterioration Prediction - Setup Script
# This script sets up the environment and prepares for running experiments

echo "=================================================="
echo "Multi-Organ Deterioration Prediction Setup"
echo "=================================================="

# Check Python version
echo -e "\n1. Checking Python version..."
python --version

# Create virtual environment (optional but recommended)
echo -e "\n2. Creating virtual environment..."
python -m venv venv
source venv/bin/activate

# Install dependencies
echo -e "\n3. Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary directories
echo -e "\n4. Creating directories..."
mkdir -p data/raw
mkdir -p data/preprocessed
mkdir -p checkpoints
mkdir -p logs
mkdir -p results
mkdir -p notebooks

echo -e "\nDirectory structure created:"
ls -la

# Download MIMIC-III data instructions
echo -e "\n5. MIMIC-III Data Setup"
echo "=================================================="
echo "To use real MIMIC-III data, you need to:"
echo "  1. Complete CITI training: https://mimic.mit.edu/docs/gettingstarted/"
echo "  2. Get credentialed access to MIMIC-III"
echo "  3. Download the database"
echo "  4. Place CSV files in data/raw/"
echo ""
echo "For now, the demo will use synthetic data."
echo "=================================================="

# Test installation
echo -e "\n6. Testing installation..."
python -c "import torch; import pandas; import numpy; import sklearn; import yaml; print('All core libraries imported successfully!')"

# Run quick model test
echo -e "\n7. Testing model architecture..."
cd src
python -c "from model import MultiOrganLSTM; import torch; model = MultiOrganLSTM(input_dim=30); x = torch.randn(8, 24, 30); pred, attn = model(x); print(f'Model test passed! Output shapes: {list(pred.keys())}')"
cd ..

echo -e "\n=================================================="
echo "Setup Complete!"
echo "=================================================="
echo -e "\nNext steps:"
echo "  1. Run demo: python demo.py"
echo "  2. Or start with notebooks for exploration"
echo "  3. Replace synthetic data with MIMIC-III when available"
echo ""
echo "=================================================="
