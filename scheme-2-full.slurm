#!/bin/bash
#SBATCH --job-name=complex_labels
#SBATCH --account=r00018
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/complex_labels_%j.out
#SBATCH --error=logs/complex_labels_%j.err

set -e

echo "--------------------------------------"
echo "Loading conda environment..."
module load conda
conda activate HSD

echo "Environment: $CONDA_DEFAULT_ENV"
echo "Python path: $(which python3)"
echo "--------------------------------------"

cd /geode2/home/u080/saashr/BigRed200/hsd-gab
echo "Working directory: $(pwd)"
echo "--------------------------------------"

echo "Running complex-label scheme on ALL datasets..."
echo "--------------------------------------"

python3 utils/scheme-2-main.py

echo "--------------------------------------"
echo "ALL complex label runs COMPLETE"
echo "--------------------------------------"
