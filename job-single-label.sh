#!/bin/bash
#SBATCH --job-name=hsd_single_label
#SBATCH --account=r00018
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/single_label_%j.out
#SBATCH --error=logs/single_label_%j.err

###############################################
# Load conda and activate environment
###############################################

module load conda
source ~/anaconda3/etc/profile.d/conda.sh
conda activate HSD

echo "Conda environment activated: $CONDA_DEFAULT_ENV"
echo "Python path: $(which python3)"
echo "--------------------------------------------"

###############################################
# Go to project directory
###############################################

cd ~/hsd-gab
echo "Current directory: $(pwd)"
echo "Running single-label experiment..."
echo "--------------------------------------------"

###############################################
# Run SINGLE-LABEL TRAINING
###############################################

python3 utils/main.py \
  --data_dir sing_label_data \
  --setting single \
  --split_dev \
  --use_confidence_dev \
  --confidence \
  --file data/sing_label_data/multiclass_SMOTE_single_label.npy

echo "--------------------------------------------"
echo "Finished Single-Label Training"

