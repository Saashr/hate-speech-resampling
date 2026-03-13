#!/bin/bash
#SBATCH --job-name=hsd_convert_single
#SBATCH --account=r00018
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/convert_single_%j.out
#SBATCH --error=logs/convert_single_%j.err

module load conda
conda activate HSD

cd ~/hsd-gab

echo "Converting 1:1 resampled to single-label..."
bash convert_multilabel_to_single.sh

echo "Converting 2:1 resampled to single-label..."
bash convert_multilabel_to_single2_1.sh

echo "Converting 3:1 resampled to single-label..."
bash convert_multilabel_to_single3_1.sh

echo "-----------------------------------------"
echo "SINGLE-LABEL CONVERSION COMPLETE."

