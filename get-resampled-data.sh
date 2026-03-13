#!/bin/bash
#SBATCH --job-name=hsd_resample_cpu
#SBATCH --account=r00018
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/resample_cpu_%j.out
#SBATCH --error=logs/resample_cpu_%j.err

echo "--------------------------------------------"
echo "Loading conda module..."
module load conda

echo "Activating HSD environment..."
conda activate HSD

echo "Python path: $(which python3)"
echo "Conda env: $CONDA_DEFAULT_ENV"
echo "--------------------------------------------"

# Move to project root
cd ~/hsd-gab
echo "Running from: $(pwd)"
echo "--------------------------------------------"

############################################################
# 1:1 MULTICLASS RESAMPLING
############################################################
echo ">>> Starting 1:1 multiclass resampling..."
python3 utils/resampler.py
echo ">>> Finished 1:1 multiclass resampling."
echo "--------------------------------------------"

############################################################
# 2:1 MULTICLASS RESAMPLING
############################################################
echo ">>> Starting 2:1 multiclass resampling..."
python3 utils/resampler_2_1.py
echo ">>> Finished 2:1 multiclass resampling."
echo "--------------------------------------------"

############################################################
# 3:1 MULTICLASS RESAMPLING
############################################################
echo ">>> Starting 3:1 multiclass resampling..."
python3 utils/resampler_3_1.py
echo ">>> Finished 3:1 multiclass resampling."
echo "--------------------------------------------"

echo ">>> ALL RESAMPLING JOBS COMPLETE."
echo "--------------------------------------------"

