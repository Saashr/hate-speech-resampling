#!/bin/bash
#SBATCH --job-name=scheme2_full
#SBATCH --account=r00018
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/scheme2_full_%j.out
#SBATCH --error=logs/scheme2_full_%j.err

echo "--------------------------------------"
echo "Activating Conda Environment"
echo "--------------------------------------"

module load conda
conda activate HSD

echo "Conda env : $CONDA_DEFAULT_ENV"
echo "Python    : $(which python3)"
echo "--------------------------------------"

# Move to project root
cd /geode2/home/u080/saashr/BigRed200/hsd-gab || exit 1

echo "Working directory: $(pwd)"
echo "--------------------------------------"

echo "RUNNING SCHEME-2 MULTI-LABEL CLASSIFICATION"
echo "--------------------------------------"

python3 utils/scheme-2-complex-labels.py

EXIT_CODE=$?

echo "--------------------------------------"
if [ $EXIT_CODE -eq 0 ]; then
    echo "SCHEME-2 FULL RUN COMPLETED SUCCESSFULLY"
else
    echo "SCHEME-2 FULL RUN FAILED WITH CODE $EXIT_CODE"
fi
echo "--------------------------------------"

