#!/bin/bash
#SBATCH --job-name=hsd_embeddings
#SBATCH --account=r00018
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/embeddings_%j.out
#SBATCH --error=logs/embeddings_%j.err

###############################################
# Load conda & activate environment
###############################################

module load conda
source ~/anaconda3/etc/profile.d/conda.sh
conda activate HSD

echo "Conda env: $CONDA_DEFAULT_ENV"
echo "Python path: $(which python3)"

###############################################
# Go to repo
###############################################

cd ~/hsd-gab

echo "Running embedding extraction using GPU..."
echo "---------------------------------------------"

###############################################
# Run extraction for TRAIN
###############################################

python3 utils/get-embeddings.py \
    --input data/ghc_train.tsv \
    --output_embeddings train_embeddings.npy \
    --output_labels train_labels.npy

###############################################
# Run extraction for TEST
###############################################

python3 utils/get-embeddings.py \
    --input data/ghc_test.tsv \
    --output_embeddings test_embeddings.npy \
    --output_labels test_labels.npy

echo "---------------------------------------------"

