#!/bin/bash
#SBATCH --job-name=hsd_embed_gpu
#SBATCH --account=r00018
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/embeds_gpu_%j.out
#SBATCH --error=logs/embeds_gpu_%j.err

echo "Loading conda module..."
module load conda

echo "Activating HSD environment..."
conda activate HSD

echo "Python: $(which python3)"
echo "ENV: $CONDA_DEFAULT_ENV"
echo "---------------------------------------------------"

cd ~/hsd-gab
echo "Running from: $(pwd)"

echo "Checking GPU..."
nvidia-smi
echo "---------------------------------------------------"

########################################################
# TRAIN embeddings
########################################################
echo "Extracting TRAIN embeddings..."
python3 utils/get-embeddings_new.py \
    --input ghc_train.tsv \
    --output_embeddings train_embeddings.npy \
    --output_labels train_labels.npy

########################################################
# TEST embeddings
########################################################
echo "Extracting TEST embeddings..."
python3 utils/get-embeddings_new.py \
    --input ghc_test.tsv \
    --output_embeddings test_embeddings.npy \
    --output_labels test_labels.npy

echo "---------------------------------------------------"
echo "GPU embedding extraction COMPLETE."
