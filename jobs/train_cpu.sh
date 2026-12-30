#!/bin/bash
#SBATCH --job-name=train_cpu
#SBATCH --partition=day
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=%x_%j.out

# Trains one attention-free GRU (GRU, attention 0, lr 0.001, hidden) until
# early stopping, on a CPU. Pass the dataset name, e.g.:
#   sbatch jobs/train_cpu.sh passive 512 taskdec adam
#   sbatch jobs/train_cpu.sh passive_question_first 256 taskdec adam
#   sbatch jobs/train_cpu.sh passive_question_main 1024 taskdec adam
# Running the same command again trains another model (_1, _2, ...) with a new seed.
# Add "taskdec" to give the task word to the decoder instead of the encoder:
#   sbatch jobs/train_cpu.sh passive 512 taskdec

DATASET=$1

module reset
module load miniconda
conda activate mtl

cd ~/mtl-transformations

echo "Dataset: $DATASET"
echo "Node: $(hostname)"
python -c "import torch; print('torch', torch.__version__, '| GPU available:', torch.cuda.is_available())"

HIDDEN=$2
python -u seq2seq.py $DATASET $DATASET GRU 0 0.001 $HIDDEN "${@:3}"

ls -ltr models/${DATASET}_GRU_0_0.001_${HIDDEN}_*/
