#!/bin/bash
#SBATCH --job-name=train
#SBATCH --gres=shard:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Hay dung sbatch train.sh}"
source "${GPU_ENV:-/home/ubuntu/.venv/main}/bin/activate"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "Job $SLURM_JOB_ID on $(hostname)"
python -u train.py
