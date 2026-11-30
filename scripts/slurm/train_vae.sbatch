#!/bin/bash
# Example Slurm launcher: GaussianVAE on one node with 4 GPUs. Resubmits itself after a time limit / preemption;
# the trainer resumes from runs/vae/latest.json. Adapt partition, account and paths to your cluster.
#SBATCH --job-name=gaussiandit-vae
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=48:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
RUN=${RUN:-runs/vae}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
# forward Slurm's warning signal to the trainer, which checkpoints and exits
trap 'kill -USR1 $PID 2>/dev/null' USR1
torchrun --standalone --nproc_per_node 4 scripts/train_vae.py --config configs/vae/gaussiandit_vae.json --out $RUN &
PID=$!
wait $PID; wait $PID
STATUS=$(python -c "import json; print(json.load(open('$RUN/latest.json'))['status'])" 2>/dev/null || echo missing)
echo "[vae] status=$STATUS"
[ "$STATUS" = "interrupted" ] && scontrol requeue "$SLURM_JOB_ID"
exit 0
