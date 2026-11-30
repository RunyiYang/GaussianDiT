#!/bin/bash
# Example Slurm launcher: GaussianDiT-B on one node with 8 GPUs. Resubmits itself after a time limit / preemption;
# the trainer resumes from runs/dit_b/latest.json. With 4 GPUs use a config with data.accum = 2.
#SBATCH --job-name=gaussiandit-dit
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=48
#SBATCH --mem=600G
#SBATCH --time=48:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
RUN=${RUN:-runs/dit_b}
CONFIG=${CONFIG:-configs/dit/gaussiandit_b.json}
export OMP_NUM_THREADS=6
trap 'kill -USR1 $PID 2>/dev/null' USR1
torchrun --standalone --nproc_per_node 8 scripts/train_dit.py --config $CONFIG --out $RUN &
PID=$!
wait $PID; wait $PID
STATUS=$(python -c "import json; print(json.load(open('$RUN/latest.json'))['status'])" 2>/dev/null || echo missing)
echo "[dit] status=$STATUS"
[ "$STATUS" = "interrupted" ] && scontrol requeue "$SLURM_JOB_ID"
exit 0
