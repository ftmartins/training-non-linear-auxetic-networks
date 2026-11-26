#!/bin/bash
#SBATCH -t 5-00:00:00
#SBATCH --qos=low
#SBATCH --partition=low
#SBATCH --requeue
#SBATCH --exclude=node17
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --begin=now
#SBATCH --array=0-139
#SBATCH --job-name=aux_sharedK0
#SBATCH --output=/home1/felipetm/auxetic_networks/ensemble_training/Logs/%x_%A_%a.out
#SBATCH --error=/home1/felipetm/auxetic_networks/ensemble_training/Logs/%x_%A_%a.err

# Shared-initial-condition (shared K0) auxetic runs on the stored Network A:
# targeted tasks 1-7 (all share the deep subtask eps=-0.2, nu=-0.8), the same
# N_SEEDS unscreened seeds in every task (seed = SHARED_K0_SEED_BASE + realization,
# training/src/good_realizations.py). Realization r therefore starts from
# identical stiffnesses in all 7 tasks.
#
#   task        = FIRST_TASK + SLURM_ARRAY_TASK_ID / N_SEEDS
#   realization = SLURM_ARRAY_TASK_ID % N_SEEDS
#
# Output: ${OUT}/jax/task_<tt>/realization_<rr>/   (separate tree; the
# canonical targeted_results_sqr_aug tree is never touched).
# Production settings: JAX, config defaults (LR 3e-3, 5000 steps).
# Resubmitting the same array resumes from each run's checkpoint.

N_SEEDS=20
FIRST_TASK=1
OUT=/data2/shared/felipetm/auxetic_networks/targeted_results_sharedK0

cd /home1/felipetm/auxetic_networks/ensemble_training/training/runners
eval "$(conda shell.bash hook)"
conda activate auxetic_nets

TASK=$((FIRST_TASK + SLURM_ARRAY_TASK_ID / N_SEEDS))
REAL=$((SLURM_ARRAY_TASK_ID % N_SEEDS))
echo "Node: $(hostname)  Start: $(date)  TASK=${TASK} REAL=${REAL}"

python -u targeted_ensemble_runner.py --mode single --task ${TASK} --realization ${REAL} \
    --gradient-method jax --network-type jammed --verbose \
    --network-file ../../base/networks/auxetic_network_A.npz \
    --results-dir ${OUT} --shared-k0
EXIT_CODE=$?

if [ ${EXIT_CODE} -eq 0 ]; then
    python -u post_training_sweep.py --task-type targeted --task ${TASK} --realization ${REAL} \
        --results-dir ${OUT} --network-type jammed --gradient-method jax \
        --k-eigs 4 --n-hessian-traj-steps 20
    SWEEP_EXIT=$?
    python -u verify_and_plot_loss.py --task-type targeted --task ${TASK} --realization ${REAL} \
        --results-dir ${OUT} --network-type jammed --gradient-method jax
    echo "SWEEP_EXIT=${SWEEP_EXIT}"
fi

echo "TRAIN_EXIT=${EXIT_CODE}  End: $(date)"
exit ${EXIT_CODE}
