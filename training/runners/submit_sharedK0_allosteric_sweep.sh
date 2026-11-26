#!/bin/bash
#SBATCH -t 2-00:00:00
#SBATCH --qos=low
#SBATCH --partition=low
#SBATCH --requeue
#SBATCH --exclude=node17
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4gb
#SBATCH --begin=now
#SBATCH --job-name=allo_sharedK0_swp
#SBATCH --output=/home1/felipetm/auxetic_networks/ensemble_training/Logs/%x_%A_%a.out
#SBATCH --error=/home1/felipetm/auxetic_networks/ensemble_training/Logs/%x_%A_%a.err

# Sweep-only (no training) for shared-K0 allosteric runs whose in-job sweep was
# cancelled: it had gone to the FD-LAMMPS cost Hessian, which never finishes.
# JAX-FIRE autodiff cost Hessian, as every stored allosteric sweep used.
# Array index = SLURM_ARRAY_TASK_ID of the training array (1791296 layout):
#   task = idx / N_SEEDS, realization = idx % N_SEEDS
# Submit with the indices to redo, e.g. sbatch --array=0,3,6 submit_sharedK0_allosteric_sweep.sh

N_SEEDS=20
OUT=/data2/shared/felipetm/allosteric_nets_sharedK0

cd /home1/felipetm/auxetic_networks/ensemble_training/training/runners
eval "$(conda shell.bash hook)"
conda activate auxetic_nets

TASK=$((SLURM_ARRAY_TASK_ID / N_SEEDS))
REAL=$((SLURM_ARRAY_TASK_ID % N_SEEDS))
RUN_DIR=${OUT}/geometry_targeted/task_${TASK}/realization_${REAL}
echo "Node: $(hostname)  Start: $(date)  TASK=${TASK} REAL=${REAL}"
if [ ! -f ${RUN_DIR}/best_stiffnesses.npy ] || [ ! -f ${RUN_DIR}/mse1.npy ]; then
    echo "ERROR: training not finished in ${RUN_DIR}"; exit 2
fi

python -u post_training_sweep.py --task-type allosteric --task ${TASK} --realization ${REAL} \
    --targeted-ensemble --output-dir ${OUT} --cost-hessian-solver jax_fire \
    --k-eigs 4 --n-hessian-traj-steps 20
SWEEP_EXIT=$?
if [ ${SWEEP_EXIT} -eq 0 ]; then
    python -u verify_and_plot_loss.py --task-type allosteric --task ${TASK} --realization ${REAL} \
        --targeted-ensemble --output-dir ${OUT}
fi
echo "SWEEP_EXIT=${SWEEP_EXIT}  End: $(date)"
exit ${SWEEP_EXIT}
