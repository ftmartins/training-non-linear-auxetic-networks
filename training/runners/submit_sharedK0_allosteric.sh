#!/bin/bash
#SBATCH -t 5-00:00:00
#SBATCH --qos=low
#SBATCH --partition=low
#SBATCH --requeue
#SBATCH --exclude=node17
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=20gb
#SBATCH --begin=now
#SBATCH --array=0-99
#SBATCH --job-name=allo_sharedK0
#SBATCH --output=/home1/felipetm/auxetic_networks/ensemble_training/Logs/%x_%A_%a.out
#SBATCH --error=/home1/felipetm/auxetic_networks/ensemble_training/Logs/%x_%A_%a.err

# Shared-initial-condition (shared K0) allosteric runs: targeted geometry,
# tasks 0-4 (all share the deep subtask input 1.0 -> output -0.8), the same
# N_SEEDS unscreened seeds in every task (seed = SHARED_K0_SEED_BASE + realization,
# training/src/good_realizations.py). Realization r therefore starts from
# identical stiffnesses in all 5 tasks.
#
#   task        = SLURM_ARRAY_TASK_ID / N_SEEDS
#   realization = SLURM_ARRAY_TASK_ID % N_SEEDS
#
# Output: ${OUT}/geometry_targeted/task_<t>/realization_<r>/   (separate tree;
# the canonical allosteric_nets_aug tree is never touched).
# Production settings: LAMMPS, LR 10, early stop at 1e-5 per subtask.
# Resubmitting the same array resumes from each run's saved state.

N_SEEDS=20
OUT=/data2/shared/felipetm/allosteric_nets_sharedK0
STEPS=${STEPS:-15000}

cd /home1/felipetm/auxetic_networks/ensemble_training/training/runners
eval "$(conda shell.bash hook)"
conda activate auxetic_nets

TASK=$((SLURM_ARRAY_TASK_ID / N_SEEDS))
REAL=$((SLURM_ARRAY_TASK_ID % N_SEEDS))
echo "Node: $(hostname)  Start: $(date)  TASK=${TASK} REAL=${REAL} STEPS=${STEPS}"

# Use the canonical targeted geometry files bit for bit (regenerating it from the
# geometry seed can differ at ~1e-15 across machines); the trainer loads them when present.
RUN_DIR=${OUT}/geometry_targeted/task_${TASK}/realization_${REAL}
GEOM_SRC=/data2/shared/felipetm/allosteric_nets_aug/geometry_targeted/task_0/realization_0
mkdir -p ${RUN_DIR}
for f in nodes.npy incidence_matrix.npy eq_lengths.npy; do
    [ -e ${RUN_DIR}/${f} ] || cp ${GEOM_SRC}/${f} ${RUN_DIR}/${f} || exit 3
done

python -u allosteric_trainer.py --task-id ${TASK} --realization-id ${REAL} \
    --training-steps ${STEPS} --output-dir ${OUT} --targeted-ensemble --shared-k0
EXIT_CODE=$?

if [ ${EXIT_CODE} -eq 0 ]; then
    python -u post_training_sweep.py --task-type allosteric --task ${TASK} --realization ${REAL} \
        --targeted-ensemble --output-dir ${OUT} --cost-hessian-solver jax_fire \
        --k-eigs 4 --n-hessian-traj-steps 20
    SWEEP_EXIT=$?
    python -u verify_and_plot_loss.py --task-type allosteric --task ${TASK} --realization ${REAL} \
        --targeted-ensemble --output-dir ${OUT}
    echo "SWEEP_EXIT=${SWEEP_EXIT}"
fi

echo "TRAIN_EXIT=${EXIT_CODE}  End: $(date)"
exit ${EXIT_CODE}
