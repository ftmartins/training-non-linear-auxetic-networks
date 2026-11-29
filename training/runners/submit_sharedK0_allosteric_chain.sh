#!/bin/bash
#SBATCH -t 5-00:00:00
#SBATCH --qos=low
#SBATCH --partition=low
#SBATCH --requeue
#SBATCH --exclude=node17
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4gb
#SBATCH --begin=now
#SBATCH --output=/home1/felipetm/auxetic_networks/ensemble_training/Logs/%x_%A_%a.out
#SBATCH --error=/home1/felipetm/auxetic_networks/ensemble_training/Logs/%x_%A_%a.err

# Gated shared-K0 allosteric runs (targeted geometry, tasks 0-4, deep subtask
# input 1.0 -> output -0.8 shared by all five). Same layout and settings as
# submit_sharedK0_allosteric.sh, but:
#   array index = realization id (any non-negative integer; seed = 7_000_000 + r)
#   TASK        = passed with --export (defaults to GATE_TASK)
# The gate task (task 2, the hardest to train) runs first. When a gate run
# converges (both subtasks below 1e-5 of their initial MSE, the trainer's
# early-stop rule), this job submits the same realization for FOLLOW_TASKS,
# so seeds that fail the gate spend no compute on the other tasks.
#
# Submit the gate:   sbatch --job-name=allo_sK0_t2 --array=20-59 submit_sharedK0_allosteric_chain.sh
# Follow-up jobs are named allo_sK0_t<task>. Resubmitting the same task and
# realization resumes from the run's saved state.
# MaxRSS of the earlier shared-K0 jobs was ~1.5 GB, hence 4 GB here.

GATE_TASK=2
FOLLOW_TASKS="0 1 3 4"
TASK=${TASK:-${GATE_TASK}}
REAL=${SLURM_ARRAY_TASK_ID}
OUT=/data2/shared/felipetm/allosteric_nets_sharedK0
STEPS=${STEPS:-15000}
SCRIPT=/home1/felipetm/auxetic_networks/ensemble_training/training/runners/submit_sharedK0_allosteric_chain.sh
export PATH=/usr/global/ubuntu/slurm/23.02.3.multimpi/bin:$PATH

cd /home1/felipetm/auxetic_networks/ensemble_training/training/runners
eval "$(conda shell.bash hook)"
conda activate auxetic_nets

echo "Node: $(hostname)  Start: $(date)  TASK=${TASK} REAL=${REAL} STEPS=${STEPS}"

# Canonical targeted geometry files, bit for bit (see submit_sharedK0_allosteric.sh).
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
    python - "${RUN_DIR}" <<'EOF'
import sys, numpy as np
d = sys.argv[1]
m1, m2 = np.load(f"{d}/mse1.npy"), np.load(f"{d}/mse2.npy")
n = min(len(m1), len(m2))
ok = bool(np.any((m1[:n] / m1[0] < 1e-5) & (m2[:n] / m2[0] < 1e-5)))
print(f"CONVERGED={int(ok)}")
sys.exit(0 if ok else 1)
EOF
    CONVERGED=$(( $? == 0 ))

    # Chain before the sweep so the follow-up tasks start as early as possible.
    # The marker file keeps a requeued gate job from submitting them twice.
    MARK=${RUN_DIR}/chain_submitted.txt
    if [ ${TASK} -eq ${GATE_TASK} ] && [ ${CONVERGED} -eq 1 ] && [ ! -e ${MARK} ]; then
        for t in ${FOLLOW_TASKS}; do
            sbatch --job-name=allo_sK0_t${t} --export=ALL,TASK=${t} --array=${REAL} ${SCRIPT} \
                | tee -a ${MARK}
        done
    fi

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
