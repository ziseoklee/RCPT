#!/usr/bin/env bash
set -Eeuo pipefail

# Launch the five-pocket scaffold simple-baseline study in resumable tmux
# workers. Each pocket/seed unit stays on one GPU and uses paired pilot and
# deployment seeds across all methods.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_IDS="${TASK_IDS:-33 16 39 78 40}"
PILOT_SEEDS="${PILOT_SEEDS:-271828}"
CALIBRATION_SEED_BASES="${CALIBRATION_SEED_BASES:-30000033}"
DEPLOY_SEED_BASES="${DEPLOY_SEED_BASES:-10000019}"
POCKET_SEED_STRIDE="${POCKET_SEED_STRIDE:-10000}"
GPU_DEVICES="${GPU_DEVICES:-0 1}"
BASELINE_CONFIGS="${BASELINE_CONFIGS:-alpha050 ridge1e2 rank2 ema09 clip025}"
RUN_DOCKING="${RUN_DOCKING:-1}"
PILOT_PARTICLES="${PILOT_PARTICLES:-8}"
DEPLOY_PARTICLES="${DEPLOY_PARTICLES:-64}"
DEPLOY_TRIALS="${DEPLOY_TRIALS:-1}"
NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS:-500}"
STUDY_ROOT="${STUDY_ROOT:-${PROJECT_ROOT}/results/rcpt_main/scaffold_simple_baselines/five_pocket_n8_deploy64}"
SESSION_PREFIX="${SESSION_PREFIX:-scaffold_simple}"

read -r -a tasks <<<"${TASK_IDS//,/ }"
read -r -a pilot_seeds <<<"${PILOT_SEEDS//,/ }"
read -r -a calibration_seed_bases <<<"${CALIBRATION_SEED_BASES//,/ }"
read -r -a deploy_seed_bases <<<"${DEPLOY_SEED_BASES//,/ }"
read -r -a gpus <<<"${GPU_DEVICES//,/ }"
if [[ "${#tasks[@]}" -eq 0 || "${#gpus[@]}" -eq 0 ]]; then
    printf 'TASK_IDS and GPU_DEVICES must be nonempty.\n' >&2
    exit 2
fi
if [[ "${#pilot_seeds[@]}" -ne "${#deploy_seed_bases[@]}" ]] ||
   [[ "${#pilot_seeds[@]}" -ne "${#calibration_seed_bases[@]}" ]]; then
    printf 'PILOT_SEEDS, CALIBRATION_SEED_BASES, and DEPLOY_SEED_BASES must have equal length.\n' >&2
    exit 2
fi
if ! command -v tmux >/dev/null 2>&1; then
    printf 'tmux is required by this launcher.\n' >&2
    exit 1
fi

mkdir -p "${STUDY_ROOT}/logs" "${STUDY_ROOT}/status"
job_file="${STUDY_ROOT}/jobs.tsv"
printf 'task_id\treplicate\tpilot_seed\tcalibration_seed\tdeploy_seed\n' >"${job_file}"
for replicate in "${!pilot_seeds[@]}"; do
    for task_id in "${tasks[@]}"; do
        calibration_seed=$((
            calibration_seed_bases[replicate] + task_id * POCKET_SEED_STRIDE
        ))
        deploy_seed=$((
            deploy_seed_bases[replicate] + task_id * POCKET_SEED_STRIDE
        ))
        printf '%s\t%s\t%s\t%s\t%s\n' \
            "${task_id}" "${replicate}" \
            "${pilot_seeds[$replicate]}" \
            "${calibration_seed}" \
            "${deploy_seed}" \
            >>"${job_file}"
    done
done

worker_count="${#gpus[@]}"
for worker_index in "${!gpus[@]}"; do
    session="${SESSION_PREFIX}_gpu${gpus[$worker_index]}"
    if tmux has-session -t "${session}" 2>/dev/null; then
        printf 'tmux session already exists: %s\n' "${session}" >&2
        exit 1
    fi
    log="${STUDY_ROOT}/logs/worker_${worker_index}_gpu${gpus[$worker_index]}.log"
    command="cd $(printf '%q' "${PROJECT_ROOT}") && "
    command+="JOB_FILE=$(printf '%q' "${job_file}") "
    command+="WORKER_INDEX=${worker_index} WORKER_COUNT=${worker_count} "
    command+="GPU_DEVICE=${gpus[$worker_index]} "
    command+="STUDY_ROOT=$(printf '%q' "${STUDY_ROOT}") "
    command+="BASELINE_CONFIGS=$(printf '%q' "${BASELINE_CONFIGS}") "
    command+="RUN_DOCKING=${RUN_DOCKING} "
    command+="PILOT_PARTICLES=${PILOT_PARTICLES} "
    command+="DEPLOY_PARTICLES=${DEPLOY_PARTICLES} "
    command+="DEPLOY_TRIALS=${DEPLOY_TRIALS} "
    command+="NUM_SAMPLING_STEPS=${NUM_SAMPLING_STEPS} "
    command+="bash scripts/run_scaffold_simple_baseline_worker.sh "
    command+="2>&1 | tee $(printf '%q' "${log}")"
    tmux new-session -d -s "${session}" "bash -lc $(printf '%q' "${command}")"
    printf 'launched %s on GPU %s\n' "${session}" "${gpus[$worker_index]}"
done

finalizer="${SESSION_PREFIX}_finalize"
if tmux has-session -t "${finalizer}" 2>/dev/null; then
    printf 'tmux session already exists: %s\n' "${finalizer}" >&2
    exit 1
fi
final_command="cd $(printf '%q' "${PROJECT_ROOT}") && "
final_command+="while [ \$(find $(printf '%q' "${STUDY_ROOT}/status") "
final_command+="-maxdepth 1 \\( -name 'worker_*.done' -o -name 'worker_*.failed' \\) "
final_command+="| wc -l) -lt ${worker_count} ]; "
final_command+="do sleep 30; done; "
final_command+="source ace_env/bin/activate && cd molecule && "
final_command+="export PYTHONPATH=$(printf '%q' "${PROJECT_ROOT}:${PROJECT_ROOT}/molecule/src") && "
final_command+="uv run --frozen --offline python scripts/analyze_scaffold_simple_baseline_matrix.py "
final_command+="--study-root $(printf '%q' "${STUDY_ROOT}") "
final_command+="--data-root $(printf '%q' "${PROJECT_ROOT}/molecule/data/crossdocked") "
final_command+="2>&1 | tee $(printf '%q' "${STUDY_ROOT}/logs/finalize.log")"
tmux new-session -d -s "${finalizer}" \
    "bash -lc $(printf '%q' "${final_command}")"

printf '\nStudy root: %s\n' "${STUDY_ROOT}"
printf 'Jobs: %s pockets x %s seed(s) = %s units\n' \
    "${#tasks[@]}" "${#pilot_seeds[@]}" \
    "$(( ${#tasks[@]} * ${#pilot_seeds[@]} ))"
printf 'Finalizer: %s\n' "${finalizer}"
printf 'When complete, read %s/analysis/report.md\n' "${STUDY_ROOT}"
