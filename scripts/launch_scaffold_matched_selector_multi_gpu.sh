#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PILOT_SEED="${PILOT_SEED:-2016153973}"
CALIBRATION_SEED="${CALIBRATION_SEED:-30330033}"
HOLDOUT_SEED="${HOLDOUT_SEED:-40330039}"
GPU_DEVICES="${GPU_DEVICES:-0 1 2 3}"
SESSION_PREFIX="${SESSION_PREFIX:-scaffold_matched_selector}"
SOURCE_STUDY_ROOT="${SOURCE_STUDY_ROOT:?Set SOURCE_STUDY_ROOT to a complete stabilized N=8 study.}"
STUDY_ROOT="${STUDY_ROOT:-${PROJECT_ROOT}/results/rcpt_main/scaffold_matched_selector_audit/full76_pilot${PILOT_SEED}_cal16_hold16}"
WORKER="${PROJECT_ROOT}/scripts/run_scaffold_matched_selector_worker.sh"
ANALYZER="${PROJECT_ROOT}/molecule/scripts/analyze_scaffold_matched_selector_audit.py"
ACE_ENV_ACTIVATE="${ACE_ENV_ACTIVATE:-${PROJECT_ROOT}/ace_env/bin/activate}"
if [[ ! -f "${ACE_ENV_ACTIVATE}" && \
      -f "${PROJECT_ROOT}/molecule/.venv/bin/activate" ]]; then
    ACE_ENV_ACTIVATE="${PROJECT_ROOT}/molecule/.venv/bin/activate"
fi
JOBS_FILE="${STUDY_ROOT}/jobs.tsv"
STATUS_ROOT="${STUDY_ROOT}/status"
LOG_ROOT="${STUDY_ROOT}/logs"

read -r -a devices <<<"${GPU_DEVICES//,/ }"
if [[ "${#devices[@]}" -eq 0 ]]; then
    printf 'GPU_DEVICES must be nonempty.\n' >&2
    exit 2
fi
for device in "${devices[@]}"; do
    if [[ ! "${device}" =~ ^[0-9]+$ ]]; then
        printf 'Invalid GPU device: %q\n' "${device}" >&2
        exit 2
    fi
done
if [[ ! -d "${SOURCE_STUDY_ROOT}" ]]; then
    printf 'Missing source study: %s\n' "${SOURCE_STUDY_ROOT}" >&2
    exit 2
fi

mkdir -p "${STUDY_ROOT}" "${STATUS_ROOT}" "${LOG_ROOT}"
{
    for task_root in "${SOURCE_STUDY_ROOT}"/task_*; do
        [[ -d "${task_root}/pilot_${PILOT_SEED}" ]] || continue
        task_id="${task_root##*/task_}"
        [[ "${task_id}" =~ ^[1-9][0-9]*$ ]] || continue
        printf '%s\n' "${task_id}"
    done
} | sort -n >"${JOBS_FILE}"
job_count="$(wc -l <"${JOBS_FILE}")"
if [[ "${job_count}" -ne 76 ]]; then
    printf 'Expected 76 source task units, found %s in %s\n' \
        "${job_count}" "${SOURCE_STUDY_ROOT}" >&2
    exit 1
fi

config_file="${STATUS_ROOT}/study_config.tsv"
{
    printf 'pilot_seed\t%s\n' "${PILOT_SEED}"
    printf 'calibration_seed\t%s\n' "${CALIBRATION_SEED}"
    printf 'holdout_seed\t%s\n' "${HOLDOUT_SEED}"
    printf 'source_study_root\t%s\n' "$(realpath "${SOURCE_STUDY_ROOT}")"
    printf 'jobs_sha256\t%s\n' "$(sha256sum "${JOBS_FILE}" | cut -d' ' -f1)"
    printf 'gpu_devices\t%s\n' "${devices[*]}"
} >"${config_file}"

num_shards="${#devices[@]}"
for shard_index in "${!devices[@]}"; do
    session="${SESSION_PREFIX}_gpu${devices[shard_index]}"
    if tmux has-session -t "${session}" 2>/dev/null; then
        printf 'tmux session already exists: %s\n' "${session}" >&2
        exit 1
    fi
done
finalizer_session="${SESSION_PREFIX}_finalize"
if tmux has-session -t "${finalizer_session}" 2>/dev/null; then
    printf 'tmux session already exists: %s\n' "${finalizer_session}" >&2
    exit 1
fi

for shard_index in "${!devices[@]}"; do
    device="${devices[shard_index]}"
    session="${SESSION_PREFIX}_gpu${device}"
    log="${LOG_ROOT}/worker_${shard_index}_gpu${device}.log"
    tmux new-session -d -s "${session}" \
        "cd '${PROJECT_ROOT}' && env \
        STUDY_ROOT='${STUDY_ROOT}' \
        SOURCE_STUDY_ROOT='${SOURCE_STUDY_ROOT}' \
        JOBS_FILE='${JOBS_FILE}' \
        SHARD_INDEX='${shard_index}' \
        NUM_SHARDS='${num_shards}' \
        GPU_DEVICE='${device}' \
        PILOT_SEED='${PILOT_SEED}' \
        CALIBRATION_SEED='${CALIBRATION_SEED}' \
        HOLDOUT_SEED='${HOLDOUT_SEED}' \
        bash '${WORKER}' >'${log}' 2>&1"
done

finalize_script="${STUDY_ROOT}/finalize.sh"
{
    printf '#!/usr/bin/env bash\n'
    printf 'set -Eeuo pipefail\n'
    printf 'while [[ "$(find %q -maxdepth 1 -name %q | wc -l)" -lt %q ]]; do sleep 15; done\n' \
        "${STATUS_ROOT}" 'worker_*.done' "${num_shards}"
    printf 'if [[ "$(find %q -maxdepth 1 -name %q | wc -l)" -ne %q ]]; then exit 1; fi\n' \
        "${STATUS_ROOT}" 'worker_*.success' "${num_shards}"
    printf 'source %q\n' "${ACE_ENV_ACTIVATE}"
    printf 'export PYTHONPATH=%q\n' "${PROJECT_ROOT}:${PROJECT_ROOT}/molecule/src"
    printf 'python %q --study-root %q --expected-units 76\n' \
        "${ANALYZER}" "${STUDY_ROOT}"
} >"${finalize_script}"
chmod +x "${finalize_script}"
tmux new-session -d -s "${finalizer_session}" \
    "cd '${PROJECT_ROOT}' && bash '${finalize_script}' >'${LOG_ROOT}/finalize.log' 2>&1"

printf 'Launched %s matched-selector units across %s GPUs.\n' \
    "${job_count}" "${num_shards}"
printf 'Study root: %s\n' "${STUDY_ROOT}"
printf 'Sessions:\n'
for device in "${devices[@]}"; do
    printf '  %s_gpu%s\n' "${SESSION_PREFIX}" "${device}"
done
printf '  %s\n' "${finalizer_session}"
