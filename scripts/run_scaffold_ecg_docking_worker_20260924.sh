#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${ROOT:-${PROJECT_ROOT}/results/scaffold_ecg_svgd_fit16_deploy16_20260922}"
TASK_IDS="${TASK_IDS:?Set TASK_IDS.}"
WORKER_ID="${WORKER_ID:?Set WORKER_ID.}"
PYTHON="${PROJECT_ROOT}/molecule/.venv/bin/python"
DATA_ROOT="${PROJECT_ROOT}/molecule/data/crossdocked"
LOG_ROOT="${ROOT}/docking_ecg"

export PYTHONPATH="${PROJECT_ROOT}/molecule/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
mkdir -p "${LOG_ROOT}/logs" "${LOG_ROOT}/status"

read -r -a tasks <<< "${TASK_IDS//,/ }"
for task in "${tasks[@]}"; do
    mapfile -t runs < <(
        find "${ROOT}/task_${task}" -path '*/deploy_ecg*/ace_plus/runs/*/evaluation/samples.csv' \
            -printf '%h\n' | sort -u
    )
    if (( ${#runs[@]} != 1 )); then
        printf 'worker=%s task=%s expected one complete ECG run, found=%s\n' \
            "${WORKER_ID}" "${task}" "${#runs[@]}" >&2
        exit 2
    fi
    run_dir="${runs[0]%/evaluation}"
    output_dir="${run_dir}/docking_evaluation"
    log_path="${LOG_ROOT}/logs/task_${task}_ecg.log"

    if [[ -f "${output_dir}/complete" ]]; then
        printf 'worker=%s task=%s already complete\n' "${WORKER_ID}" "${task}"
        continue
    fi

    config="$(find "${ROOT}/task_${task}" -path '*/deploy_ecg*/ace_plus/hydra/.hydra/config.yaml' \
        -type f | tail -n 1)"
    docking_seed="$(${PYTHON} -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["benchmark"]["seed"])' "${config}")"
    mkdir -p "${output_dir}"
    printf 'worker=%s task=%s docking start seed=%s\n' "${WORKER_ID}" "${task}" "${docking_seed}"
    "${PYTHON}" -m evaluation.cli crossdocked \
        --run_dir "${run_dir}" \
        --data_root "${DATA_ROOT}" \
        --metrics druglikeness \
        --metrics docking \
        --expected_num_samples 16 \
        --output_dir "${output_dir}" \
        --docking_exhaustiveness 8 \
        --docking_num_modes 9 \
        --docking_seed "${docking_seed}" \
        --docking_pad 8.0 \
        2>&1 | tee -a "${log_path}"
    touch "${output_dir}/complete"
done

date --iso-8601=seconds > "${LOG_ROOT}/status/worker_${WORKER_ID}.complete"
