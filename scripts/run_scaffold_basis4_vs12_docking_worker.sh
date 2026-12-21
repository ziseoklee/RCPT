#!/usr/bin/env bash
set -Eeuo pipefail

# Re-evaluate collected Scaffold generations with QuickVina. Inference and the
# original drug-likeness evaluation are left untouched; docking is written to a
# separate directory below each completed run.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOWNSTREAM_ROOT="${DOWNSTREAM_ROOT:-${PROJECT_ROOT}/results/scaffold_basis4_vs12_downstream_260821}"
TASK_IDS="${TASK_IDS:?Set TASK_IDS.}"
WORKER_ID="${WORKER_ID:?Set WORKER_ID.}"
DOCKING_EXHAUSTIVENESS="${DOCKING_EXHAUSTIVENESS:-8}"
DOCKING_NUM_MODES="${DOCKING_NUM_MODES:-9}"
DOCKING_PAD="${DOCKING_PAD:-8.0}"
DOCKING_ARMS="${DOCKING_ARMS:-anchor n16_vcg4 n16_vcg12 n16_rcpt12 n64_vcg4 n64_vcg12 n64_rcpt12}"
EXPECTED_NUM_SAMPLES="${EXPECTED_NUM_SAMPLES:-16}"
WAIT_FOR_GENERATION="${WAIT_FOR_GENERATION:-0}"
PYTHON="${PROJECT_ROOT}/molecule/.venv/bin/python"
DATA_ROOT="${PROJECT_ROOT}/molecule/data/crossdocked"
DOCKING_ROOT="${DOWNSTREAM_ROOT}/docking"

read -r -a ARMS <<< "${DOCKING_ARMS//,/ }"
if (( ${#ARMS[@]} == 0 )) || ! [[ "${EXPECTED_NUM_SAMPLES}" =~ ^[1-9][0-9]*$ ]] || \
   [[ "${WAIT_FOR_GENERATION}" != "0" && "${WAIT_FOR_GENERATION}" != "1" ]]; then
    printf 'Invalid DOCKING_ARMS, EXPECTED_NUM_SAMPLES, or WAIT_FOR_GENERATION.\n' >&2
    exit 2
fi

export PYTHONPATH="${PROJECT_ROOT}/molecule/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
mkdir -p "${DOCKING_ROOT}/logs" "${DOCKING_ROOT}/status"

docking_complete() {
    local output_dir="$1"
    [[ -f "${output_dir}/complete" ]] || return 1
    "${PYTHON}" -c '
import csv, sys
path = sys.argv[1]
expected = int(sys.argv[2])
with open(path, newline="") as handle:
    rows = list(csv.DictReader(handle))
required = {"task_id", "sample_id", "docking_success", "qvina_affinity", "docking_error"}
raise SystemExit(not (len(rows) == expected and rows and required.issubset(rows[0])))
' "${output_dir}/samples.csv" "${EXPECTED_NUM_SAMPLES}"
}

read -r -a tasks <<< "${TASK_IDS//,/ }"
for task in "${tasks[@]}"; do
    if [[ "${WAIT_FOR_GENERATION}" == "1" ]]; then
        while true; do
            unit_candidates=("${DOWNSTREAM_ROOT}/task_${task}"/deploy_seed_*)
            if (( ${#unit_candidates[@]} == 1 )) && \
               [[ -f "${unit_candidates[0]}/complete" ]]; then
                break
            fi
            sleep 30
        done
    fi
    unit_candidates=("${DOWNSTREAM_ROOT}/task_${task}"/deploy_seed_*)
    if (( ${#unit_candidates[@]} != 1 )) || [[ ! -d "${unit_candidates[0]}" ]]; then
        printf 'worker=%s task=%s invalid downstream unit count=%s\n' \
            "${WORKER_ID}" "${task}" "${#unit_candidates[@]}" >&2
        exit 2
    fi
    unit="${unit_candidates[0]}"
    deploy_seed="${unit##*_}"
    for arm in "${ARMS[@]}"; do
        stage="${unit}/${arm}"
        run_candidates=("${stage}/ace_plus/runs"/*)
        if (( ${#run_candidates[@]} != 1 )) || [[ ! -d "${run_candidates[0]}" ]]; then
            printf 'worker=%s task=%s arm=%s invalid run count=%s\n' \
                "${WORKER_ID}" "${task}" "${arm}" "${#run_candidates[@]}" >&2
            exit 2
        fi
        run_dir="${run_candidates[0]}"
        output_dir="${run_dir}/docking_evaluation"
        log_path="${DOCKING_ROOT}/logs/task_${task}_${arm}.log"
        if docking_complete "${output_dir}"; then
            printf 'worker=%s task=%s arm=%s docking already complete\n' \
                "${WORKER_ID}" "${task}" "${arm}"
            continue
        fi

        mkdir -p "${output_dir}"
        printf 'worker=%s task=%s arm=%s docking start seed=%s\n' \
            "${WORKER_ID}" "${task}" "${arm}" "${deploy_seed}"
        set +e
        "${PYTHON}" -m evaluation.cli crossdocked \
            --run_dir "${run_dir}" \
            --data_root "${DATA_ROOT}" \
            --metrics druglikeness \
            --metrics docking \
            --expected_num_samples "${EXPECTED_NUM_SAMPLES}" \
            --output_dir "${output_dir}" \
            --docking_exhaustiveness "${DOCKING_EXHAUSTIVENESS}" \
            --docking_num_modes "${DOCKING_NUM_MODES}" \
            --docking_seed "${deploy_seed}" \
            --docking_pad "${DOCKING_PAD}" \
            2>&1 | tee -a "${log_path}"
        rc=${PIPESTATUS[0]}
        set -e
        if (( rc != 0 )); then
            printf 'worker=%s task=%s arm=%s docking failed rc=%s\n' \
                "${WORKER_ID}" "${task}" "${arm}" "${rc}" >&2
            exit "${rc}"
        fi
        touch "${output_dir}/complete"
        if ! docking_complete "${output_dir}"; then
            printf 'worker=%s task=%s arm=%s docking validation failed\n' \
                "${WORKER_ID}" "${task}" "${arm}" >&2
            exit 1
        fi
        printf 'worker=%s task=%s arm=%s docking complete\n' \
            "${WORKER_ID}" "${task}" "${arm}"
    done
done

date --iso-8601=seconds > "${DOCKING_ROOT}/status/worker_${WORKER_ID}.complete"
printf 'worker=%s all assigned docking stages complete\n' "${WORKER_ID}"
