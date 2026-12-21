#!/usr/bin/env bash
set -Eeuo pipefail

# Re-run evaluation for an already completed ACE-vs-ACE+ benchmark after an
# evaluator/post-processing fix, then regenerate the comparison. Inference SDFs
# are never modified. Existing evaluation CSVs are replaced intentionally; the
# original evaluation logs remain under logs/.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

OUTPUT_ROOT="${1:-outputs/ace_vs_ace_plus_crossdocked/ace_vs_ace_plus_01}"
EXPECTED_NUM_SAMPLES="${EXPECTED_NUM_SAMPLES:-5}"
EVALUATION_METRICS="${EVALUATION_METRICS:-druglikeness,docking}"
DOCKING_EXHAUSTIVENESS="${DOCKING_EXHAUSTIVENESS:-8}"
DOCKING_NUM_MODES="${DOCKING_NUM_MODES:-9}"
DOCKING_SEED="${DOCKING_SEED:-42}"
DOCKING_PAD="${DOCKING_PAD:-8.0}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

LOG_DIR="${OUTPUT_ROOT}/logs"
STATUS_DIR="${OUTPUT_ROOT}/status"
COMPARISON_DIR="${OUTPUT_ROOT}/comparison"
MASTER_LOG="${LOG_DIR}/reevaluation.log"
BACKUP_TAG="$(date '+%Y%m%d_%H%M%S')"
mkdir -p "${LOG_DIR}" "${STATUS_DIR}" "${COMPARISON_DIR}"
exec > >(tee -a "${MASTER_LOG}") 2>&1

timestamp() {
    date '+%Y-%m-%d %H:%M:%S'
}

resolve_run_dir() {
    local method="$1"
    local status_path="${STATUS_DIR}/${method}.run_dir"
    if [[ -s "${status_path}" ]]; then
        cat "${status_path}"
        return
    fi

    local -a candidates=("${OUTPUT_ROOT}/${method}/runs"/*)
    if (( ${#candidates[@]} != 1 )) || [[ ! -d "${candidates[0]}" ]]; then
        printf 'Could not uniquely resolve %s run directory under %s\n' "${method}" "${OUTPUT_ROOT}" >&2
        return 1
    fi
    printf '%s\n' "${candidates[0]}"
}

run_evaluation() {
    local method="$1"
    local run_dir="$2"
    local log_path="${LOG_DIR}/${method}_reevaluation.log"
    local -a metric_args=()
    local -a metrics=()
    IFS=',' read -r -a metrics <<< "${EVALUATION_METRICS}"
    for metric in "${metrics[@]}"; do
        metric_args+=(--metrics "${metric}")
    done

    if [[ -d "${run_dir}/evaluation" ]]; then
        local backup_dir="${run_dir}/evaluation_before_qvina_fix_${BACKUP_TAG}"
        cp -a "${run_dir}/evaluation" "${backup_dir}"
        printf '[%s][%s] Preserved previous evaluation at %s\n' \
            "$(timestamp)" "${method}" "${backup_dir}"
    fi

    printf '%s\tevaluation_running\trun_dir=%s\n' "$(timestamp)" "${run_dir}" \
        > "${STATUS_DIR}/${method}.reevaluation.status"
    printf '[%s][%s] Re-evaluating %s\n' "$(timestamp)" "${method}" "${run_dir}"
    set +e
    uv run python -m evaluation.cli crossdocked \
        --run_dir "${run_dir}" \
        --data_root data/crossdocked \
        "${metric_args[@]}" \
        --expected_num_samples "${EXPECTED_NUM_SAMPLES}" \
        --docking_exhaustiveness "${DOCKING_EXHAUSTIVENESS}" \
        --docking_num_modes "${DOCKING_NUM_MODES}" \
        --docking_seed "${DOCKING_SEED}" \
        --docking_pad "${DOCKING_PAD}" \
        2>&1 | sed -u "s/^/[${method}:reevaluation] /" | tee -a "${log_path}"
    local exit_code=${PIPESTATUS[0]}
    set -e
    printf '%s\n' "${exit_code}" > "${STATUS_DIR}/${method}_reevaluation.exit_code"
    if (( exit_code != 0 )); then
        printf '%s\tevaluation_failed\texit_code=%s log=%s\n' \
            "$(timestamp)" "${exit_code}" "${log_path}" > "${STATUS_DIR}/${method}.reevaluation.status"
        return "${exit_code}"
    fi
    printf '%s\tevaluation_complete\tsummary=%s/evaluation/summary.csv\n' \
        "$(timestamp)" "${run_dir}" > "${STATUS_DIR}/${method}.reevaluation.status"
}

ACE_RUN="$(resolve_run_dir ace)"
ACE_PLUS_RUN="$(resolve_run_dir ace_plus)"

printf '[%s] Starting completed-run re-evaluation\n' "$(timestamp)"
printf 'ACE: %s\nACE+: %s\n' "${ACE_RUN}" "${ACE_PLUS_RUN}"

# Run sequentially to avoid oversubscribing the CPU during QuickVina docking.
run_evaluation ace "${ACE_RUN}"
run_evaluation ace_plus "${ACE_PLUS_RUN}"

printf '[%s] Regenerating comparison\n' "$(timestamp)"
uv run python scripts/compare_crossdocked_runs.py \
    --ace-run "${ACE_RUN}" \
    --ace-plus-run "${ACE_PLUS_RUN}" \
    --output-dir "${COMPARISON_DIR}" \
    2>&1 | tee -a "${LOG_DIR}/comparison_reevaluation.log"

printf '[%s] Finished. Comparison: %s/ace_vs_ace_plus.md\n' "$(timestamp)" "${COMPARISON_DIR}"
