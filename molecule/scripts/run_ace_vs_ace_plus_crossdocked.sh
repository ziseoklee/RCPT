#!/usr/bin/env bash
set -Eeuo pipefail

# Run vanilla ACE and ACE+ CrossDocked2020 inference concurrently, evaluate
# both completed runs, and write a machine-readable and Markdown comparison.
# This script is intended to be launched inside tmux and left unattended.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_ROOT}/..:${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${ACE_DIRECT_PYTHON:-}" ]]; then
    if [[ ! -x "${ACE_DIRECT_PYTHON}" ]]; then
        printf 'ACE_DIRECT_PYTHON is not executable: %s\n' \
            "${ACE_DIRECT_PYTHON}" >&2
        exit 2
    fi
    PYTHON_LAUNCHER=("${ACE_DIRECT_PYTHON}")
else
    PYTHON_LAUNCHER=(uv run python)
fi

RUN_NAME="${RUN_NAME:-$(date +%Y-%m-%d_%H-%M-%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/ace_vs_ace_plus_crossdocked/${RUN_NAME}}"
LOG_DIR="${OUTPUT_ROOT}/logs"
STATUS_DIR="${OUTPUT_ROOT}/status"
COMPARISON_DIR="${OUTPUT_ROOT}/comparison"

ACE_DEVICE="${ACE_DEVICE:-cuda:0}"
ACE_PLUS_DEVICE="${ACE_PLUS_DEVICE:-cuda:1}"
BATCH_SIZE="${BATCH_SIZE:-5}"
NUM_TRIALS="${NUM_TRIALS:-1}"
MAX_TASKS="${MAX_TASKS:-null}"
SEED="${SEED:-42}"
NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS:-500}"
ODE_START_T="${ODE_START_T:-0.98}"
# The sampler's post-threshold branch is intentionally fixed: default/anchor
# PF-ODE proposal, no log-weight/log-q update, and no resampling.
ODE_POST_START_BEHAVIOR="default_proposal_no_resampling"
DIVERGENCE_METHOD="${DIVERGENCE_METHOD:-hutchinson}"
RESAMPLING_STRATEGY="${RESAMPLING_STRATEGY:-fixed_interval}"
RESAMPLING_STEP_INTERVAL="${RESAMPLING_STEP_INTERVAL:-10}"
RESAMPLING_ESS_THRESHOLD="${RESAMPLING_ESS_THRESHOLD:-0.7}"
RESAMPLING_DIAGNOSTICS="${RESAMPLING_DIAGNOSTICS:-true}"
PROFILE_RUNTIME="${PROFILE_RUNTIME:-false}"
DECODE_MOLECULES="${DECODE_MOLECULES:-true}"

OMEGA="${OMEGA:-1.4}"
B1="${B1:-30}"
B2="${B2:-0.336}"

ACE_PLUS_BASIS="${ACE_PLUS_BASIS:-component_velocities}"
ACE_PLUS_RIDGE="${ACE_PLUS_RIDGE:-1e-4}"
# With batch size 5 and four component-velocity basis fields, unconstrained WLS
# can nearly interpolate the particles and produce enormous drift corrections.
# The molecule benchmark therefore uses a conservative box constraint by
# default. Set ACE_PLUS_LAMBDA_CLIP=null only for explicit ablations.
ACE_PLUS_LAMBDA_CLIP="${ACE_PLUS_LAMBDA_CLIP:-1.0}"
ACE_PLUS_NUM_HUTCHINSON="${ACE_PLUS_NUM_HUTCHINSON:-1}"
ACE_PLUS_DIVERGENCE_INTERVAL="${ACE_PLUS_DIVERGENCE_INTERVAL:-1}"

RUN_EVALUATION="${RUN_EVALUATION:-1}"
RUN_ACE="${RUN_ACE:-1}"
RUN_ACE_PLUS="${RUN_ACE_PLUS:-1}"
EVALUATE_IN_PARALLEL="${EVALUATE_IN_PARALLEL:-0}"
EVALUATION_METRICS="${EVALUATION_METRICS:-druglikeness,docking}"
EXPECTED_NUM_SAMPLES="${EXPECTED_NUM_SAMPLES:-$((BATCH_SIZE * NUM_TRIALS))}"
DOCKING_EXHAUSTIVENESS="${DOCKING_EXHAUSTIVENESS:-8}"
DOCKING_NUM_MODES="${DOCKING_NUM_MODES:-9}"
DOCKING_SEED="${DOCKING_SEED:-${SEED}}"
DOCKING_PAD="${DOCKING_PAD:-8.0}"

mkdir -p "${LOG_DIR}" "${STATUS_DIR}" "${COMPARISON_DIR}"
MASTER_LOG="${LOG_DIR}/master.log"
exec > >(tee -a "${MASTER_LOG}") 2>&1

timestamp() {
    date '+%Y-%m-%d %H:%M:%S'
}

write_status() {
    local method="$1"
    local stage="$2"
    local detail="${3:-}"
    printf '%s\t%s\t%s\n' "$(timestamp)" "${stage}" "${detail}" > "${STATUS_DIR}/${method}.status"
}

record_configuration() {
    {
        printf 'RUN_NAME=%q\n' "${RUN_NAME}"
        printf 'OUTPUT_ROOT=%q\n' "${OUTPUT_ROOT}"
        printf 'ACE_DEVICE=%q\n' "${ACE_DEVICE}"
        printf 'ACE_PLUS_DEVICE=%q\n' "${ACE_PLUS_DEVICE}"
        printf 'BATCH_SIZE=%q\n' "${BATCH_SIZE}"
        printf 'NUM_TRIALS=%q\n' "${NUM_TRIALS}"
        printf 'MAX_TASKS=%q\n' "${MAX_TASKS}"
        printf 'SEED=%q\n' "${SEED}"
        printf 'NUM_SAMPLING_STEPS=%q\n' "${NUM_SAMPLING_STEPS}"
        printf 'ODE_START_T=%q\n' "${ODE_START_T}"
        printf 'ODE_POST_START_BEHAVIOR=%q\n' "${ODE_POST_START_BEHAVIOR}"
        printf 'DIVERGENCE_METHOD=%q\n' "${DIVERGENCE_METHOD}"
        printf 'RESAMPLING_STRATEGY=%q\n' "${RESAMPLING_STRATEGY}"
        printf 'RESAMPLING_STEP_INTERVAL=%q\n' "${RESAMPLING_STEP_INTERVAL}"
        printf 'RESAMPLING_ESS_THRESHOLD=%q\n' "${RESAMPLING_ESS_THRESHOLD}"
        printf 'RESAMPLING_DIAGNOSTICS=%q\n' "${RESAMPLING_DIAGNOSTICS}"
        printf 'PROFILE_RUNTIME=%q\n' "${PROFILE_RUNTIME}"
        printf 'DECODE_MOLECULES=%q\n' "${DECODE_MOLECULES}"
        printf 'OMEGA=%q\n' "${OMEGA}"
        printf 'B1=%q\n' "${B1}"
        printf 'B2=%q\n' "${B2}"
        printf 'ACE_PLUS_BASIS=%q\n' "${ACE_PLUS_BASIS}"
        printf 'ACE_PLUS_RIDGE=%q\n' "${ACE_PLUS_RIDGE}"
        printf 'ACE_PLUS_LAMBDA_CLIP=%q\n' "${ACE_PLUS_LAMBDA_CLIP}"
        printf 'ACE_PLUS_NUM_HUTCHINSON=%q\n' "${ACE_PLUS_NUM_HUTCHINSON}"
        printf 'ACE_PLUS_DIVERGENCE_INTERVAL=%q\n' "${ACE_PLUS_DIVERGENCE_INTERVAL}"
        printf 'RUN_EVALUATION=%q\n' "${RUN_EVALUATION}"
        printf 'RUN_ACE=%q\n' "${RUN_ACE}"
        printf 'RUN_ACE_PLUS=%q\n' "${RUN_ACE_PLUS}"
        printf 'EVALUATE_IN_PARALLEL=%q\n' "${EVALUATE_IN_PARALLEL}"
        printf 'EVALUATION_METRICS=%q\n' "${EVALUATION_METRICS}"
        printf 'EXPECTED_NUM_SAMPLES=%q\n' "${EXPECTED_NUM_SAMPLES}"
        printf 'DOCKING_EXHAUSTIVENESS=%q\n' "${DOCKING_EXHAUSTIVENESS}"
        printf 'DOCKING_NUM_MODES=%q\n' "${DOCKING_NUM_MODES}"
        printf 'DOCKING_SEED=%q\n' "${DOCKING_SEED}"
        printf 'DOCKING_PAD=%q\n' "${DOCKING_PAD}"
        printf 'COMMON_HYDRA_OVERRIDES='
        printf '%q ' "$@"
        printf '\n'
    } > "${OUTPUT_ROOT}/config.env"
}

ACTIVE_PIDS=()
terminate_children() {
    local signal_name="$1"
    printf '\n[%s] Received %s; terminating active child processes...\n' "$(timestamp)" "${signal_name}" >&2
    for pid in "${ACTIVE_PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
        fi
    done
    exit 130
}
trap 'terminate_children INT' INT
trap 'terminate_children TERM' TERM

run_inference() {
    local method="$1"
    local sampler="$2"
    local device="$3"
    shift 3

    local method_root="${OUTPUT_ROOT}/${method}"
    local save_root="${method_root}/runs"
    local log_path="${LOG_DIR}/${method}_inference.log"
    mkdir -p "${save_root}" "${method_root}/hydra"
    write_status "${method}" "inference_running" "device=${device}"

    local -a command=(
        "${PYTHON_LAUNCHER[@]}" src/run_crossdocked_inference.py
        "benchmark.save_dir=${save_root}"
        "benchmark.num_trials=${NUM_TRIALS}"
        "benchmark.max_tasks=${MAX_TASKS}"
        "benchmark.seed=${SEED}"
        "sampler=${sampler}"
        "weight=ACEBumpWeight"
        "sampler.device=${device}"
        "sampler.batch_size=${BATCH_SIZE}"
        "sampler.num_sampling_steps=${NUM_SAMPLING_STEPS}"
        "sampler.ode_start_t=${ODE_START_T}"
        "sampler.divergence_method=${DIVERGENCE_METHOD}"
        "sampler.resampling_strategy=${RESAMPLING_STRATEGY}"
        "sampler.resampling_step_interval=${RESAMPLING_STEP_INTERVAL}"
        "sampler.resampling_ess_threshold=${RESAMPLING_ESS_THRESHOLD}"
        "sampler.resampling_diagnostics=${RESAMPLING_DIAGNOSTICS}"
        "sampler.profile_runtime=${PROFILE_RUNTIME}"
        "sampler.decode_molecules=${DECODE_MOLECULES}"
        "weight.omega=${OMEGA}"
        "weight.B1=${B1}"
        "weight.B2=${B2}"
        "hydra.run.dir=${method_root}/hydra"
    )
    if [[ "${method}" == "ace_plus" ]]; then
        command+=(
            "sampler.ace_plus_basis=${ACE_PLUS_BASIS}"
            "sampler.ace_plus_ridge=${ACE_PLUS_RIDGE}"
            "sampler.ace_plus_lambda_clip=${ACE_PLUS_LAMBDA_CLIP}"
            "sampler.ace_plus_num_hutchinson=${ACE_PLUS_NUM_HUTCHINSON}"
            "sampler.ace_plus_divergence_interval=${ACE_PLUS_DIVERGENCE_INTERVAL}"
            "sampler.ace_plus_diagnostics=true"
        )
    fi
    command+=("$@")

    printf '[%s][%s] Starting inference on %s\n' "$(timestamp)" "${method}" "${device}"
    printf '[%s][%s] Command:' "$(timestamp)" "${method}"
    printf ' %q' "${command[@]}"
    printf '\n'

    set +e
    "${command[@]}" 2>&1 | sed -u "s/^/[${method}] /" | tee -a "${log_path}"
    local exit_code=${PIPESTATUS[0]}
    set -e
    printf '%s\n' "${exit_code}" > "${STATUS_DIR}/${method}_inference.exit_code"
    if (( exit_code != 0 )); then
        write_status "${method}" "inference_failed" "exit_code=${exit_code} log=${log_path}"
        printf '[%s][%s] Inference failed with exit code %s\n' "$(timestamp)" "${method}" "${exit_code}" >&2
        return "${exit_code}"
    fi

    shopt -s nullglob
    local run_dirs=("${save_root}"/*)
    shopt -u nullglob
    if (( ${#run_dirs[@]} != 1 )); then
        write_status "${method}" "inference_failed" "expected_one_run_dir_found=${#run_dirs[@]}"
        printf '[%s][%s] Expected one run directory under %s; found %s\n' \
            "$(timestamp)" "${method}" "${save_root}" "${#run_dirs[@]}" >&2
        return 1
    fi

    printf '%s\n' "${run_dirs[0]}" > "${STATUS_DIR}/${method}.run_dir"
    write_status "${method}" "inference_complete" "run_dir=${run_dirs[0]}"
    printf '[%s][%s] Inference complete: %s\n' "$(timestamp)" "${method}" "${run_dirs[0]}"
}

run_evaluation() {
    local method="$1"
    local run_dir="$2"
    local log_path="${LOG_DIR}/${method}_evaluation.log"
    write_status "${method}" "evaluation_running" "run_dir=${run_dir}"

    local -a metric_args=()
    local -a metrics=()
    IFS=',' read -r -a metrics <<< "${EVALUATION_METRICS}"
    for metric in "${metrics[@]}"; do
        metric_args+=(--metrics "${metric}")
    done

    local -a command=(
        "${PYTHON_LAUNCHER[@]}" -m evaluation.cli crossdocked
        --run_dir "${run_dir}"
        --data_root data/crossdocked
        "${metric_args[@]}"
        --expected_num_samples "${EXPECTED_NUM_SAMPLES}"
        --docking_exhaustiveness "${DOCKING_EXHAUSTIVENESS}"
        --docking_num_modes "${DOCKING_NUM_MODES}"
        --docking_seed "${DOCKING_SEED}"
        --docking_pad "${DOCKING_PAD}"
    )

    printf '[%s][%s] Starting evaluation\n' "$(timestamp)" "${method}"
    set +e
    "${command[@]}" 2>&1 | sed -u "s/^/[${method}:evaluation] /" | tee -a "${log_path}"
    local exit_code=${PIPESTATUS[0]}
    set -e
    printf '%s\n' "${exit_code}" > "${STATUS_DIR}/${method}_evaluation.exit_code"
    if (( exit_code != 0 )); then
        write_status "${method}" "evaluation_failed" "exit_code=${exit_code} log=${log_path}"
        return "${exit_code}"
    fi
    write_status "${method}" "evaluation_complete" "summary=${run_dir}/evaluation/summary.csv"
    printf '[%s][%s] Evaluation complete\n' "$(timestamp)" "${method}"
}

wait_for_pid() {
    local pid="$1"
    set +e
    wait "${pid}"
    local exit_code=$?
    set -e
    return "${exit_code}"
}

write_final_status() {
    local ace_inference_rc="$1"
    local ace_plus_inference_rc="$2"
    local ace_evaluation_rc="$3"
    local ace_plus_evaluation_rc="$4"
    local comparison_rc="$5"
    {
        printf 'method\tinference_exit_code\tevaluation_exit_code\tcomparison_exit_code\trun_dir\tstatus_file\n'
        printf 'ACE\t%s\t%s\t%s\t%s\t%s\n' \
            "${ace_inference_rc}" "${ace_evaluation_rc}" \
            "${comparison_rc}" "$(cat "${STATUS_DIR}/ace.run_dir" 2>/dev/null || true)" "${STATUS_DIR}/ace.status"
        printf 'ACE_PLUS\t%s\t%s\t%s\t%s\t%s\n' \
            "${ace_plus_inference_rc}" "${ace_plus_evaluation_rc}" \
            "${comparison_rc}" "$(cat "${STATUS_DIR}/ace_plus.run_dir" 2>/dev/null || true)" \
            "${STATUS_DIR}/ace_plus.status"
    } > "${OUTPUT_ROOT}/status.tsv"
}

COMMON_HYDRA_OVERRIDES=("$@")
record_configuration "${COMMON_HYDRA_OVERRIDES[@]}"

printf '[%s] ACE vs ACE+ CrossDocked2020 run\n' "$(timestamp)"
printf 'Output root: %s\n' "${OUTPUT_ROOT}"
printf 'ACE device: %s | ACE+ device: %s\n' "${ACE_DEVICE}" "${ACE_PLUS_DEVICE}"
printf 'ODE switch: t >= %s | behavior: %s\n' "${ODE_START_T}" "${ODE_POST_START_BEHAVIOR}"
printf 'Resampling: strategy=%s interval=%s ESS threshold=%s\n' \
    "${RESAMPLING_STRATEGY}" "${RESAMPLING_STEP_INTERVAL}" "${RESAMPLING_ESS_THRESHOLD}"
printf "Monitor statuses with: watch -n 10 'cat %s/status/*.status'\n" "${OUTPUT_ROOT}"
printf 'Follow all output with: tail -F %q\n' "${MASTER_LOG}"

ACE_PID=""
ACE_PLUS_PID=""
ACTIVE_PIDS=()
if [[ "${RUN_ACE}" == "1" ]]; then
    run_inference "ace" "ACESampler" "${ACE_DEVICE}" "${COMMON_HYDRA_OVERRIDES[@]}" &
    ACE_PID=$!
    ACTIVE_PIDS+=("${ACE_PID}")
else
    write_status "ace" "inference_skipped" "RUN_ACE=${RUN_ACE}"
fi
if [[ "${RUN_ACE_PLUS}" == "1" ]]; then
    run_inference "ace_plus" "ACEPlusSampler" "${ACE_PLUS_DEVICE}" "${COMMON_HYDRA_OVERRIDES[@]}" &
    ACE_PLUS_PID=$!
    ACTIVE_PIDS+=("${ACE_PLUS_PID}")
else
    write_status "ace_plus" "inference_skipped" "RUN_ACE_PLUS=${RUN_ACE_PLUS}"
fi
{
    printf 'stage\tmethod\tpid\n'
    [[ -n "${ACE_PID}" ]] && printf 'inference\tACE\t%s\n' "${ACE_PID}"
    [[ -n "${ACE_PLUS_PID}" ]] && printf 'inference\tACE_PLUS\t%s\n' "${ACE_PLUS_PID}"
} > "${OUTPUT_ROOT}/pids.tsv"

ACE_INFERENCE_RC=125
ACE_PLUS_INFERENCE_RC=125
if [[ -n "${ACE_PID}" ]]; then
    ACE_INFERENCE_RC=0
    wait_for_pid "${ACE_PID}" || ACE_INFERENCE_RC=$?
fi
if [[ -n "${ACE_PLUS_PID}" ]]; then
    ACE_PLUS_INFERENCE_RC=0
    wait_for_pid "${ACE_PLUS_PID}" || ACE_PLUS_INFERENCE_RC=$?
fi
ACTIVE_PIDS=()

ACE_EVALUATION_RC=0
ACE_PLUS_EVALUATION_RC=0
if [[ "${RUN_EVALUATION}" == "1" ]]; then
    if [[ "${EVALUATE_IN_PARALLEL}" == "1" ]]; then
        EVAL_PIDS=()
        if [[ "${RUN_ACE}" == "1" ]] && (( ACE_INFERENCE_RC == 0 )); then
            run_evaluation "ace" "$(cat "${STATUS_DIR}/ace.run_dir")" &
            ACE_EVAL_PID=$!
            EVAL_PIDS+=("${ACE_EVAL_PID}")
        else
            ACE_EVALUATION_RC=125
        fi
        if [[ "${RUN_ACE_PLUS}" == "1" ]] && (( ACE_PLUS_INFERENCE_RC == 0 )); then
            run_evaluation "ace_plus" "$(cat "${STATUS_DIR}/ace_plus.run_dir")" &
            ACE_PLUS_EVAL_PID=$!
            EVAL_PIDS+=("${ACE_PLUS_EVAL_PID}")
        else
            ACE_PLUS_EVALUATION_RC=125
        fi
        ACTIVE_PIDS=("${EVAL_PIDS[@]}")
        if [[ -n "${ACE_EVAL_PID:-}" ]]; then
            wait_for_pid "${ACE_EVAL_PID}" || ACE_EVALUATION_RC=$?
        fi
        if [[ -n "${ACE_PLUS_EVAL_PID:-}" ]]; then
            wait_for_pid "${ACE_PLUS_EVAL_PID}" || ACE_PLUS_EVALUATION_RC=$?
        fi
        ACTIVE_PIDS=()
    else
        if [[ "${RUN_ACE}" == "1" ]] && (( ACE_INFERENCE_RC == 0 )); then
            run_evaluation "ace" "$(cat "${STATUS_DIR}/ace.run_dir")" || ACE_EVALUATION_RC=$?
        else
            ACE_EVALUATION_RC=125
        fi
        if [[ "${RUN_ACE_PLUS}" == "1" ]] && (( ACE_PLUS_INFERENCE_RC == 0 )); then
            run_evaluation "ace_plus" "$(cat "${STATUS_DIR}/ace_plus.run_dir")" || ACE_PLUS_EVALUATION_RC=$?
        else
            ACE_PLUS_EVALUATION_RC=125
        fi
    fi
else
    ACE_EVALUATION_RC=125
    ACE_PLUS_EVALUATION_RC=125
    write_status "ace" "evaluation_skipped" "RUN_EVALUATION=${RUN_EVALUATION}"
    write_status "ace_plus" "evaluation_skipped" "RUN_EVALUATION=${RUN_EVALUATION}"
fi

COMPARISON_RC=125
if (( ACE_EVALUATION_RC == 0 && ACE_PLUS_EVALUATION_RC == 0 )); then
    printf '[%s] Writing final comparison...\n' "$(timestamp)"
    set +e
    "${PYTHON_LAUNCHER[@]}" scripts/compare_crossdocked_runs.py \
        --ace-run "$(cat "${STATUS_DIR}/ace.run_dir")" \
        --ace-plus-run "$(cat "${STATUS_DIR}/ace_plus.run_dir")" \
        --output-dir "${COMPARISON_DIR}" \
        2>&1 | tee -a "${LOG_DIR}/comparison.log"
    COMPARISON_RC=${PIPESTATUS[0]}
    set -e
fi
printf '%s\n' "${COMPARISON_RC}" > "${STATUS_DIR}/comparison.exit_code"

write_final_status \
    "${ACE_INFERENCE_RC}" "${ACE_PLUS_INFERENCE_RC}" \
    "${ACE_EVALUATION_RC}" "${ACE_PLUS_EVALUATION_RC}" "${COMPARISON_RC}"

printf '\n[%s] Finished.\n' "$(timestamp)"
printf 'Status table: %s/status.tsv\n' "${OUTPUT_ROOT}"
printf 'Logs: %s\n' "${LOG_DIR}"
if [[ -f "${COMPARISON_DIR}/ace_vs_ace_plus.md" ]]; then
    printf 'Comparison: %s/ace_vs_ace_plus.md\n' "${COMPARISON_DIR}"
fi

if [[ "${RUN_ACE}" == "1" ]] && (( ACE_INFERENCE_RC != 0 )); then
    exit 1
fi
if [[ "${RUN_ACE_PLUS}" == "1" ]] && (( ACE_PLUS_INFERENCE_RC != 0 )); then
    exit 1
fi
if [[ "${RUN_EVALUATION}" == "1" && "${RUN_ACE}" == "1" ]] && (( ACE_EVALUATION_RC != 0 )); then
    exit 1
fi
if [[ "${RUN_EVALUATION}" == "1" && "${RUN_ACE_PLUS}" == "1" ]] && (( ACE_PLUS_EVALUATION_RC != 0 )); then
    exit 1
fi
if [[ "${RUN_EVALUATION}" == "1" && "${RUN_ACE}" == "1" && "${RUN_ACE_PLUS}" == "1" ]] && (( COMPARISON_RC != 0 )); then
    exit 1
fi
