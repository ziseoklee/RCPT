#!/usr/bin/env bash
set -Eeuo pipefail

# One-pocket CrossDocked scaffold-decoration experiment with independently
# fitted, frozen controllers. All three arms receive the same pilot and
# deployment particle/NFE budgets; the Anchor pilot is a cost-matching zero
# schedule and is not used to estimate coefficients.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MOLECULE_ROOT="${PROJECT_ROOT}/molecule"
ACE_ENV_ACTIVATE="${ACE_ENV_ACTIVATE:-${PROJECT_ROOT}/ace_env/bin/activate}"
ACE_DIRECT_PYTHON="${ACE_DIRECT_PYTHON:-}"
if [[ -n "${ACE_DIRECT_PYTHON}" ]]; then
    if [[ ! -x "${ACE_DIRECT_PYTHON}" ]]; then
        printf 'ACE_DIRECT_PYTHON is not executable: %s\n' \
            "${ACE_DIRECT_PYTHON}" >&2
        exit 2
    fi
elif [[ -f "${ACE_ENV_ACTIVATE}" ]]; then
    # shellcheck disable=SC1090
    source "${ACE_ENV_ACTIVATE}"
elif ! command -v uv >/dev/null 2>&1; then
    printf 'Neither %s nor a uv executable is available.\n' \
        "${ACE_ENV_ACTIVATE}" >&2
    exit 1
fi
if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
elif [[ -x "${MOLECULE_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${MOLECULE_ROOT}/.venv/bin/python"
else
    printf 'No Python executable is available after environment setup.\n' >&2
    exit 1
fi
cd "${MOLECULE_ROOT}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export UV_OFFLINE="${UV_OFFLINE:-1}"
export UV_FROZEN="${UV_FROZEN:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl-cache}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_ROOT}:${MOLECULE_ROOT}/src:${MOLECULE_ROOT}/src/pretrained_models/DiffSBDD:${MOLECULE_ROOT}/src/pretrained_models/GeoDiff:${MOLECULE_ROOT}/src/pretrained_models/e3_diffusion_for_molecules${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${UV_CACHE_DIR}" "${MPLCONFIGDIR}"

if [[ -n "${ACE_DIRECT_PYTHON}" ]]; then
    PYTHON_LAUNCHER=("${ACE_DIRECT_PYTHON}")
else
    PYTHON_LAUNCHER=(uv run --frozen --offline python)
fi

TASK_ID="${TASK_ID:-2}"
PILOT_PARTICLES="${PILOT_PARTICLES:-8}"
# The pilot is deliberately small, but deployment should reflect the practical
# "fit once, generate many" use case. Across-pocket replication supplies the
# primary uncertainty unit; particles within an interacting SMC ensemble are
# not treated as independent replicates.
DEPLOY_PARTICLES="${DEPLOY_PARTICLES:-64}"
DEPLOY_TRIALS="${DEPLOY_TRIALS:-1}"
PILOT_SEED="${PILOT_SEED:-271828}"
DEPLOY_SEED="${DEPLOY_SEED:-314159}"
DEVICE="${DEVICE:-cuda:1}"
NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS:-500}"
ODE_START_T="${ODE_START_T:-0.98}"
RUN_DOCKING="${RUN_DOCKING:-1}"
STOP_AFTER_SCHEDULES="${STOP_AFTER_SCHEDULES:-0}"
DOCKING_EXHAUSTIVENESS="${DOCKING_EXHAUSTIVENESS:-8}"
STABILIZED_RCPT="${STABILIZED_RCPT:-0}"
RCPT_MAX_RANK="${RCPT_MAX_RANK:-2}"
RCPT_PILOT_MAX_RANK_OVERRIDE="${RCPT_PILOT_MAX_RANK_OVERRIDE:-}"
RCPT_CONTROLLER_NAME="${RCPT_CONTROLLER_NAME:-rcpt}"
FIT_ONLY_PILOT="${FIT_ONLY_PILOT:-0}"
CALIBRATION_PARTICLES="${CALIBRATION_PARTICLES:-16}"
CALIBRATION_SEED="${CALIBRATION_SEED:-1618033}"
STABILIZED_PENALTY_SCALES="${STABILIZED_PENALTY_SCALES:-0 0.125 0.25 0.5 1 2}"
STABILIZED_RISK_WINDOW="${STABILIZED_RISK_WINDOW:-21}"
STABILIZED_COEFFICIENT_WINDOW="${STABILIZED_COEFFICIENT_WINDOW:-9}"
ACE_PLUS_RIDGE="${ACE_PLUS_RIDGE:-1e-4}"
ACE_PLUS_BASIS="${ACE_PLUS_BASIS:-component_velocities}"
VCG_COEFFICIENT_SCALE="${VCG_COEFFICIENT_SCALE:-1.0}"
VCG_EMA_BETA="${VCG_EMA_BETA:-0.0}"
VCG_NORM_CLIP="${VCG_NORM_CLIP:-}"
VCG_CONTROLLER_NAME="${VCG_CONTROLLER_NAME:-frozen_vcg}"
VCG_MAX_RANK="${VCG_MAX_RANK:-null}"
DEPLOY_ARMS="${DEPLOY_ARMS:-anchor vcg rcpt}"
RUN_ANALYSIS="${RUN_ANALYSIS:-1}"
BUILD_RCPT="${BUILD_RCPT:-1}"
BUILD_DIRECTLOO="${BUILD_DIRECTLOO:-0}"
RECORD_DIRECT_CV="${RECORD_DIRECT_CV:-0}"
VCG_PILOT_CSV_OVERRIDE="${VCG_PILOT_CSV_OVERRIDE:-}"
VCG_FROM_RCPT_RAW="${VCG_FROM_RCPT_RAW:-0}"
SHADOW_SCHEDULE_PATHS_OVERRIDE="${SHADOW_SCHEDULE_PATHS_OVERRIDE:-}"
SKIP_COST_MATCHING_ANCHOR_PILOT="${SKIP_COST_MATCHING_ANCHOR_PILOT:-0}"
DEPLOY_EVALUATION="${DEPLOY_EVALUATION:-1}"
STABILIZED_BUILD_CANDIDATES_ONLY="${STABILIZED_BUILD_CANDIDATES_ONLY:-0}"
DECODE_MOLECULES="${DECODE_MOLECULES:-1}"
EXPERIMENT_MODE="${EXPERIMENT_MODE:-corrected}"
if [[ "${EXPERIMENT_MODE}" == "smc" ]]; then
    EXPERIMENT_MODE="corrected"
fi
RESAMPLING_STRATEGY="${RESAMPLING_STRATEGY:-ess_threshold}"
RESAMPLING_STEP_INTERVAL="${RESAMPLING_STEP_INTERVAL:-10}"
RESAMPLING_ESS_THRESHOLD="${RESAMPLING_ESS_THRESHOLD:-0.5}"
SMC_MIN_MEDIAN_ESS_FRACTION="${SMC_MIN_MEDIAN_ESS_FRACTION:-0.20}"
SMC_MIN_MEAN_UNIQUE_ANCESTOR_FRACTION="${SMC_MIN_MEAN_UNIQUE_ANCESTOR_FRACTION:-0.25}"
SMC_MIN_TERMINAL_LINEAGE_FRACTION="${SMC_MIN_TERMINAL_LINEAGE_FRACTION:-0.10}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-${PROJECT_ROOT}/results/rcpt_main/scaffold_pilot_deployment/task_${TASK_ID}_${EXPERIMENT_MODE}_n${DEPLOY_PARTICLES}x${DEPLOY_TRIALS}_seed${DEPLOY_SEED}}"
EXPERIMENT_ROOT="$(realpath -m "${EXPERIMENT_ROOT}")"
SCHEDULE_ROOT="${EXPERIMENT_ROOT}/schedules"
mkdir -p "${SCHEDULE_ROOT}"

RUNNER="${MOLECULE_ROOT}/scripts/run_ace_vs_ace_plus_crossdocked.sh"
BUILDER="${MOLECULE_ROOT}/scripts/build_frozen_controller_schedule.py"
STABILIZED_BUILDER="${MOLECULE_ROOT}/scripts/build_stabilized_controller_schedules.py"
STABILIZED_SELECTOR="${MOLECULE_ROOT}/scripts/select_stabilized_controller_schedule.py"
ANALYZER="${MOLECULE_ROOT}/scripts/analyze_scaffold_pilot_deployment.py"

validate_integer() {
    local name="$1"
    local value="$2"
    if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]]; then
        printf '%s must be a positive integer; got %q\n' "${name}" "${value}" >&2
        exit 2
    fi
}
validate_integer TASK_ID "${TASK_ID}"
validate_integer PILOT_PARTICLES "${PILOT_PARTICLES}"
validate_integer DEPLOY_PARTICLES "${DEPLOY_PARTICLES}"
validate_integer DEPLOY_TRIALS "${DEPLOY_TRIALS}"
validate_integer NUM_SAMPLING_STEPS "${NUM_SAMPLING_STEPS}"
validate_integer RESAMPLING_STEP_INTERVAL "${RESAMPLING_STEP_INTERVAL}"
if [[ "${STABILIZED_RCPT}" != "0" && "${STABILIZED_RCPT}" != "1" ]]; then
    printf 'STABILIZED_RCPT must be 0 or 1; got %q\n' "${STABILIZED_RCPT}" >&2
    exit 2
fi
if [[ "${RUN_ANALYSIS}" != "0" && "${RUN_ANALYSIS}" != "1" ]]; then
    printf 'RUN_ANALYSIS must be 0 or 1; got %q\n' "${RUN_ANALYSIS}" >&2
    exit 2
fi
if [[ "${FIT_ONLY_PILOT}" != "0" && "${FIT_ONLY_PILOT}" != "1" ]]; then
    printf 'FIT_ONLY_PILOT must be 0 or 1; got %q\n' \
        "${FIT_ONLY_PILOT}" >&2
    exit 2
fi
if [[ "${BUILD_RCPT}" != "0" && "${BUILD_RCPT}" != "1" ]]; then
    printf 'BUILD_RCPT must be 0 or 1; got %q\n' "${BUILD_RCPT}" >&2
    exit 2
fi
if [[ "${BUILD_DIRECTLOO}" != "0" && "${BUILD_DIRECTLOO}" != "1" ]]; then
    printf 'BUILD_DIRECTLOO must be 0 or 1; got %q\n' "${BUILD_DIRECTLOO}" >&2
    exit 2
fi
if [[ "${RECORD_DIRECT_CV}" != "0" && "${RECORD_DIRECT_CV}" != "1" ]]; then
    printf 'RECORD_DIRECT_CV must be 0 or 1; got %q\n' "${RECORD_DIRECT_CV}" >&2
    exit 2
fi
if [[ "${BUILD_DIRECTLOO}" == "1" && "${RECORD_DIRECT_CV}" != "1" ]]; then
    printf 'BUILD_DIRECTLOO=1 requires RECORD_DIRECT_CV=1.\n' >&2
    exit 2
fi
if [[ "${VCG_FROM_RCPT_RAW}" != "0" && "${VCG_FROM_RCPT_RAW}" != "1" ]]; then
    printf 'VCG_FROM_RCPT_RAW must be 0 or 1; got %q\n' \
        "${VCG_FROM_RCPT_RAW}" >&2
    exit 2
fi
if [[ "${VCG_FROM_RCPT_RAW}" == "1" && \
      ( "${BUILD_RCPT}" != "1" || "${FIT_ONLY_PILOT}" != "1" ) ]]; then
    printf 'VCG_FROM_RCPT_RAW=1 requires BUILD_RCPT=1 and FIT_ONLY_PILOT=1.\n' >&2
    exit 2
fi
if [[ "${VCG_FROM_RCPT_RAW}" == "1" && -n "${VCG_PILOT_CSV_OVERRIDE}" ]]; then
    printf 'VCG_FROM_RCPT_RAW cannot be combined with VCG_PILOT_CSV_OVERRIDE.\n' >&2
    exit 2
fi
if [[ "${SKIP_COST_MATCHING_ANCHOR_PILOT}" != "0" && \
      "${SKIP_COST_MATCHING_ANCHOR_PILOT}" != "1" ]]; then
    printf 'SKIP_COST_MATCHING_ANCHOR_PILOT must be 0 or 1; got %q\n' \
        "${SKIP_COST_MATCHING_ANCHOR_PILOT}" >&2
    exit 2
fi
if [[ "${DEPLOY_EVALUATION}" != "0" && "${DEPLOY_EVALUATION}" != "1" ]]; then
    printf 'DEPLOY_EVALUATION must be 0 or 1; got %q\n' \
        "${DEPLOY_EVALUATION}" >&2
    exit 2
fi
if [[ "${STABILIZED_BUILD_CANDIDATES_ONLY}" != "0" && \
      "${STABILIZED_BUILD_CANDIDATES_ONLY}" != "1" ]]; then
    printf 'STABILIZED_BUILD_CANDIDATES_ONLY must be 0 or 1; got %q\n' \
        "${STABILIZED_BUILD_CANDIDATES_ONLY}" >&2
    exit 2
fi
if [[ "${DECODE_MOLECULES}" != "0" && "${DECODE_MOLECULES}" != "1" ]]; then
    printf 'DECODE_MOLECULES must be 0 or 1; got %q\n' \
        "${DECODE_MOLECULES}" >&2
    exit 2
fi
DECODE_MOLECULES_HYDRA=false
if [[ "${DECODE_MOLECULES}" == "1" ]]; then
    DECODE_MOLECULES_HYDRA=true
fi
if [[ "${STABILIZED_BUILD_CANDIDATES_ONLY}" == "1" && \
      "${STOP_AFTER_SCHEDULES}" != "1" ]]; then
    printf 'STABILIZED_BUILD_CANDIDATES_ONLY=1 requires STOP_AFTER_SCHEDULES=1.\n' >&2
    exit 2
fi
if [[ "${RUN_ANALYSIS}" == "1" && "${DEPLOY_EVALUATION}" != "1" ]]; then
    printf 'RUN_ANALYSIS=1 requires DEPLOY_EVALUATION=1.\n' >&2
    exit 2
fi
read -r -a DEPLOY_ARM_ARRAY <<<"${DEPLOY_ARMS//,/ }"
if [[ "${#DEPLOY_ARM_ARRAY[@]}" -eq 0 ]]; then
    printf 'DEPLOY_ARMS must contain at least one of anchor, vcg, or rcpt.\n' >&2
    exit 2
fi
for arm in "${DEPLOY_ARM_ARRAY[@]}"; do
    if [[ "${arm}" != "anchor" && "${arm}" != "vcg" && "${arm}" != "rcpt" ]]; then
        printf 'Invalid DEPLOY_ARMS entry: %q\n' "${arm}" >&2
        exit 2
    fi
    if [[ "${arm}" == "rcpt" && "${BUILD_RCPT}" != "1" ]]; then
        printf 'DEPLOY_ARMS contains rcpt but BUILD_RCPT is not enabled.\n' >&2
        exit 2
    fi
done
if [[ "${STABILIZED_RCPT}" == "1" && "${BUILD_RCPT}" != "1" ]]; then
    printf 'STABILIZED_RCPT=1 requires BUILD_RCPT=1.\n' >&2
    exit 2
fi
if [[ "${RCPT_CONTROLLER_NAME}" != "rcpt" && \
      "${RCPT_CONTROLLER_NAME}" != "direct_cv" ]]; then
    printf 'RCPT_CONTROLLER_NAME must be rcpt or direct_cv; got %q\n' \
        "${RCPT_CONTROLLER_NAME}" >&2
    exit 2
fi
if [[ -n "${RCPT_PILOT_MAX_RANK_OVERRIDE}" ]]; then
    validate_integer RCPT_PILOT_MAX_RANK_OVERRIDE \
        "${RCPT_PILOT_MAX_RANK_OVERRIDE}"
fi
if [[ "${RUN_ANALYSIS}" == "1" ]]; then
    if [[ "${#DEPLOY_ARM_ARRAY[@]}" -ne 3 ]] ||
       [[ ! " ${DEPLOY_ARM_ARRAY[*]} " =~ " anchor " ]] ||
       [[ ! " ${DEPLOY_ARM_ARRAY[*]} " =~ " vcg " ]] ||
       [[ ! " ${DEPLOY_ARM_ARRAY[*]} " =~ " rcpt " ]]; then
        printf 'RUN_ANALYSIS=1 requires all of anchor, vcg, and rcpt in DEPLOY_ARMS.\n' >&2
        exit 2
    fi
fi
if [[ "${STABILIZED_RCPT}" == "1" ]]; then
    validate_integer RCPT_MAX_RANK "${RCPT_MAX_RANK}"
    validate_integer CALIBRATION_PARTICLES "${CALIBRATION_PARTICLES}"
    validate_integer CALIBRATION_SEED "${CALIBRATION_SEED}"
    validate_integer STABILIZED_RISK_WINDOW "${STABILIZED_RISK_WINDOW}"
    validate_integer STABILIZED_COEFFICIENT_WINDOW "${STABILIZED_COEFFICIENT_WINDOW}"
    if [[ "${PILOT_PARTICLES}" -le $((RCPT_MAX_RANK + 1)) ]]; then
        printf 'Stabilized RCPT requires PILOT_PARTICLES > RCPT_MAX_RANK + 1.\n' >&2
        exit 2
    fi
    if [[ "${PILOT_SEED}" == "${CALIBRATION_SEED}" || "${DEPLOY_SEED}" == "${CALIBRATION_SEED}" ]]; then
        printf 'Pilot, calibration, and deployment seeds must be disjoint.\n' >&2
        exit 2
    fi
fi
if [[ "${EXPERIMENT_MODE}" != "corrected" && "${EXPERIMENT_MODE}" != "proposal_only" ]]; then
    printf 'EXPERIMENT_MODE must be corrected or proposal_only; got %q\n' "${EXPERIMENT_MODE}" >&2
    exit 2
fi
MODE_FILE="${EXPERIMENT_ROOT}/experiment_mode.txt"
if [[ -s "${MODE_FILE}" && "$(<"${MODE_FILE}")" != "${EXPERIMENT_MODE}" ]]; then
    printf 'Experiment root already belongs to mode %q, not %q: %s\n' \
        "$(<"${MODE_FILE}")" "${EXPERIMENT_MODE}" "${EXPERIMENT_ROOT}" >&2
    exit 2
fi
printf '%s\n' "${EXPERIMENT_MODE}" >"${MODE_FILE}"
if [[ "${STOP_AFTER_SCHEDULES}" != "0" && "${STOP_AFTER_SCHEDULES}" != "1" ]]; then
    printf 'STOP_AFTER_SCHEDULES must be 0 or 1; got %q\n' \
        "${STOP_AFTER_SCHEDULES}" >&2
    exit 2
fi
if [[ "${RESAMPLING_STRATEGY}" != "fixed_interval" && \
      "${RESAMPLING_STRATEGY}" != "ess_threshold" && \
      "${RESAMPLING_STRATEGY}" != "ess_threshold_interval" ]]; then
    printf 'RESAMPLING_STRATEGY must be fixed_interval, ess_threshold, or ess_threshold_interval; got %q\n' \
        "${RESAMPLING_STRATEGY}" >&2
    exit 2
fi
if [[ "${EXPERIMENT_MODE}" == "corrected" ]]; then
    APPLY_FEYNMAN_KAC_CORRECTION=true
    FINAL_RESAMPLE=true
else
    # Direct proposal ablation: no path weights and no intermediate/final
    # resampling. The pilot fit and frozen deployment use the same mode.
    APPLY_FEYNMAN_KAC_CORRECTION=false
    FINAL_RESAMPLE=false
fi

COMMON_OVERRIDES=(
    "benchmark.task_ids=[${TASK_ID}]"
    "sampler.apply_feynman_kac_correction=${APPLY_FEYNMAN_KAC_CORRECTION}"
    "sampler.final_resample=${FINAL_RESAMPLE}"
    "sampler.risk_controller=none"
    "sampler.ace_plus_basis=${ACE_PLUS_BASIS}"
)

run_complete() {
    local stage_root="$1"
    local require_evaluation="$2"
    local pointer="${stage_root}/status/ace_plus.run_dir"
    [[ -s "${pointer}" ]] || return 1
    local run_dir
    run_dir="$(<"${pointer}")"
    [[ -f "${run_dir}/runtime_profile_summary.json" ]] || return 1
    [[ -f "${run_dir}/inference_status.json" ]] || return 1
    "${PYTHON_BIN}" -c \
        'import json,sys; raise SystemExit(json.load(open(sys.argv[1]))["status"] != "complete")' \
        "${run_dir}/inference_status.json" || return 1
    if [[ "${require_evaluation}" == "1" ]]; then
        [[ -f "${run_dir}/evaluation/summary.csv" ]] || return 1
        [[ -f "${run_dir}/evaluation/samples.csv" ]] || return 1
    fi
}

run_arm() {
    local stage_root="$1"
    local batch="$2"
    local trials="$3"
    local seed="$4"
    local evaluate="$5"
    local schedule_path="$6"
    local online_controller="$7"
    local shadow_schedule_paths="${8:-}"
    local max_rank="${9:-null}"
    local penalty_scale="${10:-1.0}"
    local fit_only="${11:-0}"
    if run_complete "${stage_root}" "${evaluate}"; then
        printf 'Skipping completed stage: %s\n' "${stage_root}"
        return
    fi
    if [[ -d "${stage_root}/ace_plus/runs" ]] &&
       find "${stage_root}/ace_plus/runs" -mindepth 1 -maxdepth 1 -type d -print -quit | grep -q .; then
        printf 'Partial stage exists at %s.\n' "${stage_root}" >&2
        printf 'Inspect its logs, or set EXPERIMENT_ROOT to a fresh directory before retrying.\n' >&2
        exit 1
    fi

    local -a overrides=("${COMMON_OVERRIDES[@]}")
    overrides[3]="sampler.risk_controller=${online_controller}"
    overrides+=("sampler.ace_plus_ridge=${ACE_PLUS_RIDGE}")
    overrides+=("sampler.ace_plus_max_rank=${max_rank}")
    overrides+=("sampler.ace_plus_penalty_scale=${penalty_scale}")
    overrides+=("sampler.ace_plus_fit_only=${fit_only}")
    if [[ "${online_controller}" == "rcpt" && "${RECORD_DIRECT_CV}" == "1" ]]; then
        overrides+=("sampler.ace_plus_record_direct_cv=true")
    fi
    if [[ -n "${schedule_path}" ]]; then
        overrides+=("sampler.ace_plus_controller_schedule_path=${schedule_path}")
    fi
    if [[ -n "${shadow_schedule_paths}" ]]; then
        overrides+=("sampler.ace_plus_shadow_schedule_paths=${shadow_schedule_paths}")
    fi
    local metrics="druglikeness"
    if [[ "${RUN_DOCKING}" == "1" ]]; then
        metrics="druglikeness,docking"
    fi
    RUN_NAME="$(basename "${stage_root}")" \
    OUTPUT_ROOT="${stage_root}" \
    RUN_ACE=0 \
    RUN_ACE_PLUS=1 \
    RUN_EVALUATION="${evaluate}" \
    ACE_PLUS_DEVICE="${DEVICE}" \
    BATCH_SIZE="${batch}" \
    NUM_TRIALS="${trials}" \
    MAX_TASKS=null \
    SEED="${seed}" \
    NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS}" \
    ODE_START_T="${ODE_START_T}" \
    DIVERGENCE_METHOD=hutchinson \
    RESAMPLING_STRATEGY="${RESAMPLING_STRATEGY}" \
    RESAMPLING_STEP_INTERVAL="${RESAMPLING_STEP_INTERVAL}" \
    RESAMPLING_ESS_THRESHOLD="${RESAMPLING_ESS_THRESHOLD}" \
    RESAMPLING_DIAGNOSTICS=true \
    PROFILE_RUNTIME=true \
    DECODE_MOLECULES="${DECODE_MOLECULES_HYDRA}" \
    EVALUATION_METRICS="${metrics}" \
    EXPECTED_NUM_SAMPLES="$((batch * trials))" \
    DOCKING_EXHAUSTIVENESS="${DOCKING_EXHAUSTIVENESS}" \
    DOCKING_SEED="${seed}" \
    bash "${RUNNER}" "${overrides[@]}"
}

pilot_csv() {
    local arm="$1"
    if [[ "${arm}" == "vcg" && "${VCG_FROM_RCPT_RAW}" == "1" ]]; then
        arm=rcpt
    fi
    if [[ "${arm}" == "vcg" && -n "${VCG_PILOT_CSV_OVERRIDE}" ]]; then
        realpath "${VCG_PILOT_CSV_OVERRIDE}"
        return
    fi
    local pointer="${EXPERIMENT_ROOT}/pilot/${arm}/status/ace_plus.run_dir"
    local run_dir
    run_dir="$(<"${pointer}")"
    printf '%s/inference/%s/trial_000_diagnostics/ace_plus_diagnostics.csv\n' \
        "${run_dir}" "${TASK_ID}"
}

printf 'Frozen-controller scaffold experiment\n'
printf 'Task=%s | mode=%s | pilot N=%s | deployment N=%s x %s trials | device=%s\n' \
    "${TASK_ID}" "${EXPERIMENT_MODE}" "${PILOT_PARTICLES}" "${DEPLOY_PARTICLES}" \
    "${DEPLOY_TRIALS}" "${DEVICE}"
printf 'Output: %s\n' "${EXPERIMENT_ROOT}"

# Method-specific, on-policy controller fits using the same pilot seed.
if [[ -z "${VCG_PILOT_CSV_OVERRIDE}" && "${VCG_FROM_RCPT_RAW}" != "1" ]]; then
    run_arm "${EXPERIMENT_ROOT}/pilot/vcg" \
        "${PILOT_PARTICLES}" 1 "${PILOT_SEED}" 0 "" none "" \
        "${VCG_MAX_RANK}" 1.0 "${FIT_ONLY_PILOT}"
elif [[ -n "${VCG_PILOT_CSV_OVERRIDE}" && \
        ! -f "${VCG_PILOT_CSV_OVERRIDE}" ]]; then
    printf 'VCG_PILOT_CSV_OVERRIDE does not exist: %s\n' \
        "${VCG_PILOT_CSV_OVERRIDE}" >&2
    exit 2
fi
RCPT_PILOT_MAX_RANK=null
if [[ "${STABILIZED_RCPT}" == "1" ]]; then
    RCPT_PILOT_MAX_RANK="${RCPT_MAX_RANK}"
fi
if [[ -n "${RCPT_PILOT_MAX_RANK_OVERRIDE}" ]]; then
    RCPT_PILOT_MAX_RANK="${RCPT_PILOT_MAX_RANK_OVERRIDE}"
fi
if [[ "${BUILD_RCPT}" == "1" ]]; then
    run_arm "${EXPERIMENT_ROOT}/pilot/rcpt" \
        "${PILOT_PARTICLES}" 1 "${PILOT_SEED}" 0 "" \
        "${RCPT_CONTROLLER_NAME}" "" \
        "${RCPT_PILOT_MAX_RANK}" 1.0 "${FIT_ONLY_PILOT}"
fi

if [[ ! -f "${SCHEDULE_ROOT}/vcg.json" ]]; then
    VCG_BUILD_ARGS=(
        --pilot-csv "$(pilot_csv vcg)"
        --output "${SCHEDULE_ROOT}/vcg.json"
        --controller-name "${VCG_CONTROLLER_NAME}"
        --num-sampling-steps "${NUM_SAMPLING_STEPS}"
        --pilot-particles "${PILOT_PARTICLES}"
        --pilot-seed "${PILOT_SEED}"
        --coefficient-scale "${VCG_COEFFICIENT_SCALE}"
        --ema-beta "${VCG_EMA_BETA}"
    )
    if [[ "${VCG_FROM_RCPT_RAW}" == "1" ]]; then
        VCG_BUILD_ARGS+=(--coefficient-prefix raw_lambda_)
    fi
    if [[ -n "${VCG_NORM_CLIP}" ]]; then
        VCG_BUILD_ARGS+=(--norm-clip "${VCG_NORM_CLIP}")
    fi
    "${PYTHON_LAUNCHER[@]}" "${BUILDER}" "${VCG_BUILD_ARGS[@]}"
fi
if [[ "${BUILD_RCPT}" == "1" && "${STABILIZED_RCPT}" == "0" && \
      ! -f "${SCHEDULE_ROOT}/rcpt.json" ]]; then
    "${PYTHON_LAUNCHER[@]}" "${BUILDER}" \
        --pilot-csv "$(pilot_csv rcpt)" \
        --output "${SCHEDULE_ROOT}/rcpt.json" \
        --controller-name frozen_rcpt \
        --num-sampling-steps "${NUM_SAMPLING_STEPS}" \
        --pilot-particles "${PILOT_PARTICLES}" \
        --pilot-seed "${PILOT_SEED}"
fi
if [[ "${BUILD_DIRECTLOO}" == "1" && ! -f "${SCHEDULE_ROOT}/directloo.json" ]]; then
    "${PYTHON_LAUNCHER[@]}" "${BUILDER}" \
        --pilot-csv "$(pilot_csv rcpt)" \
        --output "${SCHEDULE_ROOT}/directloo.json" \
        --controller-name frozen_directloo \
        --num-sampling-steps "${NUM_SAMPLING_STEPS}" \
        --pilot-particles "${PILOT_PARTICLES}" \
        --pilot-seed "${PILOT_SEED}" \
        --coefficient-prefix directloo_lambda_
fi
if [[ ! -f "${SCHEDULE_ROOT}/anchor.json" ]]; then
    "${PYTHON_LAUNCHER[@]}" "${BUILDER}" \
        --pilot-csv "$(pilot_csv vcg)" \
        --output "${SCHEDULE_ROOT}/anchor.json" \
        --controller-name frozen_anchor \
        --num-sampling-steps "${NUM_SAMPLING_STEPS}" \
        --pilot-particles "${PILOT_PARTICLES}" \
        --pilot-seed "${PILOT_SEED}" \
        --zero
fi

if [[ "${BUILD_RCPT}" == "1" && "${STABILIZED_RCPT}" == "1" && \
      ( ! -f "${SCHEDULE_ROOT}/rcpt.json" || \
        ! -f "${EXPERIMENT_ROOT}/calibration/selection.json" ) ]]; then
    CANDIDATE_ROOT="${SCHEDULE_ROOT}/stabilized_candidates"
    read -r -a PENALTY_SCALE_ARRAY <<<"${STABILIZED_PENALTY_SCALES//,/ }"
    "${PYTHON_LAUNCHER[@]}" "${STABILIZED_BUILDER}" \
        --pilot-csv "$(pilot_csv rcpt)" \
        --output-dir "${CANDIDATE_ROOT}" \
        --num-sampling-steps "${NUM_SAMPLING_STEPS}" \
        --pilot-particles "${PILOT_PARTICLES}" \
        --pilot-seed "${PILOT_SEED}" \
        --max-rank "${RCPT_MAX_RANK}" \
        --full-vcg-schedule "${SCHEDULE_ROOT}/vcg.json" \
        --anchor-schedule "${SCHEDULE_ROOT}/anchor.json" \
        --penalty-scales "${PENALTY_SCALE_ARRAY[@]}" \
        --risk-window "${STABILIZED_RISK_WINDOW}" \
        --coefficient-window "${STABILIZED_COEFFICIENT_WINDOW}" \
        --coefficient-clip 1.0
    if [[ "${STABILIZED_BUILD_CANDIDATES_ONLY}" != "1" ]]; then
        CALIBRATION_SHADOWS="$(<"${CANDIDATE_ROOT}/hydra_shadow_list.txt")"
        run_arm "${EXPERIMENT_ROOT}/calibration/anchor" \
            "${CALIBRATION_PARTICLES}" 1 "${CALIBRATION_SEED}" 0 \
            "${SCHEDULE_ROOT}/anchor.json" none "${CALIBRATION_SHADOWS}" null 1.0
        CALIBRATION_POINTER="${EXPERIMENT_ROOT}/calibration/anchor/status/ace_plus.run_dir"
        CALIBRATION_RUN_DIR="$(<"${CALIBRATION_POINTER}")"
        CALIBRATION_CSV="${CALIBRATION_RUN_DIR}/inference/${TASK_ID}/trial_000_diagnostics/ace_plus_diagnostics.csv"
        "${PYTHON_LAUNCHER[@]}" "${STABILIZED_SELECTOR}" \
            --candidate-manifest "${CANDIDATE_ROOT}/manifest.json" \
            --calibration-csv "${CALIBRATION_CSV}" \
            --output "${SCHEDULE_ROOT}/rcpt.json" \
            --report "${EXPERIMENT_ROOT}/calibration/selection.json" \
            --calibration-particles "${CALIBRATION_PARTICLES}" \
            --calibration-seed "${CALIBRATION_SEED}"
    fi
fi

# Cost-matching Anchor pilot: its zero path is known a priori and is not fitted.
# It is only required for the canonical three-arm analysis.
if [[ "${SKIP_COST_MATCHING_ANCHOR_PILOT}" != "1" ]] && \
   { [[ "${RUN_ANALYSIS}" == "1" ]] || [[ " ${DEPLOY_ARM_ARRAY[*]} " =~ " anchor " ]]; }; then
    run_arm "${EXPERIMENT_ROOT}/pilot/anchor" \
        "${PILOT_PARTICLES}" 1 "${PILOT_SEED}" 0 \
        "${SCHEDULE_ROOT}/anchor.json" none "" null 1.0
fi

if [[ "${STOP_AFTER_SCHEDULES}" == "1" ]]; then
    printf 'Schedules ready; STOP_AFTER_SCHEDULES=1, so deployment was skipped.\n'
    printf 'Schedule root: %s\n' "${SCHEDULE_ROOT}"
    exit 0
fi

# Independent deployment seeds are shared across arms for paired comparisons.
if [[ -n "${SHADOW_SCHEDULE_PATHS_OVERRIDE}" ]]; then
    SHADOW_SCHEDULES="${SHADOW_SCHEDULE_PATHS_OVERRIDE}"
else
    SHADOW_SCHEDULES="[${SCHEDULE_ROOT}/anchor.json,${SCHEDULE_ROOT}/vcg.json"
    if [[ "${BUILD_RCPT}" == "1" ]]; then
        SHADOW_SCHEDULES+=",${SCHEDULE_ROOT}/rcpt.json"
    fi
    if [[ "${BUILD_DIRECTLOO}" == "1" ]]; then
        SHADOW_SCHEDULES+=",${SCHEDULE_ROOT}/directloo.json"
    fi
    SHADOW_SCHEDULES+="]"
fi
for arm in "${DEPLOY_ARM_ARRAY[@]}"; do
    run_arm "${EXPERIMENT_ROOT}/deployment/${arm}" \
        "${DEPLOY_PARTICLES}" "${DEPLOY_TRIALS}" "${DEPLOY_SEED}" \
        "${DEPLOY_EVALUATION}" \
        "${SCHEDULE_ROOT}/${arm}.json" none "${SHADOW_SCHEDULES}" null 1.0
done

if [[ "${RUN_ANALYSIS}" == "1" ]]; then
    "${PYTHON_LAUNCHER[@]}" "${ANALYZER}" \
        --experiment-root "${EXPERIMENT_ROOT}" \
        --data-root "${MOLECULE_ROOT}/data/crossdocked" \
        --task-id "${TASK_ID}" \
        --pilot-particles "${PILOT_PARTICLES}" \
        --pilot-seed "${PILOT_SEED}" \
        --deploy-seed "${DEPLOY_SEED}" \
        --deploy-batch "${DEPLOY_PARTICLES}" \
        --deploy-trials "${DEPLOY_TRIALS}" \
        --experiment-mode "${EXPERIMENT_MODE}" \
        --smc-min-median-ess-fraction "${SMC_MIN_MEDIAN_ESS_FRACTION}" \
        --smc-min-mean-unique-ancestor-fraction \
            "${SMC_MIN_MEAN_UNIQUE_ANCESTOR_FRACTION}" \
        --smc-min-terminal-lineage-fraction "${SMC_MIN_TERMINAL_LINEAGE_FRACTION}"
fi

printf '\nCompleted. Read:\n'
if [[ "${RUN_ANALYSIS}" == "1" ]]; then
    printf '  %s/analysis/report.md\n' "${EXPERIMENT_ROOT}"
    printf '  %s/analysis/arm_summary.csv\n' "${EXPERIMENT_ROOT}"
    printf '  %s/analysis/transport_same_state_summary.csv\n' "${EXPERIMENT_ROOT}"
    printf '  %s/analysis/protocol_checks.json\n' "${EXPERIMENT_ROOT}"
    printf '  %s/analysis/scaffold_pilot_deployment.pdf\n' "${EXPERIMENT_ROOT}"
else
    printf '  deployments under %s/deployment/\n' "${EXPERIMENT_ROOT}"
fi
