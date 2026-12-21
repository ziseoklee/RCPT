#!/usr/bin/env bash
set -Eeuo pipefail

# One risk-only scaffold component-attribution unit. This fits/builds frozen
# schedules, selects on 16 disjoint particles, and evaluates on another 16
# common-state particles. It never launches the 64-particle decoded deployment.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_ID="${TASK_ID:?Set TASK_ID to one processed CrossDocked task.}"
REPLICATE="${REPLICATE:-0}"
PILOT_SEED="${PILOT_SEED:-271828}"
CALIBRATION_SEED="${CALIBRATION_SEED:-30330033}"
HOLDOUT_SEED="${HOLDOUT_SEED:-40330039}"
PILOT_PARTICLES="${PILOT_PARTICLES:-8}"
CALIBRATION_PARTICLES="${CALIBRATION_PARTICLES:-16}"
HOLDOUT_PARTICLES="${HOLDOUT_PARTICLES:-16}"
NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS:-500}"
DEVICE="${DEVICE:-cuda:0}"
RIDGE_VALUES="${RIDGE_VALUES:-1e-4 1e-2}"
SOURCE_SIMPLE_STUDY_ROOT="${SOURCE_SIMPLE_STUDY_ROOT:-}"
STUDY_ROOT="${STUDY_ROOT:-${PROJECT_ROOT}/results/rcpt_main/scaffold_component_risk}"
UNIT_ROOT="${STUDY_ROOT}/task_${TASK_ID}/seed_${REPLICATE}"
RUNNER="${PROJECT_ROOT}/scripts/run_scaffold_pilot_deployment.sh"
BUILDER="${PROJECT_ROOT}/molecule/scripts/build_scaffold_component_schedules.py"

if [[ ! "${TASK_ID}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'TASK_ID must be a positive integer; got %q\n' "${TASK_ID}" >&2
    exit 2
fi
if [[ ! -f "${PROJECT_ROOT}/molecule/data/crossdocked/processed/${TASK_ID}.pt" ]]; then
    printf 'Missing processed task %s.pt\n' "${TASK_ID}" >&2
    exit 2
fi
if [[ "${PILOT_SEED}" == "${CALIBRATION_SEED}" || \
      "${PILOT_SEED}" == "${HOLDOUT_SEED}" || \
      "${CALIBRATION_SEED}" == "${HOLDOUT_SEED}" ]]; then
    printf 'Pilot, calibration, and holdout seeds must be pairwise disjoint.\n' >&2
    exit 2
fi

mkdir -p "${UNIT_ROOT}"

run_dir_from_pointer() {
    local pointer="$1"
    local run_dir
    if [[ ! -s "${pointer}" ]]; then
        printf 'Missing run pointer: %s\n' "${pointer}" >&2
        return 1
    fi
    IFS= read -r run_dir <"${pointer}"
    if [[ -z "${run_dir}" ]]; then
        printf 'Empty run pointer: %s\n' "${pointer}" >&2
        return 1
    fi
    printf '%s\n' "${run_dir}"
}

pilot_csv() {
    local experiment_root="$1"
    local arm="$2"
    local run_dir
    run_dir="$(run_dir_from_pointer \
        "${experiment_root}/pilot/${arm}/status/ace_plus.run_dir")"
    printf '%s/inference/%s/trial_000_diagnostics/ace_plus_diagnostics.csv\n' \
        "${run_dir}" "${TASK_ID}"
}

common=(
    TASK_ID="${TASK_ID}"
    EXPERIMENT_MODE=proposal_only
    PILOT_PARTICLES="${PILOT_PARTICLES}"
    PILOT_SEED="${PILOT_SEED}"
    DEVICE="${DEVICE}"
    RUN_DOCKING=0
    NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS}"
    RUN_ANALYSIS=0
    DEPLOY_EVALUATION=0
    DECODE_MOLECULES=0
    SKIP_COST_MATCHING_ANCHOR_PILOT=1
)

SOURCE_BASE=""
if [[ -n "${SOURCE_SIMPLE_STUDY_ROOT}" ]]; then
    source_candidate="${SOURCE_SIMPLE_STUDY_ROOT}/task_${TASK_ID}/seed_${REPLICATE}/config_base"
    if [[ -d "${source_candidate}" ]]; then
        SOURCE_BASE="${source_candidate}"
        printf 'Reusing stabilized source schedules: %s\n' "${SOURCE_BASE}"
    else
        printf 'No reusable source unit at %s; fitting it in this study.\n' \
            "${source_candidate}"
    fi
fi
if [[ -z "${SOURCE_BASE}" ]]; then
    SOURCE_BASE="${UNIT_ROOT}/source_stabilized"
    printf 'Building rank-two stabilized source schedules for task=%s seed=%s\n' \
        "${TASK_ID}" "${PILOT_SEED}"
    env "${common[@]}" \
        EXPERIMENT_ROOT="${SOURCE_BASE}" \
        BUILD_RCPT=1 \
        STABILIZED_RCPT=1 \
        RCPT_MAX_RANK=2 \
        CALIBRATION_PARTICLES="${CALIBRATION_PARTICLES}" \
        CALIBRATION_SEED="${CALIBRATION_SEED}" \
        STABILIZED_PENALTY_SCALES="0 0.125 0.25 0.5 1 2" \
        STABILIZED_RISK_WINDOW=21 \
        STABILIZED_COEFFICIENT_WINDOW=9 \
        STABILIZED_BUILD_CANDIDATES_ONLY=1 \
        STOP_AFTER_SCHEDULES=1 \
        bash "${RUNNER}"
fi

rank2_pilot_csv="$(pilot_csv "${SOURCE_BASE}" rcpt)"
stabilized_manifest="${SOURCE_BASE}/schedules/stabilized_candidates/manifest.json"
anchor_schedule="${SOURCE_BASE}/schedules/anchor.json"
reference_vcg_schedule="${SOURCE_BASE}/schedules/vcg.json"
for required in \
    "${rank2_pilot_csv}" "${stabilized_manifest}" \
    "${anchor_schedule}" "${reference_vcg_schedule}"; do
    if [[ ! -f "${required}" ]]; then
        printf 'Required stabilized source artifact is missing: %s\n' \
            "${required}" >&2
        exit 1
    fi
done

FULL_CORE_ROOT="${UNIT_ROOT}/full_core"
printf 'Building matched full-rank VCG/RCPT schedules\n'
env "${common[@]}" \
    EXPERIMENT_ROOT="${FULL_CORE_ROOT}" \
    BUILD_RCPT=1 \
    STABILIZED_RCPT=0 \
    VCG_PILOT_CSV_OVERRIDE="${rank2_pilot_csv}" \
    STOP_AFTER_SCHEDULES=1 \
    bash "${RUNNER}"
full_core_pilot_csv="$(pilot_csv "${FULL_CORE_ROOT}" rcpt)"
# The shadow populations deploy Anchor and only need a syntactically valid
# VCG source schedule. Reusing this trace avoids a scientifically redundant
# second N=8 fit: full-rank VCG and core RCPT are both reconstructed from the
# raw/selected coefficients of full_core_pilot_csv.
full_core_vcg_pilot_csv="${rank2_pilot_csv}"

read -r -a ridge_values <<<"${RIDGE_VALUES//,/ }"
if [[ "${#ridge_values[@]}" -eq 0 ]]; then
    printf 'RIDGE_VALUES must be nonempty.\n' >&2
    exit 2
fi
ridge_builder_args=()
for ridge in "${ridge_values[@]}"; do
    case "${ridge}" in
        1e-4|0.0001)
            # The builder aliases this to raw full-rank VCG from the matched
            # full-core RCPT pilot. No additional pilot is needed.
            continue
            ;;
        1e-3|0.001)
            label=1e3
            config=ridge1e3
            schedule="${UNIT_ROOT}/${config}/schedules/vcg.json"
            ;;
        1e-2|0.01)
            label=1e2
            config=ridge1e2
            reusable_ridge="${SOURCE_SIMPLE_STUDY_ROOT}/task_${TASK_ID}/seed_${REPLICATE}/config_ridge1e2/schedules/vcg.json"
            if [[ -n "${SOURCE_SIMPLE_STUDY_ROOT}" && -f "${reusable_ridge}" ]]; then
                schedule="${reusable_ridge}"
            else
                schedule="${UNIT_ROOT}/${config}/schedules/vcg.json"
            fi
            ;;
        1e-1|0.1)
            label=1e1
            config=ridge1e1
            schedule="${UNIT_ROOT}/${config}/schedules/vcg.json"
            ;;
        *)
            printf 'Unsupported RIDGE_VALUES entry: %q\n' "${ridge}" >&2
            exit 2
            ;;
    esac
    if [[ ! -f "${schedule}" ]]; then
        printf 'Building fixed-ridge pilot: ridge=%s\n' "${ridge}"
        env "${common[@]}" \
            EXPERIMENT_ROOT="${UNIT_ROOT}/${config}" \
            BUILD_RCPT=0 \
            STABILIZED_RCPT=0 \
            DEPLOY_ARMS="anchor vcg" \
            ACE_PLUS_RIDGE="${ridge}" \
            STOP_AFTER_SCHEDULES=1 \
            bash "${RUNNER}"
    fi
    ridge_builder_args+=(--ridge-schedule "${label}=${schedule}")
done

COMPONENT_ROOT="${UNIT_ROOT}/component_schedules"
source "${PROJECT_ROOT}/ace_env/bin/activate"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/molecule/src${PYTHONPATH:+:${PYTHONPATH}}"
python "${BUILDER}" \
    --full-core-pilot-csv "${full_core_pilot_csv}" \
    --rank2-pilot-csv "${rank2_pilot_csv}" \
    --stabilized-manifest "${stabilized_manifest}" \
    --anchor-schedule "${anchor_schedule}" \
    --reference-vcg-schedule "${reference_vcg_schedule}" \
    --num-sampling-steps "${NUM_SAMPLING_STEPS}" \
    "${ridge_builder_args[@]}" \
    --output-dir "${COMPONENT_ROOT}"
shadow_schedules="$(<"${COMPONENT_ROOT}/shadow_list.txt")"

run_shadow_population() {
    local name="$1"
    local particles="$2"
    local seed="$3"
    printf 'Running %s common-state shadow population: N=%s seed=%s\n' \
        "${name}" "${particles}" "${seed}"
    env "${common[@]}" \
        EXPERIMENT_ROOT="${UNIT_ROOT}/${name}" \
        BUILD_RCPT=0 \
        STABILIZED_RCPT=0 \
        VCG_PILOT_CSV_OVERRIDE="${full_core_vcg_pilot_csv}" \
        DEPLOY_PARTICLES="${particles}" \
        DEPLOY_TRIALS=1 \
        DEPLOY_SEED="${seed}" \
        DEPLOY_ARMS=anchor \
        SHADOW_SCHEDULE_PATHS_OVERRIDE="${shadow_schedules}" \
        bash "${RUNNER}"
}

run_shadow_population calibration "${CALIBRATION_PARTICLES}" "${CALIBRATION_SEED}"
run_shadow_population holdout "${HOLDOUT_PARTICLES}" "${HOLDOUT_SEED}"

printf 'Completed risk-only component unit: %s\n' "${UNIT_ROOT}"
