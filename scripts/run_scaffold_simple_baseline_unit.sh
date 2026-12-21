#!/usr/bin/env bash
set -Eeuo pipefail

# Run one paired pocket/seed unit of the scaffold simple-baseline matrix.
# The default is the inexpensive seven-arm core:
#   Anchor, VCG, stabilized RCPT-Select, fixed alpha=.5, ridge=.01,
#   rank-2 VCG, causal EMA beta=.9, and coefficient-norm cap=.25.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_ID="${TASK_ID:?Set TASK_ID to one processed CrossDocked task.}"
REPLICATE="${REPLICATE:-0}"
PILOT_PARTICLES="${PILOT_PARTICLES:-8}"
DEPLOY_PARTICLES="${DEPLOY_PARTICLES:-64}"
DEPLOY_TRIALS="${DEPLOY_TRIALS:-1}"
PILOT_SEED="${PILOT_SEED:-271828}"
DEPLOY_SEED="${DEPLOY_SEED:-314159}"
CALIBRATION_PARTICLES="${CALIBRATION_PARTICLES:-16}"
CALIBRATION_SEED="${CALIBRATION_SEED:-1618033}"
DEVICE="${DEVICE:-cuda:0}"
RUN_DOCKING="${RUN_DOCKING:-1}"
NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS:-500}"
BASELINE_CONFIGS="${BASELINE_CONFIGS:-alpha050 ridge1e2 rank2 ema09 clip025}"
STUDY_ROOT="${STUDY_ROOT:-${PROJECT_ROOT}/results/rcpt_main/scaffold_simple_baselines}"
UNIT_ROOT="${STUDY_ROOT}/task_${TASK_ID}/seed_${REPLICATE}"
RUNNER="${PROJECT_ROOT}/scripts/run_scaffold_pilot_deployment.sh"

if [[ ! "${TASK_ID}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'TASK_ID must be a positive integer; got %q\n' "${TASK_ID}" >&2
    exit 2
fi
if [[ ! -f "${PROJECT_ROOT}/molecule/data/crossdocked/processed/${TASK_ID}.pt" ]]; then
    printf 'Missing processed task molecule/data/crossdocked/processed/%s.pt\n' \
        "${TASK_ID}" >&2
    exit 2
fi

common=(
    TASK_ID="${TASK_ID}"
    EXPERIMENT_MODE=proposal_only
    PILOT_PARTICLES="${PILOT_PARTICLES}"
    DEPLOY_PARTICLES="${DEPLOY_PARTICLES}"
    DEPLOY_TRIALS="${DEPLOY_TRIALS}"
    PILOT_SEED="${PILOT_SEED}"
    DEPLOY_SEED="${DEPLOY_SEED}"
    DEVICE="${DEVICE}"
    RUN_DOCKING="${RUN_DOCKING}"
    NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS}"
)

printf 'Running base methods for task=%s replicate=%s on %s\n' \
    "${TASK_ID}" "${REPLICATE}" "${DEVICE}"
env "${common[@]}" \
    EXPERIMENT_ROOT="${UNIT_ROOT}/config_base" \
    BUILD_RCPT=1 \
    STABILIZED_RCPT=1 \
    RCPT_MAX_RANK=2 \
    CALIBRATION_PARTICLES="${CALIBRATION_PARTICLES}" \
    CALIBRATION_SEED="${CALIBRATION_SEED}" \
    STABILIZED_PENALTY_SCALES="0 0.125 0.25 0.5 1 2" \
    STABILIZED_RISK_WINDOW=21 \
    STABILIZED_COEFFICIENT_WINDOW=9 \
    DEPLOY_ARMS="anchor vcg rcpt" \
    RUN_ANALYSIS=1 \
    bash "${RUNNER}"

base_pointer="${UNIT_ROOT}/config_base/pilot/vcg/status/ace_plus.run_dir"
base_run_dir="$(<"${base_pointer}")"
base_pilot_csv="${base_run_dir}/inference/${TASK_ID}/trial_000_diagnostics/ace_plus_diagnostics.csv"
if [[ ! -f "${base_pilot_csv}" ]]; then
    printf 'Base VCG pilot trace is missing: %s\n' "${base_pilot_csv}" >&2
    exit 1
fi

read -r -a configs <<<"${BASELINE_CONFIGS//,/ }"
for config in "${configs[@]}"; do
    coefficient_scale=1.0
    ema_beta=0.0
    norm_clip=""
    ridge=1e-4
    max_rank=null
    pilot_override="${base_pilot_csv}"
    case "${config}" in
        alpha025)
            coefficient_scale=0.25
            controller_name=frozen_fixed_alpha_025
            ;;
        alpha050)
            coefficient_scale=0.50
            controller_name=frozen_fixed_alpha_050
            ;;
        alpha075)
            coefficient_scale=0.75
            controller_name=frozen_fixed_alpha_075
            ;;
        ridge1e3)
            ridge=1e-3
            controller_name=frozen_ridge_1e3
            pilot_override=""
            ;;
        ridge1e2)
            ridge=1e-2
            controller_name=frozen_ridge_1e2
            pilot_override=""
            ;;
        rank2)
            max_rank=2
            controller_name=frozen_rank_2
            pilot_override=""
            ;;
        ema09)
            ema_beta=0.9
            controller_name=frozen_ema_09
            ;;
        clip025)
            norm_clip=0.25
            controller_name=frozen_norm_clip_025
            ;;
        *)
            printf 'Unknown BASELINE_CONFIGS entry: %q\n' "${config}" >&2
            exit 2
            ;;
    esac
    printf 'Running %s for task=%s replicate=%s\n' \
        "${config}" "${TASK_ID}" "${REPLICATE}"
    env "${common[@]}" \
        EXPERIMENT_ROOT="${UNIT_ROOT}/config_${config}" \
        BUILD_RCPT=0 \
        STABILIZED_RCPT=0 \
        DEPLOY_ARMS=vcg \
        RUN_ANALYSIS=0 \
        ACE_PLUS_RIDGE="${ridge}" \
        VCG_MAX_RANK="${max_rank}" \
        VCG_PILOT_CSV_OVERRIDE="${pilot_override}" \
        VCG_COEFFICIENT_SCALE="${coefficient_scale}" \
        VCG_EMA_BETA="${ema_beta}" \
        VCG_NORM_CLIP="${norm_clip}" \
        VCG_CONTROLLER_NAME="${controller_name}" \
        bash "${RUNNER}"
done

printf 'Completed task=%s replicate=%s: %s\n' \
    "${TASK_ID}" "${REPLICATE}" "${UNIT_ROOT}"
