#!/usr/bin/env bash
set -Eeuo pipefail

# Active-path molecular generation from the already fitted matched Scaffold
# schedules.  Anchor is generated once; VCG-4, VCG-12, and RCPT-12 are run at
# fit N=16 and N=64 with a common deployment seed.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MOLECULE_ROOT="${PROJECT_ROOT}/molecule"
TASK_ID="${TASK_ID:?Set TASK_ID.}"
MATCHED_ROOT="${MATCHED_ROOT:?Set the completed matched-study root.}"
DOWNSTREAM_ROOT="${DOWNSTREAM_ROOT:-${PROJECT_ROOT}/results/scaffold_basis4_vs12_downstream_260821}"
DEPLOY_PARTICLES="${DEPLOY_PARTICLES:-16}"
DEPLOY_BATCH_SIZE="${DEPLOY_BATCH_SIZE:-${DEPLOY_PARTICLES}}"
DEPLOY_NUM_TRIALS="${DEPLOY_NUM_TRIALS:-1}"
DEPLOY_SEED="${DEPLOY_SEED:?Set DEPLOY_SEED.}"
FIT_SEED="${FIT_SEED:-424242}"
NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS:-500}"
DEVICE="${DEVICE:-cuda:0}"
DOWNSTREAM_ARMS="${DOWNSTREAM_ARMS:-anchor n16_vcg4 n16_vcg12 n16_rcpt12 n64_vcg4 n64_vcg12 n64_rcpt12}"
DIRECT_PYTHON="${MOLECULE_ROOT}/.venv/bin/python"
RUNNER="${MOLECULE_ROOT}/scripts/run_ace_vs_ace_plus_crossdocked.sh"
UNIT_ROOT="${DOWNSTREAM_ROOT}/task_${TASK_ID}/deploy_seed_${DEPLOY_SEED}"

export PATH="${PROJECT_ROOT}/.portable/bin:${PATH}"
export PYTHONPATH="${PROJECT_ROOT}:${MOLECULE_ROOT}/src:${MOLECULE_ROOT}/src/pretrained_models/DiffSBDD:${MOLECULE_ROOT}/src/pretrained_models/GeoDiff:${MOLECULE_ROOT}/src/pretrained_models/e3_diffusion_for_molecules${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -f "${UNIT_ROOT}/complete" ]]; then
    printf 'Skipping completed downstream task=%s\n' "${TASK_ID}"
    exit 0
fi
if [[ ! "${TASK_ID}" =~ ^[1-9][0-9]*$ ]] || \
   [[ ! "${DEPLOY_PARTICLES}" =~ ^[1-9][0-9]*$ ]] || \
   [[ ! "${DEPLOY_BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]] || \
   [[ ! "${DEPLOY_NUM_TRIALS}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'TASK_ID and deployment counts must be positive integers.\n' >&2
    exit 2
fi
if (( DEPLOY_BATCH_SIZE * DEPLOY_NUM_TRIALS != DEPLOY_PARTICLES )); then
    printf 'DEPLOY_BATCH_SIZE * DEPLOY_NUM_TRIALS must equal DEPLOY_PARTICLES.\n' >&2
    exit 2
fi
if [[ ! -x "${DIRECT_PYTHON}" ]]; then
    printf 'Missing Python interpreter: %s\n' "${DIRECT_PYTHON}" >&2
    exit 2
fi

schedule_dir() {
    local fit_particles="$1"
    printf '%s/n%s/task_%s/seed_%s/matched_schedules\n' \
        "${MATCHED_ROOT}" "${fit_particles}" "${TASK_ID}" "${FIT_SEED}"
}

for fit_particles in 16 64; do
    if [[ ! -f "$(schedule_dir "${fit_particles}")/manifest.json" ]]; then
        printf 'Missing matched schedules for task=%s N=%s.\n' \
            "${TASK_ID}" "${fit_particles}" >&2
        exit 2
    fi
done

mkdir -p "${UNIT_ROOT}/logs"

stage_complete() {
    local stage_root="$1"
    local pointer="${stage_root}/status/ace_plus.run_dir"
    [[ -s "${pointer}" ]] || return 1
    local run_dir
    run_dir="$(<"${pointer}")"
    [[ -f "${run_dir}/inference_status.json" ]] || return 1
    [[ -f "${run_dir}/evaluation/summary.csv" ]] || return 1
    "${DIRECT_PYTHON}" -c \
        'import json,sys; raise SystemExit(json.load(open(sys.argv[1]))["status"] != "complete")' \
        "${run_dir}/inference_status.json"
}

run_schedule() {
    local label="$1"
    local schedule_path="$2"
    local stage_root="${UNIT_ROOT}/${label}"
    if stage_complete "${stage_root}"; then
        printf 'Skipping completed downstream stage: %s\n' "${label}"
        return
    fi
    if [[ ! -f "${schedule_path}" ]]; then
        printf 'Missing schedule: %s\n' "${schedule_path}" >&2
        exit 2
    fi
    if [[ -d "${stage_root}/ace_plus/runs" ]] &&
       find "${stage_root}/ace_plus/runs" -mindepth 1 -maxdepth 1 \
           -type d -print -quit | grep -q .; then
        printf 'Partial downstream stage exists: %s\n' "${stage_root}" >&2
        exit 1
    fi

    printf 'Starting downstream task=%s arm=%s deploy_N=%s batch=%s trials=%s seed=%s\n' \
        "${TASK_ID}" "${label}" "${DEPLOY_PARTICLES}" \
        "${DEPLOY_BATCH_SIZE}" "${DEPLOY_NUM_TRIALS}" "${DEPLOY_SEED}"
    ACE_DIRECT_PYTHON="${DIRECT_PYTHON}" \
    RUN_NAME="${label}" \
    OUTPUT_ROOT="${stage_root}" \
    RUN_ACE=0 \
    RUN_ACE_PLUS=1 \
    RUN_EVALUATION=1 \
    ACE_PLUS_DEVICE="${DEVICE}" \
    BATCH_SIZE="${DEPLOY_BATCH_SIZE}" \
    NUM_TRIALS="${DEPLOY_NUM_TRIALS}" \
    MAX_TASKS=null \
    SEED="${DEPLOY_SEED}" \
    NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS}" \
    ODE_START_T=0.98 \
    DIVERGENCE_METHOD=hutchinson \
    RESAMPLING_STRATEGY=ess_threshold \
    RESAMPLING_STEP_INTERVAL=10 \
    RESAMPLING_ESS_THRESHOLD=0.5 \
    RESAMPLING_DIAGNOSTICS=true \
    PROFILE_RUNTIME=true \
    DECODE_MOLECULES=true \
    EVALUATION_METRICS=druglikeness \
    EXPECTED_NUM_SAMPLES="${DEPLOY_PARTICLES}" \
    ACE_PLUS_BASIS=component_relative_logq_legendre3 \
    ACE_PLUS_RIDGE=1e-4 \
    bash "${RUNNER}" \
        "benchmark.task_ids=[${TASK_ID}]" \
        sampler.apply_feynman_kac_correction=false \
        sampler.final_resample=false \
        sampler.risk_controller=none \
        sampler.ace_plus_basis=component_relative_logq_legendre3 \
        "sampler.ace_plus_controller_schedule_path=${schedule_path}" \
        2>&1 | tee -a "${UNIT_ROOT}/logs/${label}.log"
}

n16_schedules="$(schedule_dir 16)"
n64_schedules="$(schedule_dir 64)"
read -r -a downstream_arms <<< "${DOWNSTREAM_ARMS//,/ }"
for arm in "${downstream_arms[@]}"; do
    case "${arm}" in
        anchor) schedule_path="${n16_schedules}/anchor12.json" ;;
        n16_vcg4) schedule_path="${n16_schedules}/vcg4.json" ;;
        n16_vcg12) schedule_path="${n16_schedules}/vcg12.json" ;;
        n16_rcpt12) schedule_path="${n16_schedules}/rcpt12.json" ;;
        n64_vcg4) schedule_path="${n64_schedules}/vcg4.json" ;;
        n64_vcg12) schedule_path="${n64_schedules}/vcg12.json" ;;
        n64_rcpt12) schedule_path="${n64_schedules}/rcpt12.json" ;;
        *)
            printf 'Unknown downstream arm: %s\n' "${arm}" >&2
            exit 2
            ;;
    esac
    run_schedule "${arm}" "${schedule_path}"
done

date --iso-8601=seconds > "${UNIT_ROOT}/completed_at.txt"
touch "${UNIT_ROOT}/complete"
printf 'Completed downstream task=%s\n' "${TASK_ID}"
