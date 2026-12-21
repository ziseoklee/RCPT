#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${project_dir}"

python_bin="${PYTHON_BIN:-${project_dir}/.venv/bin/python}"
output_root="${OUTPUT_ROOT:-${project_dir}/outputs/reward_tilted_directloo_basis12_online_smc_n144_260901}"
fit_seed="${FIT_SEED:?Set FIT_SEED.}"
deploy_seed="${DEPLOY_SEED:?Set DEPLOY_SEED.}"
online_particles="${ONLINE_PARTICLES:-144}"
diffusion_steps="${DIFFUSION_STEPS:-1000}"
device_label="${DEVICE_LABEL:-${CUDA_VISIBLE_DEVICES:-unspecified}}"
run_dir="${output_root}/seed_${fit_seed}/smc"
log_dir="${output_root}/logs"

if [[ "${online_particles}" -ne 144 ]]; then
    printf 'Matched paper budget requires ONLINE_PARTICLES=144.\n' >&2
    exit 2
fi
if [[ -f "${run_dir}/complete" ]]; then
    printf 'Skipping completed online Reward SMC seed=%s\n' "${fit_seed}"
    exit 0
fi
if [[ -e "${run_dir}/summary.json" ]]; then
    printf 'Partial run exists; refusing to overwrite: %s\n' "${run_dir}" >&2
    exit 1
fi

mkdir -p "${run_dir}" "${log_dir}" "${output_root}/status"
{
    printf 'host=%s\n' "${HOSTNAME:-unknown}"
    printf 'physical_gpu=%s\n' "${device_label}"
    printf 'fit_seed=%s\n' "${fit_seed}"
    printf 'deploy_seed=%s\n' "${deploy_seed}"
    printf 'online_particles=%s\n' "${online_particles}"
    printf 'matched_split_budget=16+8x16=144\n'
    printf 'basis=two_reward_legendre_order6_12_fields\n'
    printf 'weight_mode=smc\n'
    printf 'directloo=weighted_deletion_loo_exact_scalar_quadratic\n'
} > "${run_dir}/protocol.env"

printf 'Starting online Reward SMC + Direct LOO seed=%s deploy_seed=%s N=%s GPU=%s\n' \
    "${fit_seed}" "${deploy_seed}" "${online_particles}" "${device_label}"
"${python_bin}" run_reward_tilted_rcpt_multi.py \
    --methods directloo_proposal \
    --fit-particles 16 \
    --deploy-particles "${online_particles}" \
    --deploy-batches 1 \
    --online-fit-output \
    --diffusion-steps "${diffusion_steps}" \
    --fit-seed "${fit_seed}" \
    --deploy-seed "${deploy_seed}" \
    --anchor-scale 0.25 \
    --reward-basis-order 6 \
    --reward-basis-family legendre \
    --normalize-basis-rms \
    --weight-mode smc \
    --output-dir "${run_dir}" \
    2>&1 | tee -a "${log_dir}/seed_${fit_seed}.log"

"${python_bin}" - "${run_dir}/summary.json" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1]))
expected = {"directloo_proposal"}
if not summary.get("online_fit_output"):
    raise SystemExit("summary is not marked online_fit_output")
if int(summary.get("trajectory_budget", -1)) != 144:
    raise SystemExit("trajectory budget is not 144")
if set(summary.get("methods", {})) != expected:
    raise SystemExit("method set is incomplete")
if any(int(row.get("samples", -1)) != 144 for row in summary["methods"].values()):
    raise SystemExit("one or more methods do not contain 144 outputs")
PY

date --iso-8601=seconds > "${run_dir}/completed_at.txt"
touch "${run_dir}/complete"
printf 'Completed online Reward SMC + Direct LOO seed=%s\n' "${fit_seed}"
