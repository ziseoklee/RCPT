#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${project_dir}"

python_bin="${PYTHON_BIN:-${project_dir}/.venv/bin/python}"
output_root="${OUTPUT_ROOT:?Set OUTPUT_ROOT.}"
fit_seed="${FIT_SEED:?Set FIT_SEED.}"
deploy_seed="${DEPLOY_SEED:?Set DEPLOY_SEED.}"
online_particles="${ONLINE_PARTICLES:-144}"
diffusion_steps="${DIFFUSION_STEPS:-1000}"
device_label="${DEVICE_LABEL:-${CUDA_VISIBLE_DEVICES:-unspecified}}"
run_dir="${output_root}/seed_${fit_seed}/smc"
log_dir="${output_root}/logs"

if [[ "${online_particles}" -ne 144 ]]; then
    printf 'Matched online budget requires ONLINE_PARTICLES=144.\n' >&2
    exit 2
fi
if [[ -f "${run_dir}/complete" ]]; then
    printf 'Skipping completed online ECG seed=%s\n' "${fit_seed}"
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
    printf 'basis=two_reward_legendre_order6_12_fields\n'
    printf 'controller=online_ecg_ritz\n'
    printf 'coefficient_clip=2.0\n'
    printf 'weight_mode=smc\n'
} > "${run_dir}/protocol.env"

"${python_bin}" run_reward_tilted_ecg_online.py \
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
    --coefficient-clip 2.0 \
    --output-dir "${run_dir}" \
    2>&1 | tee -a "${log_dir}/seed_${fit_seed}.log"

"${python_bin}" - "${run_dir}/summary.json" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1]))
if not summary.get("online_fit_output"):
    raise SystemExit("summary is not online_fit_output")
if int(summary.get("trajectory_budget", -1)) != 144:
    raise SystemExit("trajectory budget is not 144")
if set(summary.get("methods", {})) != {"ecg_proposal"}:
    raise SystemExit("unexpected method set")
row = summary["methods"]["ecg_proposal"]
if int(row.get("samples", -1)) != 144:
    raise SystemExit("ECG output count is not 144")
controller = row.get("controller", {})
if float(controller.get("mean_alpha", -1.0)) != 1.0:
    raise SystemExit("ECG was unexpectedly amplitude-shrunk")
PY

date --iso-8601=seconds > "${run_dir}/completed_at.txt"
touch "${run_dir}/complete"
