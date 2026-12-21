#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOWNSTREAM_ROOT="${DOWNSTREAM_ROOT:-${PROJECT_ROOT}/results/scaffold_basis4_vs12_downstream_260821}"
DOCKING_WORKERS="${DOCKING_WORKERS:-6}"
TMUX_SESSION="${TMUX_SESSION:-scaffold_docking_260821}"
DOCKING_EXHAUSTIVENESS="${DOCKING_EXHAUSTIVENESS:-8}"
DOCKING_NUM_MODES="${DOCKING_NUM_MODES:-9}"
DOCKING_PAD="${DOCKING_PAD:-8.0}"
DOCKING_ROOT="${DOWNSTREAM_ROOT}/docking"

if ! [[ "${DOCKING_WORKERS}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'DOCKING_WORKERS must be a positive integer.\n' >&2
    exit 2
fi
if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
    printf 'tmux session already exists: %s\n' "${TMUX_SESSION}" >&2
    exit 2
fi

mapfile -t task_ids < <(
    find "${DOWNSTREAM_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'task_*' \
        -printf '%f\n' | sed 's/^task_//' | sort -n
)
if (( ${#task_ids[@]} != 76 )); then
    printf 'Expected 76 collected tasks, found %s.\n' "${#task_ids[@]}" >&2
    exit 2
fi

mkdir -p "${DOCKING_ROOT}/logs" "${DOCKING_ROOT}/status"
shards=()
for ((worker=0; worker<DOCKING_WORKERS; worker++)); do
    shards[worker]=""
done
for index in "${!task_ids[@]}"; do
    worker=$((index % DOCKING_WORKERS))
    shards[worker]+=" ${task_ids[index]}"
done

for ((worker=0; worker<DOCKING_WORKERS; worker++)); do
    command="set -o pipefail; cd '${PROJECT_ROOT}' && WORKER_ID='${worker}' TASK_IDS='${shards[worker]}' DOWNSTREAM_ROOT='${DOWNSTREAM_ROOT}' DOCKING_EXHAUSTIVENESS='${DOCKING_EXHAUSTIVENESS}' DOCKING_NUM_MODES='${DOCKING_NUM_MODES}' DOCKING_PAD='${DOCKING_PAD}' bash scripts/run_scaffold_basis4_vs12_docking_worker.sh 2>&1 | tee -a '${DOCKING_ROOT}/logs/worker_${worker}.log'"
    if (( worker == 0 )); then
        tmux new-session -d -s "${TMUX_SESSION}" -n "worker_${worker}" "${command}"
        tmux set-option -t "${TMUX_SESSION}" remain-on-exit on
    else
        tmux new-window -t "${TMUX_SESSION}" -n "worker_${worker}" "${command}"
    fi
done

{
    printf 'launched_at=%s\n' "$(date --iso-8601=seconds)"
    printf 'tmux_session=%s\n' "${TMUX_SESSION}"
    printf 'workers=%s\n' "${DOCKING_WORKERS}"
    printf 'pockets=%s\n' "${#task_ids[@]}"
    printf 'arms=7\n'
    printf 'candidate_slots=8512\n'
    printf 'exhaustiveness=%s\n' "${DOCKING_EXHAUSTIVENESS}"
    printf 'num_modes=%s\n' "${DOCKING_NUM_MODES}"
    printf 'pad=%s\n' "${DOCKING_PAD}"
} > "${DOCKING_ROOT}/protocol.env"

printf 'Launched %s workers in tmux session %s.\n' \
    "${DOCKING_WORKERS}" "${TMUX_SESSION}"
printf 'Monitor: tmux list-windows -t %s\n' "${TMUX_SESSION}"
