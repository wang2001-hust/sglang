#!/usr/bin/env bash
# One invocation per isolated container after the controller's idle-card and
# shared-output checks. PP NODE_RANK MASTER_ADDR MASTER_PORT OUT [probe options].
set -eo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd -P)
pp=$1 node=$2 master=$3 port=$4 out=$(realpath -m "$5")
shift 5
[[ "$pp" =~ ^(2|4|8)$ && "$node" =~ ^[0-3]$ && "$node" -lt $((pp/2)) ]]
[[ -n "$master" && "$port" =~ ^[0-9]+$ && "$port" -ge 1024 && "$port" -lt 65536 ]]
budget=${X4_RUN_SECONDS:-1800}
[[ "$budget" =~ ^[1-9][0-9]*$ ]]
# Outer timeouts are based on the Windows controller clock. This secondary
# upper bound reserves time for Engine.shutdown, its workers and SSH cleanup.
remaining=$(( $(date -u -d '2026-12-30 15:53:00 UTC' +%s) - $(date -u +%s) - 25 ))
if (( budget > remaining )); then budget=$remaining; fi
(( budget > 35 )) || { echo "Insufficient time remaining" >&2; exit 2; }
repo=${X4_REPO:-/workspace/sglang}
sg=${SG_PYTHON:-${SG_ENV:-/work/sg}/bin/python}
hooks=${X4_HOOKS:-$repo/scripts/xing4_cmhc}
train=${X4_TRAIN:-$src/../train}
[[ "$(realpath "${ASCEND_HOME_PATH:?source CANN 9.2.2 first}")" == /usr/local/Ascend/cann-9.2.2 ]]
[[ "${X4_MHC_MODE:-}" == vendor && -s "${X4_CMHC_PROOF:?source activate_full.sh}" ]]
test -x "$sg" && test -s "$train/x4_weights.py" && test -s "$hooks/cmhc_hooks.py"
export PATH="$(dirname "$sg"):$PATH"
export X4_REPO="$repo" ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export PYTHONPATH="$src:$train:$hooks:$repo/scripts/xing4_single:$repo/python:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${CMHC_VENDOR_DIR:?}/op_api/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-240} HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-900}
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
offset=0 previous=""
for arg in "$@"; do
    if [[ "$previous" == --stage-offset ]]; then offset=$arg; fi
    if [[ "$arg" == --stage-offset=* ]]; then offset=${arg#*=}; fi
    previous=$arg
done
[[ "$offset" =~ ^[0-7]$ ]]
test ! -e "$out/status.txt" && test ! -e "$out/mesh_status.txt" && test ! -e "$out/pilot_status.txt"
mkdir -p "$out"
logs="$out/logs_${offset}_${node}"
mkdir "$logs"
date -u '+%FT%TZ' >"$logs/started.txt"
sha256sum "$src"/*.py "$src/launch_sg.sh" "$train/x4_layout.py" "$train/x4_weights.py" >"$logs/sources.sha256"
printf '%q ' "$pp" "$node" "$master" "$port" "$out" "$@" >"$logs/flags.txt"
printf '%s\n' "ASCEND_HOME_PATH=$ASCEND_HOME_PATH" "ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES" \
    "HCCL_DETERMINISTIC=${HCCL_DETERMINISTIC:-unset}" "HCCL_IF_IP=${HCCL_IF_IP:-unset}" \
    "HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-unset}" "X4_MHC_MODE=$X4_MHC_MODE" \
    "X4_CMHC_PIN=${X4_CMHC_PIN:?}" "X4_CMHC_PROOF_SHA=${X4_CMHC_PROOF_SHA:?}" \
    "X4_RUN_SECONDS=$budget" >"$logs/env.txt"
export TMPDIR="$(mktemp -d /dev/shm/x4sg.XXXXXXXX)"
"$sg" -B "$hooks/pre_contract.py"
timeout --kill-after=15s "${budget}s" "$sg" -Bu "$src/sg_full.py" \
    --pp "$pp" --nnodes "$((pp/2))" --node-rank "$node" --dist-init-addr "$master:$port" \
    --out "$out" --timeout-sec "$((budget-25))" "$@"
sha256sum --check --quiet "$logs/sources.sha256"
date -u '+%FT%TZ' >"$logs/ended.txt"
