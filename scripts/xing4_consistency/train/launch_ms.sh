#!/usr/bin/env bash
# One invocation per selected host, inside the isolated environment.
# PP NODE_RANK MASTER_ADDR MASTER_PORT OUT [worker arguments...]
# A coordinator must independently preflight every host before starting this.
set -eo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
pp=$1 node=$2 master=$3 port=$4 out=$(realpath -m "$5")
shift 5
[[ "$pp" =~ ^(2|4|8)$ && "$node" =~ ^[0-3]$ && "$node" -lt $((pp/2)) ]]
[[ -n "$master" && "$port" =~ ^[0-9]+$ && "$port" -ge 1024 && "$port" -lt 65536 ]]
ms=${MS_ENV:-/work/ms}
budget=${X4_RUN_SECONDS:-480}
[[ "$budget" =~ ^[1-9][0-9]*$ ]]
# Secondary guard only. The controller computes each actual timeout separately.
remaining=$(( $(date -u -d '2026-12-30 15:53:00 UTC' +%s) - $(date -u +%s) - 25 ))
if (( budget > remaining )); then budget=$remaining; fi
(( budget > 20 )) || { echo 'Insufficient time remaining' >&2; exit 2; }
test -x "$ms/bin/python"
test -r "$ms/bin/msrun"
test -d /usr/local/Ascend/cann-9.2.2
test "$(realpath "${ASCEND_HOME_PATH:?source CANN 9.2.2 first}")" = /usr/local/Ascend/cann-9.2.2
export PATH="$ms/bin:$PATH" HYPER_PARALLEL_PLATFORM=mindspore
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export XING4_ACLNN_QUEUE=${XING4_ACLNN_QUEUE:-0} GLOG_v=${GLOG_v:-3}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-240} HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-900}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
hooks=${X4_HOOKS:-/workspace/sglang/scripts/xing4_cmhc}
export PYTHONPATH="$src:$hooks:${X4_MS_PYTHONPATH:-${PYTHONPATH:-}}"
export LD_LIBRARY_PATH="$ms/lib/python3.12/site-packages/mindspore/lib:${LD_LIBRARY_PATH:-}"
mesh=false offset=0 previous=""
for arg in "$@"; do
    if [[ "$arg" == --mesh-only ]]; then mesh=true; fi
    if [[ "$previous" == --stage-offset ]]; then offset=$arg; fi
    if [[ "$arg" == --stage-offset=* ]]; then offset=${arg#*=}; fi
    previous=$arg
done
[[ "$offset" =~ ^[0-7]$ ]]
if ! "$mesh"; then
    [[ "${X4_MHC_MODE:-}" == vendor ]]
    test -r "$hooks/cmhc_hooks.py"
    test -r "${X4_CMHC_PROOF:?missing paired PreCmhc verification}"
    export LD_LIBRARY_PATH="${CMHC_VENDOR_DIR:?}/op_api/lib:$LD_LIBRARY_PATH"
    "$ms/bin/python" -B "$hooks/pre_contract.py"
fi
test ! -e "$out/status.txt"
test ! -e "$out/mesh_status.txt"
mkdir -p "$out"
logs="$out/logs_${offset}_${node}"
mkdir "$logs"
cd "$logs"
date -u '+%FT%TZ' >started.txt
sha256sum "$src"/*.py "$src/launch_ms.sh" >sources.sha256
printf '%q ' "$pp" "$node" "$master" "$port" "$out" "$@" >flags.txt
printf '%s\n' "ASCEND_HOME_PATH=$ASCEND_HOME_PATH" "ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES" \
    "XING4_ACLNN_QUEUE=$XING4_ACLNN_QUEUE" "HCCL_DETERMINISTIC=${HCCL_DETERMINISTIC:-unset}" \
    "HCCL_IF_IP=${HCCL_IF_IP:-unset}" "HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-unset}" \
    "X4_MHC_MODE=${X4_MHC_MODE:-unset}" "X4_CMHC_PIN=${X4_CMHC_PIN:-unset}" \
    "X4_CMHC_PROOF_SHA=${X4_CMHC_PROOF_SHA:-unset}" "X4_RUN_SECONDS=$budget" >env.txt
timeout --kill-after=15s "${budget}s" "$ms/bin/python" -Bu "$ms/bin/msrun" \
    --worker_num="$((pp*4))" --local_worker_num=8 --node_rank="$node" \
    --master_addr="$master" --master_port="$port" --log_dir="$logs" --join=True \
    --cluster_time_out=300 "$src/ms_full.py" --expected-node "$node" --pp "$pp" --out "$out" "$@"
sha256sum --check --quiet sources.sha256
date -u '+%FT%TZ' >ended.txt
