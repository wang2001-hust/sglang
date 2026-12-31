#!/usr/bin/env bash
# Use a fresh directory, an explicit DSO hash and at most one idle Ascend950DT.
# The outer controller supplies the task-wide timeout.
set -eo pipefail
umask 077
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo 'usage: bash verify_pre.sh OUT [--build-only|--probe-only|--both]' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd -P)
out=$(realpath -m "$1")
mode=${2:---both}
[[ "$mode" = --build-only || "$mode" = --probe-only || "$mode" = --both ]]
home=/usr/local/Ascend/cann-9.2.2
ms=${MS_PYTHON:-${MS_ENV:-/work/ms}/bin/python}
sg=${SG_PYTHON:-${SG_ENV:-/work/sg}/bin/python}
card=${X4_PROBE_DEVICE:-0}
[[ "$card" =~ ^[0-7]$ ]]
[[ -s "$home/set_env.sh" && -x "$sg" ]]
source "$home/set_env.sh"
[[ $(realpath "$ASCEND_HOME_PATH") = "$home" ]]
source "$here/vendor_env.sh"
[[ "${X4_CMHC_PIN:?pin the selected DSO to the installation record}" =~ ^[a-f0-9]{64}$ ]]
set -u
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export X4_CMHC_BRIDGE="$out/bridge" TMPDIR="$out/tmp"
unset X4_CMHC_PROOF X4_CMHC_PROOF_SHA
if [[ "$mode" != --probe-only ]]; then
    mkdir -m 700 "$out"
    mkdir -m 700 "$TMPDIR"
    "$sg" -B "$here/check_vendor.py" --pin "$X4_CMHC_PIN" --out "$out/vendor.json"
    "$sg" -B "$here/build_bridge.py" "$X4_CMHC_BRIDGE" --pin "$X4_CMHC_PIN"
    ldd "$X4_CMHC_BRIDGE/x4_bridge.so" > "$out/bridge.ldd"
    ldd "$ATK_CUSTOM_OPP_PATH" > "$out/vendor.ldd"
    if grep -q 'not found' "$out/bridge.ldd" "$out/vendor.ldd"; then
        echo "Unresolved library. See $out/*.ldd" >&2
        exit 2
    fi
    if [[ "$mode" = --build-only ]]; then
        echo 'Host dispatch checked. No device kernels launched.'
        exit 0
    fi
fi
test -x "$ms"
test -s "$out/bridge/bridge.json"
test -s "$out/vendor.json"
test ! -e "$out/ms"
test ! -e "$out/sg"
"$sg" -B "$here/check_vendor.py" --pin "$X4_CMHC_PIN"
exec 7>"/dev/shm/xing4-full-cmhc-$card.lock"
flock -n 7 || exit 75
idle() {
    local state
    state=$(npu-smi info)
    if ! awk -v id="$card" '
        $2==id && $4=="Ascend950DT" && $6=="OK" { chip=1; next }
        chip { if ($6==0 && $(NF-3) < 6000 && $(NF-1)==98304) free=1; chip=0 }
        /No running processes found in NPU/ && $8==id { empty=1 }
        END { exit !(free && empty) }
    ' <<<"$state"; then
        echo "No idle Ascend950DT at device $card. Probe deferred." >&2
        exit 75
    fi
}
idle
export ASCEND_RT_VISIBLE_DEVICES="$card"
(
    export HYPER_PARALLEL_PLATFORM=mindspore GLOG_v=3
    export PATH="$(dirname "$ms"):$PATH"
    export LD_LIBRARY_PATH="$CMHC_VENDOR_DIR/op_api/lib:$(dirname "$ms")/../lib/python3.12/site-packages/mindspore/lib:$LD_LIBRARY_PATH"
    export PYTHONPATH="${X4_MS_PYTHONPATH:-$ASCEND_HOME_PATH/python/site-packages:$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe}"
    "$ms" -Bu "$here/pre_probe.py" ms "$out"
) > "$out/ms.log" 2>&1 || { tail -n 30 "$out/ms.log"; exit 1; }
idle
export X4_CMHC_PROOF="$out/layouts.json"
X4_CMHC_PROOF_SHA=$(sha256sum "$X4_CMHC_PROOF" | cut -d' ' -f1)
export X4_CMHC_PROOF_SHA
"$sg" -Bu "$here/pre_probe.py" sg "$out" > "$out/sg.log" 2>&1 || { tail -n 30 "$out/sg.log"; exit 1; }
"$sg" -Bu "$here/pre_probe.py" compare "$out" | tee "$out/compare.log"
export X4_CMHC_PROOF="$out/paired.json"
X4_CMHC_PROOF_SHA=$(sha256sum "$X4_CMHC_PROOF" | cut -d' ' -f1)
"$sg" -B "$here/pre_contract.py"
( cd "$out" && sha256sum paired.json vendor.json bridge/{bridge.json,x4_bridge.so} \
    ms/events.json sg/events.json layouts.json differences.json > checked.sha256 )
echo 'Native PreCmhc forward pair checked. Model validation remains separate.'
