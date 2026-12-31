#!/usr/bin/env bash
# Source in a fresh subshell *after* the requested CANN set_env.sh. This file
# does not evaluate a generated env file or change the shared installation.
if [[ $# != 2 ]];then
    echo 'usage: source activate_checked.sh PRODUCT_DIR PROBE_DIR' >&2
    return 2
fi
x4_checked_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P) || return 2
x4_product=$(realpath "$1") || return 2
x4_probe=$(realpath "$2") || return 2
test -s "$x4_product/vendor.json" && test -s "$x4_product/vendor.path" || return 2
test -s "$x4_probe/checked.sha256" && test -s "$x4_probe/paired.json" || return 2
( cd "$x4_probe" && sha256sum -c --quiet checked.sha256 ) || return 2
CMHC_VENDOR_DIR=$(cat "$x4_product/vendor.path") || return 2
[[ "$(realpath "$CMHC_VENDOR_DIR")" = "$x4_product/product/"* ]] || return 2
export CMHC_VENDOR_DIR
source "$x4_checked_here/vendor_env.sh" || return 2
X4_CMHC_PIN=$(python -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["sha256"])' "$x4_product/vendor.json") || return 2
export X4_CMHC_PIN
python -B "$x4_checked_here/check_vendor.py" --pin "$X4_CMHC_PIN" || return 2
export X4_CMHC_BRIDGE="$x4_probe/bridge"
export X4_CMHC_PROOF="$x4_probe/paired.json"
X4_CMHC_PROOF_SHA=$(sha256sum "$X4_CMHC_PROOF"|cut -d' ' -f1) || return 2
export X4_CMHC_PROOF_SHA
python -B "$x4_checked_here/pre_contract.py" || return 2
export X4_MHC_MODE=vendor
unset x4_checked_here x4_product x4_probe
