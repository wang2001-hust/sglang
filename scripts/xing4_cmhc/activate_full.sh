#!/usr/bin/env bash
# Source AFTER framework setup in the process that launches a model.
# The operator path must stay first even when the frameworks ship other vendors.
if [[ $# != 1 ]]; then
    echo 'usage: source activate_full.sh PROBE_DIR' >&2
    return 2
fi
x4_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P) || return 2
x4_probe=$(realpath "$1") || return 2
x4_python=${SG_PYTHON:-${SG_ENV:-/work/sg}/bin/python}
[[ $(realpath "${ASCEND_HOME_PATH:?source CANN 9.2.2 first}") == /usr/local/Ascend/cann-9.2.2 ]] || return 2
( cd "$x4_probe" && sha256sum -c --quiet checked.sha256 ) || return 2
CMHC_VENDOR_DIR=$("$x4_python" -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["vendor"])' "$x4_probe/vendor.json") || return 2
X4_CMHC_PIN=$("$x4_python" -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["sha256"])' "$x4_probe/vendor.json") || return 2
export CMHC_VENDOR_DIR X4_CMHC_PIN
source "$x4_here/vendor_env.sh" || return 2
export X4_CMHC_BRIDGE="$x4_probe/bridge" X4_CMHC_PROOF="$x4_probe/paired.json"
X4_CMHC_PROOF_SHA=$(sha256sum "$X4_CMHC_PROOF"|cut -d' ' -f1) || return 2
export X4_CMHC_PROOF_SHA
"$x4_python" -B "$x4_here/check_vendor.py" --pin "$X4_CMHC_PIN" || return 2
"$x4_python" -B "$x4_here/pre_contract.py" || return 2
export X4_MHC_MODE=vendor
export PYTHONPATH="$x4_here${PYTHONPATH:+:$PYTHONPATH}"
unset x4_here x4_probe x4_python
