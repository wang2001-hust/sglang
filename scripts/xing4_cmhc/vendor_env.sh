#!/usr/bin/env bash
# Source after CANN set_env.sh. A private build can set CMHC_VENDOR_DIR explicitly.
export CMHC_VENDOR_DIR="${CMHC_VENDOR_DIR:-${ASCEND_OPP_PATH:?source set_env.sh first}/vendors/customize_transformer}"
test -r "$CMHC_VENDOR_DIR/op_api/lib/libcust_opapi.so" || { echo 'CMHC op_api library missing' >&2; return 2; }
export ASCEND_CUSTOM_OPP_PATH="${CMHC_VENDOR_DIR}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
export LD_LIBRARY_PATH="${CMHC_VENDOR_DIR}/op_api/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export ATK_CUSTOM_OPP_PATH="${CMHC_VENDOR_DIR}/op_api/lib/libcust_opapi.so"
nm -D "$ATK_CUSTOM_OPP_PATH" | grep -E 'aclnnMhcPreCmhc(Backward)?GetWorkspaceSize' || return 2
