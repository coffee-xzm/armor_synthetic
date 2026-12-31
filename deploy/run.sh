#!/usr/bin/env bash
# 直接运行 deploy 测试程序：
# - 使用默认配置 deploy/config/deploy.json
# - 输出视频由程序按时间戳自动命名（<src>_<model>_YYYYMMDD_HHMMSS.mp4）
# - 默认根据参数选择：带 --video 走离线视频，否则走海康相机实时采集
# 额外参数会原样传给 armor_deploy_test，例如：
#   ./deploy/run.sh --video "thirdparty/.../装甲板.mp4" --seconds 10 --middle --no-show
#   ./deploy/run.sh --seconds 30 --no-show

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONFIG="${SCRIPT_DIR}/config/deploy.json"
BUILD_DIR="${SCRIPT_DIR}/build"
BIN="${BUILD_DIR}/armor_deploy_test"

# 加载 OpenVINO 环境（setupvars.sh 内含未定义变量，且会 shift 调用方 $@，需隔离参数并临时关闭 -u）
ORIG_ARGS=("$@")
if [[ -f /opt/intel/openvino_2024/setupvars.sh ]]; then
    set --
    set +u
    # shellcheck disable=SC1091
    source /opt/intel/openvino_2024/setupvars.sh
    set -u
    set -- "${ORIG_ARGS[@]}"
else
    echo "[run.sh] WARNING: /opt/intel/openvino_2024/setupvars.sh not found; using current environment" >&2
fi

# 未编译时自动编译
if [[ ! -x "${BIN}" ]]; then
    echo "[run.sh] Binary not found, building..."
    cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
    cmake --build "${BUILD_DIR}" -j"$(nproc)"
fi

# 未显式指定输入时，默认使用海康相机
HAS_INPUT=0
for arg in "$@"; do
    case "${arg}" in
        --video|--camera) HAS_INPUT=1 ;;
    esac
done

EXTRA_ARGS=()
if [[ "${HAS_INPUT}" -eq 0 ]]; then
    EXTRA_ARGS+=(--camera)
fi

cd "${REPO_ROOT}"
exec "${BIN}" --config "${CONFIG}" "${EXTRA_ARGS[@]}" "$@"
