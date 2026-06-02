#!/bin/bash
# =============================================================================
# 静态车道线：测试（可选）+ 可视化
#
# 用法：
#   # 仅可视化（已有 results.pkl）
#   bash run_dlc_vis_static.sh
#
#   # 指定 checkpoint，先推理再画图
#   bash run_dlc_vis_static.sh CONFIG CKPT OUT_DIR NUM_SAMPLES
#
# 示例：
#   bash run_dlc_vis_static.sh \
#     configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py \
#     ./work_dirs/fastbev_m0_static_lane_gtaug_v1/latest.pth \
#     ./work_dirs/fastbev_m0_static_lane_gtaug_v1/vis_static \
#     30
# =============================================================================

set -e

CPFS_ROOT=/mnt/cpfs/lujiang
PROJECT_DIR=${CPFS_ROOT}/projects/Fast-BEV
ENV_DIR=${CPFS_ROOT}/envs/fastbev
CONDA_DIR=${CPFS_ROOT}/miniforge3

unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
unset PYTHONPATH
mkdir -p /mnt/data/x2robot_v2
ln -sf ${CPFS_ROOT} /mnt/data/x2robot_v2/lujiang

__conda_setup="$("${CONDA_DIR}/condabin/conda" 'shell.bash' 'hook' 2>/dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    . "${CONDA_DIR}/etc/profile.d/conda.sh" 2>/dev/null || export PATH="${CONDA_DIR}/condabin:$PATH"
fi
unset __conda_setup
conda activate fastbev

export LD_LIBRARY_PATH=${ENV_DIR}/lib/python3.8/site-packages/torch/lib:${ENV_DIR}/lib:$LD_LIBRARY_PATH
export LD_PRELOAD=${ENV_DIR}/lib/libstdc++.so.6

cd ${PROJECT_DIR}

CONFIG=${1:-configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py}
CHECKPOINT=${2:-./work_dirs/fastbev_m0_static_lane_gtaug_v1/latest.pth}
OUT_DIR=${3:-./work_dirs/fastbev_m0_static_lane_gtaug_v1/vis_static}
NUM_SAMPLES=${4:-20}

PKL="${OUT_DIR}/results.pkl"
mkdir -p "${OUT_DIR}"

if [ ! -f "${CHECKPOINT}" ]; then
    echo "[ERROR] Checkpoint not found: ${CHECKPOINT}"
    echo "        可传: bash run_dlc_vis_static.sh CONFIG /path/to/epoch_1.pth OUT_DIR 20"
    exit 1
fi

echo "[1/2] Running tools/test.py (det + static metrics, save pkl) ..."
python tools/test.py "${CONFIG}" "${CHECKPOINT}" \
    --out "${PKL}" \
    --eval bbox

echo "[2/2] Running vis_static_lane.py ..."
python tools/vis_static_lane.py "${CONFIG}" \
    --pkl "${PKL}" \
    --out-dir "${OUT_DIR}" \
    --num-samples "${NUM_SAMPLES}"

echo ""
echo "Finished."
echo "  Metrics: printed above (static_conf_iou, static_* ...)"
echo "  PKL:     ${PKL}"
echo "  Images:  ${OUT_DIR}/00000_*/bev_compare.png 等"
echo "  Open:    ls ${OUT_DIR}/*/bev_compare.png | head"
