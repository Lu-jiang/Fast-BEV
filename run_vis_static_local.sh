#!/bin/bash
# =============================================================================
# 开发机：静态车道线 测试 + 可视化（不依赖 DLC / cpfs 路径）
#
# 用法：
#   bash run_vis_static_local.sh
#   bash run_vis_static_local.sh CONFIG CKPT OUT_DIR NUM_SAMPLES
#
# 说明：
#   - 权重可读即可（work_dirs 里 .pth 常为 root 创建，只读没问题）
#   - 图片默认写到 ./output/vis_static_lane（当前用户可写）
# =============================================================================

set -e
cd "$(dirname "$0")"

CONFIG=${1:-configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py}
CHECKPOINT=${2:-./work_dirs/fastbev_m0_static_lane_gtaug_v1/epoch_5.pth}
OUT_DIR=${3:-./output/vis_static_lane}
NUM_SAMPLES=${4:-10}
MODE=${MODE:-vis}  # vis=只画图 | full=先 test 再画图

if [ ! -f "${CHECKPOINT}" ]; then
    echo "[ERROR] Checkpoint not found: ${CHECKPOINT}"
    exit 1
fi

mkdir -p "${OUT_DIR}"

if [ "${MODE}" = "full" ]; then
    PKL="${OUT_DIR}/results.pkl"
    echo "[1/2] tools/test.py ..."
    python tools/test.py "${CONFIG}" "${CHECKPOINT}" --out "${PKL}" --eval bbox
    echo "[2/2] vis_static_lane.py (from pkl) ..."
    python tools/vis_static_lane.py "${CONFIG}" \
        --pkl "${PKL}" \
        --out-dir "${OUT_DIR}" \
        --num-samples "${NUM_SAMPLES}" \
        --conf-thresh "${CONF_THRESH:-0.1}" \
        --ignore-border "${IGNORE_BORDER:-5}"
else
    echo "[vis] vis_static_lane.py (checkpoint, no full test) ..."
    python tools/vis_static_lane.py "${CONFIG}" \
        --checkpoint "${CHECKPOINT}" \
        --out-dir "${OUT_DIR}" \
        --num-samples "${NUM_SAMPLES}" \
        --conf-thresh "${CONF_THRESH:-0.1}" \
        --ignore-border "${IGNORE_BORDER:-5}"
fi

echo ""
echo "Done. Images: ${OUT_DIR}/*/bev_compare.png"
ls "${OUT_DIR}"/*/bev_compare.png 2>/dev/null | head -5 || true
