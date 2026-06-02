#!/bin/bash
# =============================================================================
# Fast-BEV 测试脚本（训练完成后使用）
#
# 输出：
#   - 3D 检测指标（--eval bbox）
#   - StaticLaneHead 指标（结果含 static_map 时自动 evaluate_static）
#   - results.pkl
#
# 可视化请用：bash run_dlc_vis_static.sh  或  python tools/vis_static_lane.py
#
# 用法：bash run_dlc_test.sh [CONFIG] [CHECKPOINT] [OUT_DIR] [GPUS]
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
    if [ -f "${CONDA_DIR}/etc/profile.d/conda.sh" ]; then
        . "${CONDA_DIR}/etc/profile.d/conda.sh"
    else
        export PATH="${CONDA_DIR}/condabin:$PATH"
    fi
fi
unset __conda_setup

conda config --add envs_dirs ${CPFS_ROOT}/envs
conda activate fastbev

export LD_LIBRARY_PATH=${ENV_DIR}/lib/python3.8/site-packages/torch/lib:${ENV_DIR}/lib:/usr/local/cuda-12.1/compat:$LD_LIBRARY_PATH
export LD_PRELOAD=${ENV_DIR}/lib/libstdc++.so.6
export WANDB_MODE=disabled

cd ${PROJECT_DIR}

CONFIG=${1:-configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py}
CHECKPOINT=${2:-./work_dirs/fastbev_m0_static_lane_gtaug_v1/latest.pth}
OUT_DIR=${3:-./work_dirs/fastbev_m0_static_lane_gtaug_v1/test}
GPUS=${4:-1}

mkdir -p "${OUT_DIR}"

if [ ${GPUS} -gt 1 ]; then
    python -m torch.distributed.launch \
        --nproc_per_node=${GPUS} \
        tools/test.py ${CONFIG} ${CHECKPOINT} \
        --launcher pytorch \
        --eval bbox \
        --out ${OUT_DIR}/results.pkl
else
    python tools/test.py ${CONFIG} ${CHECKPOINT} \
        --eval bbox \
        --out ${OUT_DIR}/results.pkl
fi

echo "Test finished. Results saved to: ${OUT_DIR}/results.pkl"
echo "Visualize static lane: bash run_dlc_vis_static.sh ${CONFIG} ${CHECKPOINT} ${OUT_DIR}/vis 20"
