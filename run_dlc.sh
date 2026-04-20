#!/bin/bash
# DLC 训练启动脚本

set -e

CPFS_ROOT=/mnt/cpfs/lujiang
PROJECT_DIR=${CPFS_ROOT}/projects/Fast-BEV
ENV_DIR=${CPFS_ROOT}/envs/fastbev
CONDA_DIR=${CPFS_ROOT}/miniforge3

# ── 1. 环境变量清理 ──────────────────────────────────────────────
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
unset PYTHONPATH

# ── 2. 软链：修复 env 内部硬编码的旧路径 ────────────────────────
mkdir -p /mnt/data/x2robot_v2
ln -sf ${CPFS_ROOT} /mnt/data/x2robot_v2/lujiang

# ── 3. 初始化 conda ──────────────────────────────────────────────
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

# ── 4. 库路径（torch lib 必须在系统路径之前）────────────────────
export LD_LIBRARY_PATH=${ENV_DIR}/lib/python3.8/site-packages/torch/lib:${ENV_DIR}/lib:/usr/local/cuda-12.1/compat:$LD_LIBRARY_PATH
export LD_PRELOAD=${ENV_DIR}/lib/libstdc++.so.6

# ── 5. 训练相关环境变量 ──────────────────────────────────────────
export WANDB_MODE=disabled
export NCCL_BUFFSIZE=4194304
export NCCL_IB_QPS_PER_CONNECTION=4
export NCCL_NVLS_ENABLE=0

# ── 6. 训练 ─────────────────────────────────────────────────────
cd ${PROJECT_DIR}

CONFIG=${1:-configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py}
WORK_DIR=${2:-./work_dirs/fastbev_m0_r18}
GPUS=${3:-1}

if [ ${GPUS} -gt 1 ]; then
    python -m torch.distributed.launch \
        --nproc_per_node=${GPUS} \
        tools/train.py ${CONFIG} \
        --work-dir ${WORK_DIR} \
        --launcher pytorch
else
    python tools/train.py ${CONFIG} \
        --work-dir ${WORK_DIR}
fi
