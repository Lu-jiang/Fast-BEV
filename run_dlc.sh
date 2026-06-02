#!/bin/bash
# =============================================================================
# Fast-BEV + 静态车道线 训练启动脚本（训练流程第 1 步）
#
# 完整训练链路：
#   1. run_dlc.sh          ← 当前文件：环境初始化 + 启动 train.py
#   2. tools/train.py      解析 config、构建 model/dataset、调用 train_model
#   3. config              定义 dataset / pipeline / static_head
#   4. Dataset             nuScenes map → 7 通道 gt_bev_seg
#   5. Pipeline            加载图像 + gt_bev_seg → DataLoader batch
#   6. FastBEV             图像 → BEV 特征 → static_head + det_head
#   7. StaticLaneHead      四分支预测 + loss_static_lane_*
#
# 用法：
#   bash run_dlc.sh [CONFIG] [WORK_DIR] [GPUS]
#
# 默认：非对称 BEV static_lane（见 fastbev_m0_r18_static_lane.py）
#   work_dir = ./work_dirs/fastbev_m0_static_lane
#   --fresh    不 resume / 不 load_from 整模，仅 ResNet18 init_cfg
#
# 例：
#   bash run_dlc.sh
#   bash run_dlc.sh configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py \
#       ./work_dirs/fastbev_m0_static_lane_gtaug_v1 8
#
# 若需从某 checkpoint 继续（不推荐用于本次 GT 修复重训）：
#   FRESH=0 bash run_dlc.sh CONFIG WORK_DIR GPUS
#   或手动：python tools/train.py CONFIG --work-dir DIR --resume-from path/to/latest.pth
# =============================================================================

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

# ── 6. 预训练权重（避免容器内访问 download.pytorch.org 卡死）────
cd ${PROJECT_DIR}
RESNET18_CKPT=${PROJECT_DIR}/pretrained_models/resnet18-f37072fd.pth
TORCH_HUB_CKPT=${CPFS_ROOT}/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth
mkdir -p ${PROJECT_DIR}/pretrained_models
if [ ! -f "${RESNET18_CKPT}" ] && [ -f "${TORCH_HUB_CKPT}" ]; then
    ln -sf "${TORCH_HUB_CKPT}" "${RESNET18_CKPT}"
fi
if [ ! -f "${RESNET18_CKPT}" ]; then
    echo "[ERROR] Missing backbone checkpoint: ${RESNET18_CKPT}"
    echo "        DLC 容器通常无法访问外网，请先在有网络的机器执行:"
    echo "        bash scripts/download_resnet18_pretrained.sh"
    echo "        或手动下载到 pretrained_models/resnet18-f37072fd.pth"
    exit 1
fi
export TORCH_HOME=${CPFS_ROOT}/.cache/torch

# ── 7. 训练 ─────────────────────────────────────────────────────
CONFIG=${1:-configs/fastbev/exp/paper/fastbev_m0_r18_static_lane.py}
# 默认：非对称 BEV static lane（后25+前50 / 左右25 / 0.5m）
WORK_DIR=${2:-./work_dirs/fastbev_m0_static_lane}
# 未指定时尽量用满当前节点 GPU（DLC GU7X 常见为 4 卡）
if [ -n "${3}" ]; then
    GPUS=${3}
else
    GPUS=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 1)
    [ "${GPUS}" -lt 1 ] && GPUS=1
fi
echo "[INFO] Training with GPUS=${GPUS}"
# FRESH=1（默认）：全新训练，不 resume 旧权重
FRESH=${FRESH:-1}

TRAIN_ARGS="--work-dir ${WORK_DIR}"

# 若设置了 RESUME_FROM，则自动恢复并关闭 --fresh（勿在此写死路径，否则第二个任务会误 resume）
# 用法：
#   RESUME_FROM=./work_dirs/.../epoch_5.pth bash run_dlc.sh CONFIG WORK_DIR 8
RESUME_FROM=${RESUME_FROM:-""}
if [ -n "${RESUME_FROM}" ]; then
    if [ ! -f "${RESUME_FROM}" ]; then
        echo "[ERROR] RESUME_FROM not found: ${RESUME_FROM}"
        exit 1
    fi
    TRAIN_ARGS="${TRAIN_ARGS} --resume-from ${RESUME_FROM}"
    FRESH=0
    echo "[INFO] Resume train: work_dir=${WORK_DIR}, resume-from=${RESUME_FROM}"
fi

if [ "${FRESH}" = "1" ]; then
    TRAIN_ARGS="${TRAIN_ARGS} --fresh --cfg-options resume_from=None load_from=None"
    echo "[INFO] Fresh train: work_dir=${WORK_DIR}, no resume/load_from"
else
    echo "[WARN] FRESH=0: may resume if config resume_from is set"
fi

# ── 离线 gt_bev_seg：按 config 的 BEV 范围自动命名目录，缺失则预生成 ──
# 勿用 eval "$(ensure --shell-export)"：stdout 含 tqdm/[PRECOMPUTE] 括号，bash 会 syntax error
echo "[INFO] Ensure offline gt_bev_seg cache (per-config BEV bounds) ..."
python tools/gt_bev_seg_cache.py ensure --config "${CONFIG}" \
    --project-dir "${PROJECT_DIR}" || {
    echo "[ERROR] gt_bev_seg precompute failed (check ann_file / data/nuscenes pkl paths)"
    exit 1
}
GT_BEV_SEG_DIR_REL="$(python tools/gt_bev_seg_cache.py print-dir --config "${CONFIG}" \
    --project-dir "${PROJECT_DIR}")"
export GT_BEV_SEG_DIR_REL
if [ -n "${GT_BEV_SEG_DIR_REL}" ]; then
    TRAIN_ARGS="${TRAIN_ARGS} --cfg-options \
data.train.dataset.gt_bev_seg_dir=${GT_BEV_SEG_DIR_REL} \
data.val.gt_bev_seg_dir=${GT_BEV_SEG_DIR_REL} \
data.test.gt_bev_seg_dir=${GT_BEV_SEG_DIR_REL}"
    echo "[INFO] Using gt_bev_seg_dir=${GT_BEV_SEG_DIR_REL} (under data_root)"
fi

# 启动前 GT 自检（独立脚本，避免 heredoc 里 getattr(...) 被 bash 误解析）
echo "[INFO] GT preflight check (5 samples) ..."
python tools/gt_preflight_check.py \
    --config "${CONFIG}" \
    --gt-bev-seg-dir "${GT_BEV_SEG_DIR_REL:-}" \
    || true

if [ ${GPUS} -gt 1 ]; then
    python -m torch.distributed.launch \
        --nproc_per_node=${GPUS} \
        tools/train.py ${CONFIG} \
        ${TRAIN_ARGS} \
        --launcher pytorch
else
    python tools/train.py ${CONFIG} ${TRAIN_ARGS}
fi

echo "[INFO] TensorBoard: tensorboard --logdir=${WORK_DIR}"
