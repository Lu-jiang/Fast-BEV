# -*- coding: utf-8 -*-
# =============================================================================
# Static-only 二阶段微调（在 fastbev_m0_r18_static_lane epoch_36 之上）
#
# 相对一阶段（fastbev_m0_r18_static_lane.py）：
#   - load_from epoch_36，新 work_dir，避免覆盖一阶段权重
#   - train_static_only=True：不算 det loss，梯度只来自 static
#   - FreezeDetForStaticHook(freeze_forever=True)：bbox_head 全程冻结
#   - conf：更高 loss_weight、更低 pos_weight、更低 conf_prior（抑制全图抬高）
#
# load_from vs resume_from：
#   - load_from：只加载模型权重，optimizer/epoch 从 0 开始（本 config 用这个）
#   - resume_from：接续同一 work_dir 的训练状态（断点续训 ft 时用 RESUME_FROM）
#
# DLC / 本地（必须 FRESH=0，否则 run_dlc 会 --cfg-options load_from=None）：
#   FRESH=0 bash run_dlc.sh \
#     configs/fastbev/exp/paper/fastbev_m0_r18_static_lane_ft.py \
#     ./work_dirs/fastbev_m0_static_lane_ft 8
#
# 断点续训：
#   FRESH=0 RESUME_FROM=./work_dirs/fastbev_m0_static_lane_ft/latest.pth \
#     bash run_dlc.sh configs/fastbev/exp/paper/fastbev_m0_r18_static_lane_ft.py \
#     ./work_dirs/fastbev_m0_static_lane_ft 8
#
# 可视化：
#   python tools/vis_static_lane.py configs/fastbev/exp/paper/fastbev_m0_r18_static_lane_ft.py \\
#     --checkpoint work_dirs/fastbev_m0_static_lane_ft/epoch_36.pth \\
#     --out-dir output/vis_static_lane_ft --conf-thresh 0.15
# =============================================================================

# 继承 BEV 范围、pipeline、数据、一阶段 model 主体等
_base_ = ['./fastbev_m0_r18_static_lane.py']

# 与一阶段分目录，避免 epoch_*.pth 互相覆盖
work_dir = './work_dirs/fastbev_m0_static_lane_ft'

# 仅加载权重，不恢复 optimizer / 训练进度（新 run，lr schedule 从 config 重来）
load_from = './work_dirs/fastbev_m0_static_lane/epoch_36.pth'
resume_from = None

model = dict(
    # FastBEV.forward_train 内跳过 bbox_head.loss（见 mmdet3d/models/detectors/fastbev.py）
    train_static_only=True,
    static_head=dict(
        # conf 分支权重加大，让优化器更关注存在性/稀疏性
        loss_weight_conf=5.0,
        loss_weight_type=0.8,
        loss_weight_offset=0.5,
        loss_weight_dir=0.5,
        # 一阶段 pos_weight=12 易全图 ~0.28；二阶段压低正样本权重，减轻「全图抬高」
        pos_weight_conf=4.0,
        pos_weight_type=2.0,
        focal_gamma=2.0,
        # conf 头 bias 先验：略低于一阶段 0.03，减少初始全图偏高概率
        conf_prior=0.01,
    ),
)

# 二阶段：更小 base lr，static 仍用大 mult；det 已冻结且不算 loss
optimizer = dict(
    lr=0.0002,
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1, decay_mult=1.0),
            # 与 hook 双保险：即使 requires_grad 被误开，lr 也为 0
            'bbox_head': dict(lr_mult=0.0, decay_mult=0.0),
            # static_head 有效 lr ≈ 0.0002 * 4 = 8e-4
            'static_head': dict(lr_mult=4.0, decay_mult=1.0),
        }))

# 重新走 poly（勿沿用一阶段末期的近零 lr）；by_epoch=False 表示按 iter 衰减
lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=1e-6,
    power=1.0,
    min_lr=1e-6,
    by_epoch=False)

# 全程冻结检测头参数；backbone 仍训练以适配 static loss
custom_hooks = [
    dict(
        type='FreezeDetForStaticHook',
        freeze_forever=True,
        freeze_backbone=False,
    ),
]

evaluation = dict(interval=3)
total_epochs = 36
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)

data = dict(
    val=dict(evaluate_det=False),
    test=dict(evaluate_det=False),
)
