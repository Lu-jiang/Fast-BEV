# -*- coding: utf-8 -*-
# =============================================================================
# Static-only + Focal+Dice conf 监督（150 epoch，可从 108 续训）
#
# 相对 fastbev_m0_r18_static_lane_ft.py：
#   - StaticLaneHead：use_conf_dice=True（Focal + Tversky，alpha=0.7 压 FP）
#   - pos_weight_conf=2（不再用 4/12，减轻全图抬高）
#   - total_epochs=150，val 每 6 epoch
#
# 启动（必须 FRESH=0 以保留 load_from）：
#   FRESH=0 bash run_dlc.sh \
#     configs/fastbev/exp/paper/fastbev_m0_r18_static_lane_conf_dice.py \
#     ./work_dirs/fastbev_m0_static_lane_conf_dice 8
#
# 断点续训：
#   FRESH=0 RESUME_FROM=./work_dirs/fastbev_m0_static_lane_conf_dice/latest.pth \
#     bash run_dlc.sh configs/fastbev/exp/paper/fastbev_m0_r18_static_lane_conf_dice.py \
#     ./work_dirs/fastbev_m0_static_lane_conf_dice 8
#
# 可视化：
#   python tools/vis_static_lane.py configs/fastbev/exp/paper/fastbev_m0_r18_static_lane_conf_dice.py \\
#     --checkpoint work_dirs/fastbev_m0_static_lane_conf_dice/epoch_150.pth \\
#     --out-dir output/vis_static_lane_conf_dice --conf-thresh 0.15
# =============================================================================

_base_ = ['./fastbev_m0_r18_static_lane.py']

work_dir = './work_dirs/fastbev_m0_static_lane_conf_dice'

# 从一阶段 36 epoch 起步（也可改为 ft 的 epoch_3.pth 若 val 更好）
load_from = './work_dirs/fastbev_m0_static_lane/epoch_36.pth'
resume_from = None

model = dict(
    train_static_only=True,
    static_head=dict(
        loss_weight_conf=3.0,
        loss_weight_type=0.8,
        loss_weight_offset=0.5,
        loss_weight_dir=0.5,
        # ── conf：Focal + Tversky（比纯 Dice 更压背景 FP）──
        use_conf_dice=True,
        use_tversky=True,
        tversky_alpha=0.7,
        tversky_beta=0.3,
        conf_focal_weight=1.0,
        conf_dice_weight=2.0,
        pos_weight_conf=2.0,
        pos_weight_type=2.0,
        focal_gamma=2.0,
        conf_prior=0.01,
    ),
)

optimizer = dict(
    lr=0.0002,
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1, decay_mult=1.0),
            'bbox_head': dict(lr_mult=0.0, decay_mult=0.0),
            'static_head': dict(lr_mult=4.0, decay_mult=1.0),
        }))

# 150 epoch × ~212 iter：poly 会缓慢收到 min_lr
lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=1e-6,
    power=1.0,
    min_lr=1e-6,
    by_epoch=False)

custom_hooks = [
    dict(
        type='FreezeDetForStaticHook',
        freeze_forever=True,
        freeze_backbone=False,
    ),
]

evaluation = dict(interval=6)
checkpoint_config = dict(interval=4)

total_epochs = 150
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)

# static-only：跳过 nuScenes 3D det mAP（否则会 Invalid box type: None）
data = dict(
    val=dict(evaluate_det=False),
    test=dict(evaluate_det=False),
)
