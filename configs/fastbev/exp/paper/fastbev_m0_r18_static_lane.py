# -*- coding: utf-8 -*-
# =============================================================================
# Fast-BEV M0 + StaticLaneHead —— 量产静态车道（非对称 BEV + 0.5m 栅格）
#
# BEV：后25+前50 / 左右25 m，0.5m/格 → GT [100,150]，特征约 [75,50]
# 离线 GT：run_dlc.sh 自动 ensure；训练前勿手写 gt_bev_seg_dir
#
# 相对 v2（对称 mini）的改进（针对 conf 偏低、vis 需 0.02 才可见）：
#   - Focal conf + 高 pos_weight + conf bias 先验初始化
#   - 前 5 epoch 冻结 bbox_head，专训 static
#   - static_head 更高 lr_mult，det 更低 lr_mult
#   - 36 epoch，val 每 3 epoch（看 static_conf_iou_03）
#
# DLC（8 卡）：
#   bash /mnt/cpfs/lujiang/projects/Fast-BEV/run_dlc.sh \
#     configs/fastbev/exp/paper/fastbev_m0_r18_static_lane.py \
#     ./work_dirs/fastbev_m0_static_lane 8
#
# 可视化（训练后，阈值 0.15～0.25 应可见 Pred 线）：
#   python tools/vis_static_lane.py configs/fastbev/exp/paper/fastbev_m0_r18_static_lane.py \\
#     --checkpoint work_dirs/fastbev_m0_static_lane/epoch_36.pth \\
#     --out-dir outputs/vis_static_lane --conf-thresh 0.15
# =============================================================================

_base_ = ['./fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py']

# ── 非对称 BEV + 0.5m 分辨率 ──
bev_xbound = [-25.0, 50.0, 0.5]
bev_ybound = [-25.0, 25.0, 0.5]
point_cloud_range = [-25, -25, -5, 50, 25, 3]

model = dict(
    n_voxels=[[150, 100, 4]],
    voxel_size=[[0.5, 0.5, 1.5]],
    bbox_head=dict(
        anchor_generator=dict(
            ranges=[[-25, -25, -1.8, 50, 25, -1.8]],
        ),
    ),
    static_head=dict(
        type='StaticLaneHead',
        in_channels=192,
        feat_channels=128,
        num_convs=3,
        loss_weight_conf=2.0,
        loss_weight_type=1.0,
        loss_weight_offset=0.5,
        loss_weight_dir=0.5,
        pos_weight_conf=12.0,
        pos_weight_type=2.0,
        focal_gamma=2.0,
        conf_prior=0.03,
    ),
)

train_pipeline = [
    dict(type='MultiViewPipeline', sequential=True, n_images=6, n_times=4, transforms=[
        dict(type='LoadImageFromFile', file_client_args=dict(backend='disk'))]),
    dict(type='LoadAnnotations3D',
         with_bbox_3d=True, with_label_3d=True, with_bev_seg=True),
    dict(type='LoadPointsFromFile', dummy=True, coord_type='LIDAR', load_dim=5, use_dim=5),
    dict(type='RandomFlip3D', flip_2d=False, sync_2d=False,
         flip_ratio_bev_horizontal=0.5, flip_ratio_bev_vertical=0.5, update_img2lidar=True),
    dict(type='GlobalRotScaleTrans', rot_range=[-0.3925, 0.3925],
         scale_ratio_range=[0.95, 1.05], translation_std=[0.05, 0.05, 0.05],
         update_img2lidar=True),
    dict(type='RandomAugImageMultiViewImage', data_config={
        'src_size': (900, 1600),
        'input_size': (256, 704),
        'resize': (-0.06, 0.11),
        'crop': (-0.05, 0.05),
        'rot': (-5.4, 5.4),
        'flip': True,
        'test_input_size': (256, 704),
        'test_resize': 0.0,
        'test_rotate': 0.0,
        'test_flip': False,
        'pad': (0, 0, 0, 0),
        'pad_divisor': 32,
        'pad_color': (0, 0, 0),
    }),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='KittiSetOrigin', point_cloud_range=point_cloud_range),
    dict(type='NormalizeMultiviewImage',
         mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True),
    dict(type='DefaultFormatBundle3D', class_names=[
        'car', 'truck', 'trailer', 'bus', 'construction_vehicle', 'bicycle',
        'motorcycle', 'pedestrian', 'traffic_cone', 'barrier']),
    dict(type='Collect3D', keys=['img', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_bev_seg']),
]

test_pipeline = [
    dict(type='MultiViewPipeline', sequential=True, n_images=6, n_times=4, transforms=[
        dict(type='LoadImageFromFile', file_client_args=dict(backend='disk'))]),
    dict(type='LoadPointsFromFile', dummy=True, coord_type='LIDAR', load_dim=5, use_dim=5),
    dict(type='RandomAugImageMultiViewImage', data_config={
        'src_size': (900, 1600),
        'input_size': (256, 704),
        'resize': (-0.06, 0.11),
        'crop': (-0.05, 0.05),
        'rot': (-5.4, 5.4),
        'flip': True,
        'test_input_size': (256, 704),
        'test_resize': 0.0,
        'test_rotate': 0.0,
        'test_flip': False,
        'pad': (0, 0, 0, 0),
        'pad_divisor': 32,
        'pad_color': (0, 0, 0),
    }, is_train=False),
    dict(type='KittiSetOrigin', point_cloud_range=point_cloud_range),
    dict(type='NormalizeMultiviewImage',
         mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True),
    dict(type='DefaultFormatBundle3D', class_names=[
        'car', 'truck', 'trailer', 'bus', 'construction_vehicle', 'bicycle',
        'motorcycle', 'pedestrian', 'traffic_cone', 'barrier'],
         with_label=False),
    dict(type='Collect3D', keys=['img']),
]

_data_ds = dict(
    bev_xbound=bev_xbound,
    bev_ybound=bev_ybound,
    enable_legacy_seg_gt=False,
    with_box2d=False,
    cache_gt_bev_seg=True,
    gt_bev_seg_cache_max=4096,
)

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=8,
    train=dict(
        pipeline=train_pipeline,
        dataset=dict(**_data_ds),
    ),
    val=dict(
        samples_per_gpu=1,
        pipeline=test_pipeline,
        **_data_ds,
    ),
    test=dict(
        samples_per_gpu=1,
        pipeline=test_pipeline,
        **_data_ds,
    ),
)

# static 分支更大步长；det 略降，避免压制 conf
optimizer = dict(
    lr=0.0008,
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1, decay_mult=1.0),
            'bbox_head': dict(lr_mult=0.25, decay_mult=1.0),
            'static_head': dict(lr_mult=2.0, decay_mult=1.0),
        }))

# 前 5 epoch 冻结 bbox_head，减轻 det loss 压制 static conf（见 freeze_det_for_static_hook.py）
custom_hooks = [
    dict(type='FreezeDetForStaticHook', freeze_epochs=5),
]

evaluation = dict(interval=3)

cudnn_benchmark = True

work_dir = './work_dirs/fastbev_m0_static_lane'

load_from = None
resume_from = None

total_epochs = 36
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
