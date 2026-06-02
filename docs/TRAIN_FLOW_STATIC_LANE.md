# Fast-BEV 静态车道线训练流程说明

按执行顺序梳理各文件职责，便于排查问题。

> **脚本怎么跑（训练 / test / 可视化命令）**：见 [STATIC_LANE_SCRIPTS.md](./STATIC_LANE_SCRIPTS.md)  
> **损失函数（CE/BCE/Focal/Dice/Tversky、三阶段演进）**：见 [STATIC_LANE_LOSS_GUIDE.md](./STATIC_LANE_LOSS_GUIDE.md)

## 1. 启动脚本

| 文件 | 步骤 | 说明 |
|------|------|------|
| `run_dlc.sh` | 1 | 初始化 conda/环境变量，检查 `pretrained_models/resnet18-f37072fd.pth`，调用 `tools/train.py` |

## 2. 训练入口

| 文件 | 步骤 | 说明 |
|------|------|------|
| `tools/train.py` | 2 | 读 config → `build_model()` → `build_dataset()` → `train_model()` |

## 3. 配置文件

| 文件 | 步骤 | 说明 |
|------|------|------|
| `configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py` | 3 | 定义 `static_head`、`dataset_type`、`train_pipeline`、`gt_bev_seg` 收集 |

## 4. 数据集（GT 生成）

| 文件 | 步骤 | 说明 |
|------|------|------|
| `mmdet3d/datasets/nuscenes_monocular_dataset_map_2.py` | 4 | nuScenes map 矢量线 → 7 通道 `gt_bev_seg` [200,200,7] |

**7 通道含义：**

- ch0: lane_conf（存在性）
- ch1: lane_divider
- ch2: road_divider
- ch3-4: offset_x, offset_y
- ch5-6: dir_sin, dir_cos

## 5. 数据 Pipeline

| 文件 | 步骤 | 说明 |
|------|------|------|
| `mmdet3d/datasets/pipelines/loading.py` | 5-A | `LoadAnnotations3D(with_bev_seg=True)` → `_load_bev_seg()` |
| `mmdet3d/datasets/pipelines/formating.py` | 5-B | `gt_bev_seg` 转 Tensor + DataContainer |
| config `Collect3D` | 5-C | 打包 `gt_bev_seg` 进 batch |

## 6. 模型前向与 Loss

| 文件 | 步骤 | 说明 |
|------|------|------|
| `mmdet3d/models/detectors/fastbev.py` | 8 | `extract_feat()` → BEV 特征 → `static_head` + `bbox_head` |
| `mmdet3d/models/dense_heads/static_lane_head.py` | 9 | 四分支预测 + `loss_static_lane_*` |

## 7. 正常训练日志关键字

```
loss_static_lane_conf
loss_static_lane_type
loss_static_lane_offset
loss_static_lane_dir
positive_bag_loss    # 3D 检测分支
```

## 8. 测试与可视化

详见 [STATIC_LANE_SCRIPTS.md §4–§5](./STATIC_LANE_SCRIPTS.md)。

```bash
# DLC 指标
bash run_dlc_test.sh [CONFIG] [CHECKPOINT] [OUT_DIR] [GPUS]

# 开发机快速看图
bash run_vis_static_local.sh
```

静态评估指标：`static_conf_iou`, `static_lane_divider_iou`, `static_road_divider_iou`, `static_offset_l1`, `static_dir_cos`
