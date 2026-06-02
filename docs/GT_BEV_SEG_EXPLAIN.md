# gt_bev_seg 字段说明（新手必读）

> 训练时各通道如何被 loss 使用（BCE/Focal/Tversky/L1、三阶段 config）：见 [STATIC_LANE_LOSS_GUIDE.md](./STATIC_LANE_LOSS_GUIDE.md)

## 1. 这个字段原来是什么？

在 Fast-BEV / M2BEV 原始代码里，`gt_bev_seg` 是给 **BEV 语义分割 Head（seg_head）** 用的，和 BEVFormer / LSS 那类「BEV 像素级分割」思路类似。

### 原始格式（改造前）

```
shape: [200, 200, 2]
通道 0: road   — 可行驶区域 mask（drivable_area 多边形 fillPoly）
通道 1: lane   — 车道线 mask（road_divider + lane_divider 画线合并）
```

### 原始训练方式

```
config 里 seg_head=dict(type='FCNHead', ...)   # mmseg 分割头
FastBEV.forward_train:
    x_bev = self.seg_head(feature_bev)         # 输出 [B, 2, H, W] logits
    gt_bev = gt_bev_seg[0][None, ...].long()   # 取 2 通道 GT
    loss_seg = self.seg_head.losses(x_bev, gt_bev)  # 交叉熵 / Dice
```

### 原始评估方式

```
evaluate_bev(): 分别算 road IoU、lane IoU（mmseg eval_metrics）
可视化: map2lssmap(road, lane) → 橙色路面 + 绿色车道线
```

---

## 2. 【严重】legacy `cv2.polylines` 会把 7 通道 GT 打成全 0

`_get_map_by_sample_token` 里**未 return 的** `cv2.polylines` / `fillPoly`（旧 2 通道 mask）在折线坐标越出 `[0,200)` 时，会**内存写越界**，破坏紧邻的 `lane_conf` 数组，导致：

- 在线 GT `conf/type` **全 0**
- 可视化：GT 全黑、conf 伪彩整块蓝
- 训练：`loss_static_lane_conf` 仍可下降（几乎全是负样本），**但 static 分支学不到真线**

**修复（已默认）**：`NuScenesMultiView_Map_Dataset2(enable_legacy_seg_gt=False)`，跳过 legacy OpenCV 画线，只保留 `_paint_lane_geom_targets`。

**若你曾在修复前训过 static**：请用新代码 **重新生成 GT 并重训**（换新 `work_dir`）。

---

## 3. 死代码 vs 有效代码（StaticLaneHead 训练）

当前 `seg_head=None` 时，`_get_map_by_sample_token` 里仍会算一堆 **legacy mask**，但 **不进入 return**。

| 类型 | 包括 |
|------|------|
| **死代码**（可删或加开关） | `fillPoly` road、`cv2.polylines`、`lane_thickness`、`coord_transform` 整数线、`evaluate_bev`、`eval_seg` |
| **有效** | `coord_transform_float` → `_paint_lane_geom_targets` → `concat` 7 通道 |

完整表格见文件头注释：`mmdet3d/datasets/nuscenes_monocular_dataset_map_2.py`。

---

## 4. 七个通道与 dir_sin/dir_cos（详解见代码注释）

更完整的**数值例子**（p0→p1、offset、θ 与 sin/cos 对比）写在：

- `mmdet3d/datasets/nuscenes_monocular_dataset_map_2.py` → `_paint_lane_geom_targets` 函数 docstring
- `mmdet3d/models/dense_heads/static_lane_head.py` → `loss()` 里 loss_dir 一段

---

## 5. 我们现在改成什么了？

当前 config 里 `seg_head=None`，不再走旧分割头；  
`gt_bev_seg` **复用了同一个字段名**，但内容改为给 **StaticLaneHead** 用的 7 通道几何监督。

### 新格式（当前）

```
shape: [200, 200, 7]
ch0     : lane_conf        车道线存在性（0/1）
ch1     : lane_divider     车道分隔线类型
ch2     : road_divider     道路边界线类型
ch3-4   : offset_x, offset_y  网格内亚像素偏移（单位：格）
ch5-6   : dir_sin, dir_cos    车道方向单位向量
```

### 新训练方式

```
config 里 static_head=dict(type='StaticLaneHead', ...)
FastBEV.forward_train:
    pred_static = self.static_head(feature_bev)   # 四分支输出
    loss_static = self.static_head.loss(pred_static, gt_bev_seg)
    → loss_static_lane_conf / type / offset / dir
```

---

## 6. 和 BEVFormer 式分割的对比

| 维度 | 旧 seg_head（2 通道 mask） | 新 StaticLaneHead（7 通道） |
|------|---------------------------|----------------------------|
| 输出 | 每格属于 road/lane 的类别 | conf + 线型 + 偏移 + 方向 |
| Head | mmseg FCNHead，简单 | 自定义四分支，偏量产文档设计 |
| 后处理 | 阈值 → mask | 阈值 + offset/dir → 可直接拼矢量（后处理模块做） |
| 线型 | lane 两类合并，无属性 | lane_divider / road_divider 分开 |
| 几何精度 | 0.5m 栅格边界 | offset 可亚像素细化 |
| 训练难度 | 低，易收敛 | 稍高，多 loss 要平衡 |
| 规控可用性 | 需额外矢量化 | 更接近规控输入 |
| 数据来源 | 同样是 nuScenes HD Map 在线投影 | 同样是 nuScenes HD Map 在线投影 |

**共同点**：都不是 nuScenes 原生逐帧标注，都是 **map 几何弱监督**（和 MapTR 数据来源类似，但监督形式不同）。

---

## 7. 为什么还叫 gt_bev_seg / bev_seg_gt？

- 历史命名：整个 Fast-BEV 工程里 pipeline 字段固定叫 `gt_bev_seg`
- 改字段名要动 pipeline、Collect3D、forward_train 多处，所以 **只改内容、不改名字**
- 局部变量 `bev_seg_gt` 也是历史习惯，实际 return 的已是 7 通道

---

## 8. 在线计算的调用链（训练时每个 sample）

```
DataLoader 取样本 idx
  └─ NuScenesMultiView_Map_Dataset2.__getitem__(idx)
       └─ prepare_train_data(idx)          # 父类 custom_3d.py
            └─ get_data_info(index)        # 本类重写，在这里生成 GT
                 └─ _get_map_by_sample_token(sample_token)
                      ├─ 读 ego pose
                      ├─ 查 nuScenes map API
                      ├─ 投影 lane_divider / road_divider
                      └─ 返回 [200,200,7]
            └─ pipeline(...)               # 图像增强、LoadAnnotations3D 等
                 └─ _load_bev_seg()       # ann_info → results['gt_bev_seg']
                 └─ DefaultFormatBundle3D # numpy → Tensor
                 └─ Collect3D             # 打包进 batch
  └─ FastBEV.forward_train(..., gt_bev_seg=...)
       └─ StaticLaneHead.loss(...)
```

**注意**：每个 sample 都会在线算一次 map GT，所以 `data_time` 偏大（你日志里 ~2s 正常）。

---

## 9. 数据增强与 GT 同步（已修复）

训练 pipeline 顺序：

```
LoadAnnotations3D(with_bev_seg)  → 载入 gt_bev_seg
RandomFlip3D                     → 翻转 BEV / 外参，并同步翻转 gt_bev_seg
GlobalRotScaleTrans              → 旋转缩放平移，并同步变换 gt_bev_seg
RandomAugImageMultiViewImage     → 仅改图像与外参投影（GT 在 3D BEV 系，无需再改）
```

实现文件：`mmdet3d/datasets/pipelines/bev_static_map_transform.py`  
挂钩：`RandomFlip3D` / `GlobalRotScaleTrans` 的 `__call__` 末尾自动调用。

若关闭 BEV flip（`flip_ratio_bev_*=0`）或 `rot_range=[0,0]`，同步逻辑会退化为 no-op。

---

## 10. 测试与可视化静态结果

**完整命令、参数、排错见：[STATIC_LANE_SCRIPTS.md](./STATIC_LANE_SCRIPTS.md)**

简要：

- 开发机看图：`bash run_vis_static_local.sh`（图写到 `./output/vis_static_lane`）
- DLC 训练：`bash run_dlc.sh`；评估：`bash run_dlc_test.sh`；test+图：`bash run_dlc_vis_static.sh`
- 勿把可视化输出写到 DLC root 创建的 `work_dirs/` 子目录（开发机会 `PermissionError`）

---

## 11. 重训（GT 同步修复后）

```bash
# DLC / 本地默认：新目录 + 不 resume 旧 checkpoint
bash run_dlc.sh

# 等价命令
python tools/train.py \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py \
  --work-dir ./work_dirs/fastbev_m0_static_lane_gtaug_v1 \
  --fresh

# TensorBoard（从 iter 0 看四条 static loss + train/loss）
tensorboard --logdir=./work_dirs/fastbev_m0_static_lane_gtaug_v1
```

- `work_dir` 已在 config 与 `run_dlc.sh` 中设为 `fastbev_m0_static_lane_gtaug_v1`
- `--fresh`：仅加载 backbone `init_cfg` 的 ResNet18，不 `resume_from` / `load_from` 整模
- 勿把新 log 指到旧 `work_dirs/fastbev_m0_r18`

---

## 12. 兼容性提醒

- 当前 `evaluate_bev()` 仍假设 GT 是 `[road, lane]` 两通道；若 `seg_head=None` 则不会走这条评估
- 若将来同时开 `seg_head` 和 `static_head`，需要把 GT 拆成两个字段，或恢复 2 通道 + 另存 7 通道
