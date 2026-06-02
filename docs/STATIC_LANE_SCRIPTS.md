# 静态车道线：训练 / 测试 / 可视化脚本使用指南

本文说明本仓库 **StaticLaneHead** 相关 shell 与 Python 工具的用法。  
默认实验 config：

`configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py`

更细的 GT 含义、数据流、死代码说明见：

- [GT_BEV_SEG_EXPLAIN.md](./GT_BEV_SEG_EXPLAIN.md) — 7 通道 GT、已知 bug、重训注意
- [TRAIN_FLOW_STATIC_LANE.md](./TRAIN_FLOW_STATIC_LANE.md) — 训练链路各文件职责
- [STATIC_LANE_LOSS_GUIDE.md](./STATIC_LANE_LOSS_GUIDE.md) — loss 原理、公式、一阶段/FT/conf_dice 对比

---

## 1. 脚本一览

| 脚本 | 运行环境 | 作用 |
|------|----------|------|
| **`run_dlc.sh`** | DLC / 多卡训练机 | 训练：环境 + `tools/train.py`，默认 `--fresh` |
| **`run_dlc_test.sh`** | DLC | 全量 test：3D mAP + static 指标 + `results.pkl` |
| **`run_dlc_vis_static.sh`** | DLC | test + 静态可视化（输出在 `work_dirs` 下） |
| **`run_vis_static_local.sh`** | **开发机** | 快速推理 + 可视化（输出到 `./output/`，见下） |
| **`tools/train.py`** | 任意 | 训练入口（可被 shell 或直接调用） |
| **`tools/test.py`** | 任意 | 测试入口 |
| **`tools/vis_static_lane.py`** | 任意 | GT vs Pred 拼图（不依赖旧 `show()`） |

---

## 2. 开发机 vs DLC

| 项目 | 开发机（DSW 等） | DLC 训练平台 |
|------|------------------|--------------|
| 训练 | 可手动 `python tools/train.py`（单卡） | `bash run_dlc.sh` |
| 测试 + 指标 | 可选 `MODE=full` 本地跑 | `bash run_dlc_test.sh` |
| **可视化** | **`bash run_vis_static_local.sh`**（推荐） | `bash run_dlc_vis_static.sh` |
| 权重目录 | 常只读 `work_dirs/*.pth`（root 创建） | 可写 `work_dirs/` |
| 图片输出 | 写到 **`./output/vis_static_lane`** 或自定义路径 | 写到 `work_dirs/.../vis_static` |

**权限**：DLC 以 root 写入的 `work_dirs/` 在开发机上往往**不能新建子目录**（`PermissionError`）。  
读 checkpoint 没问题；**图请写到 `output/` / `outputs/` / `/tmp`**，不要写到 `work_dirs/vis_quick`。

---

## 3. 训练

### 3.0 离线 GT 缓存（`run_dlc.sh` 自动处理）

`bash run_dlc.sh` 在训练前会：

1. 读取当前 **CONFIG** 里的 `bev_xbound` / `bev_ybound`（未写则默认对称 ±50m）
2. 生成对应缓存子目录名，例如：  
   `data/nuscenes/gt_bev_seg_xn25_p50_r0p5_yn25_p25_r0p5/`  
   **不同 BEV 参数的 config 不会共用同一份缓存**
3. 若 `meta.json` + 全部 `{sample_token}.npz` 已存在 → 跳过  
4. 否则自动跑 `tools/precompute_gt_bev_seg.py` 逻辑生成

手动查看某 config 的缓存目录名：

```bash
python tools/gt_bev_seg_cache.py print-dir --config configs/fastbev/exp/paper/fastbev_m0_r18_static_lane.py
```

### 3.1 DLC 一键（推荐）

```bash
cd /mnt/cpfs/lujiang/projects/Fast-BEV   # 或你的项目根

# 默认：config + work_dir=fastbev_m0_static_lane_gtaug_v1 + 单卡 + --fresh
bash run_dlc.sh

# 指定 config / work_dir / GPU 数
bash run_dlc.sh \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py \
  ./work_dirs/fastbev_m0_static_lane_gtaug_v2 \
  8
```

环境变量：

| 变量 | 默认 | 含义 |
|------|------|------|
| `FRESH` | `1` | 全新训练：不 `resume` / 不 `load_from` 整模，仅 backbone ImageNet |
| `FRESH=0` | — | 可能从 config 里的 `resume_from` 继续（旧实验慎用） |
| `RESUME_FROM` | 未设置 | 设了则 `--resume-from` 并自动 `FRESH=0`（**不要写死在脚本里**） |

依赖：`pretrained_models/resnet18-f37072fd.pth`（脚本会检查；DLC 无外网需提前放好）。

### 3.2 直接调用 train.py

```bash
python tools/train.py \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py \
  --work-dir ./work_dirs/fastbev_m0_static_lane_gtaug_v1 \
  --fresh
```

### 3.3 TensorBoard

```bash
tensorboard --logdir=./work_dirs/fastbev_m0_static_lane_gtaug_v1
# conf_dice / 长训：
tensorboard --logdir=./work_dirs/fastbev_m0_static_lane_conf_dice
```

关注：`loss_static_lane_conf` / `type` / `offset` / `dir`，以及总 `loss`。

### 3.4 第二个 DLC 任务为何 loss 在 ~8500 跳一下？

若任务 1 训到 epoch 5 保存了 `epoch_5.pth`，任务 2 只执行 `bash run_dlc.sh` 且脚本里**误写死** `RESUME_FROM=epoch_5.pth`，则：

- TensorBoard 的 step 会从 **~8450（5×1690）** 接着画，在 **8500 附近出现台阶**；
- 这不是「同一轮训练自然震荡」，而是 **新任务从旧 checkpoint 续训** 的起点。

**在 DLC 网页上不用进容器**，看任务 2 的**标准输出日志**即可：

| 日志关键字 | 含义 |
|------------|------|
| `[INFO] Resume train: ... epoch_5.pth` | 确认是续训，台阶正常 |
| `[INFO] Fresh train: ...` | 从头训，不应再出现 8500 台阶（除非你自己 resume） |
| `[GT_CHECK] enable_legacy_seg_gt=False mean_pos=几百` | GT 正常 |
| `[GT_CHECK][ERROR] Too many empty GT` | GT 仍异常，static 学不到 |

启动脚本已改为：默认 **不** resume；仅当环境变量 `RESUME_FROM=...` 时才续训。启动时会自动打 `[GT_CHECK]`。

### 3.5 重训前必读

1. **GT 与 BEV 增强已同步**（`bev_static_map_transform.py`），旧 log 勿混用目录。  
2. **`enable_legacy_seg_gt=False`（默认）**：必须关闭 legacy `cv2.polylines`，否则 7 通道 GT 可能全 0（见 [GT_BEV_SEG_EXPLAIN.md §2](./GT_BEV_SEG_EXPLAIN.md)）。  
3. 在 **polylines 修复之后** 训过的 `gtaug_v1` 若未更新代码，static 分支可能一直在空 GT 上训，需 **换新 `work_dir` 重训**。

---

## 4. 测试（指标）

### 4.1 DLC

```bash
bash run_dlc_test.sh \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py \
  ./work_dirs/fastbev_m0_static_lane_gtaug_v1/latest.pth \
  ./work_dirs/fastbev_m0_static_lane_gtaug_v1/test \
  1
```

输出：`${OUT_DIR}/results.pkl`，终端打印 3D mAP 与 static 指标（`static_conf_iou` 等）。

### 4.2 开发机

```bash
python tools/test.py \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py \
  ./work_dirs/fastbev_m0_static_lane_gtaug_v1/latest.pth \
  --out ./output/test_results/results.pkl \
  --eval bbox
```

---

## 5. 可视化（开发机推荐）

### 5.1 一键脚本

```bash
cd /mnt/data/x2robot_v2/lujiang/projects/Fast-BEV
conda activate fastbev   # 按本机环境

# 默认：latest.pth，10 帧，输出 ./output/vis_static_lane
bash run_vis_static_local.sh

# 自定义
bash run_vis_static_local.sh \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py \
  ./work_dirs/fastbev_m0_static_lane_gtaug_v1/epoch_1.pth \
  ./output/vis_static_lane \
  20
```

| 环境变量 | 默认 | 含义 |
|----------|------|------|
| `MODE` | `vis` | `vis`：只推理 + 画图（快） |
| `MODE=full` | — | 先 `tools/test.py` 再画图（含指标 + pkl） |

```bash
MODE=full bash run_vis_static_local.sh CONFIG CKPT ./output/vis_static_lane 20
```

### 5.2 直接调用 vis_static_lane.py

```bash
# 从 checkpoint 推理若干帧（最常用）
python tools/vis_static_lane.py \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py \
  --checkpoint ./work_dirs/fastbev_m0_static_lane_gtaug_v1/latest.pth \
  --out-dir ./output/vis_static_lane \
  --num-samples 10

# 已有 test 的 pkl
python tools/vis_static_lane.py CONFIG \
  --pkl ./output/test_results/results.pkl \
  --out-dir ./output/vis_static_lane \
  --num-samples 20

# 早期模型预测很稀疏时可降低阈值
python tools/vis_static_lane.py CONFIG --checkpoint CKPT \
  --out-dir ./output/vis_static_lane --num-samples 10 --conf-thresh 0.3
```

| 参数 | 默认 | 含义 |
|------|------|------|
| `--checkpoint` | — | 权重路径（与 `--pkl` 二选一） |
| `--pkl` | — | `tools/test.py` 生成的 results |
| `--out-dir` | `outputs/vis_static_lane` | 输出目录（shell 脚本常传 `./output/...`） |
| `--num-samples` | `20` | 可视化帧数 |
| `--start-idx` | `0` | val/test 集起始下标 |
| `--conf-thresh` | `0.5` | conf / type 上色阈值 |

### 5.3 DLC 上 test + 可视化

```bash
bash run_dlc_vis_static.sh CONFIG CKPT OUT_DIR NUM_SAMPLES
```

### 5.4 输出文件说明

每个样本一个目录，例如 `00000_3e8750f3/`：

| 文件 | 内容 |
|------|------|
| **`bev_compare.png`** | 2×2 总览：左上 GT conf，右上 Pred conf，下排 type |
| `conf_gt.png` / `conf_pred.png` | 黑底 + 线状 conf（青/黄 = 正样本） |
| `type_gt.png` / `type_pred.png` | 绿 = lane_divider，蓝 = road_divider（仅在 conf>阈值处） |
| `conf_gt_dir.png` / `conf_pred_dir.png` | conf + 方向箭头 |

图例（角标）：`conf>0.5 pos=526` 表示该图 conf 正样本格数；**满屏 200×200 只有几百格有线是正常的**。

**不要**用 `tools/test.py --vis` + 数据集旧 `show()`：会把 7 通道 ch0/ch1 误当 road/lane。

---

## 6. 常见问题

### Q1：`PermissionError: work_dirs/vis_quick`

`work_dirs` 属主为 root → 改 `--out-dir ./output/vis_static_lane` 或用 `run_vis_static_local.sh`。

### Q2：图全是纯色 / GT 全黑

- 旧版 JET 伪彩 + GT 全 0 → 整块蓝；Pred type 未掩码 → 整块绿。  
- 确认已拉取 **polylines 修复** 后代码；本地可测：

```bash
python -c "
from mmcv import Config
from mmdet3d.datasets import build_dataset
cfg = Config.fromfile('configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v200x200x4_c192_d2_f4.py')
ds = build_dataset(cfg.data.test)
gt = ds._get_map_by_sample_token(ds.get_data_info(0)['sample_idx'])
print('conf sum', gt[...,0].sum())  # 应 > 0，典型几百
"
```

### Q3：`[skip] no static_map in result`

可视化脚本需对 test 返回的 `list[dict]` 做 `extend`；若仍 skip，检查 config 是否 `static_head` 非空、checkpoint 是否含 static 分支。

### Q4：Pred 全空、GT 有线

训练尚早或曾在空 GT 上训过；降低 `--conf-thresh 0.3` 预览，并考虑按 §3.4 重训。

---

## 7. 推荐工作流

```text
DLC 训练          bash run_dlc.sh  →  work_dirs/.../latest.pth
       ↓
开发机快速看图     bash run_vis_static_local.sh
       ↓
DLC 正式评估       bash run_dlc_test.sh
       ↓（可选）
DLC 批量出图       bash run_dlc_vis_static.sh
```

---

## 8. 相关 config 片段（查阅用）

- `work_dir`：`fastbev_m0_static_lane_gtaug_v1`  
- `seg_head=None`，`static_head=dict(type='StaticLaneHead', ...)`  
- 数据集：`NuScenesMultiView_Map_Dataset2`，`enable_legacy_seg_gt=False`（默认）

修改 loss 权重、BEV 范围等请直接编辑上述 paper config，并同步换新 `work_dir` 做对比实验。
