# StaticLaneHead 损失函数说明（原理 · 公式 · 三阶段演进）

本文面向 **静态车道线（StaticLaneHead）** 训练，系统说明：

1. 本任务实际用了哪些 loss、怎么算；
2. **CE / BCE / Focal / Dice / Tversky / L1** 等常见 loss 的原理与公式；
3. 一阶段 → FT → conf_dice 三阶段 **改了什么、为什么、效果如何**。

相关文档：

- [GT_BEV_SEG_EXPLAIN.md](./GT_BEV_SEG_EXPLAIN.md) — 7 通道 GT 含义与坑
- [TRAIN_FLOW_STATIC_LANE.md](./TRAIN_FLOW_STATIC_LANE.md) — 训练链路
- [STATIC_LANE_SCRIPTS.md](./STATIC_LANE_SCRIPTS.md) — 启动命令

实现代码：`mmdet3d/models/dense_heads/static_lane_head.py`

---

## 1. StaticLaneHead 总览：四个分支、一块总 loss

网络在 BEV 特征图上输出 **4 个分支**，对应 GT `gt_bev_seg` 的 **7 个通道**（dataset 在线或离线缓存生成，见 GT 文档）。

| 分支 | 输出 | GT 通道 | 监督方式 | 三阶段是否变化 |
|------|------|---------|----------|----------------|
| **conf** | 1×logit → sigmoid 概率 | ch0 存在性 0/1 | Focal（+ 可选 Tversky） | **有变化** |
| **type** | 2×logit | ch1–2 线型等 | 掩码 BCE（仅 conf 正样本格） | 无 |
| **offset** | 2 实数 | ch3–4 格内偏移 | 掩码 L1 | 无 |
| **dir** | 2 实数（归一化） | ch5–6 sin/cos | 掩码 L1 | 无 |

总损失（config 可调权重）：

\[
\mathcal{L}_{\text{total}} =
w_{\text{conf}}\mathcal{L}_{\text{conf}} +
w_{\text{type}}\mathcal{L}_{\text{type}} +
w_{\text{offset}}\mathcal{L}_{\text{offset}} +
w_{\text{dir}}\mathcal{L}_{\text{dir}}
\]

另：一阶段还与 **3D 检测（FreeAnchor 等）** 联合训练；FT / conf_dice 通过 `train_static_only=True` **不算 det loss**。

**分辨率注意**：GT 常为 100×150（0.5 m/格），`neck_3d` 特征约 75×50；`loss()` 内对 GT 做 `nearest` 下采样与预测对齐，**细线在 loss 里会被拉粗/变淡**，这是 vis/指标与「真 0.5m GT」不一致的原因之一。

---

## 2. 常见 loss 速查（原理 · 公式 · 适用 · 效果）

以下符号：\(y\) 为真值，\(\hat{y}\) 为预测；分类时常用 logit \(z\)，\(p=\sigma(z)=\frac{1}{1+e^{-z}}\)。

### 2.1 交叉熵 CE（Cross-Entropy）— 多类「互斥」

**原理**：每个样本（或每个像素）**只属于一个类**（背景 / 类 A / 类 B …）。模型输出 \(K\) 维 logits，经 softmax 得概率，与 one-hot 真值比「猜错多少信息」。

**公式**（单样本，\(K\) 类，真类为 \(c\)）：

\[
\mathcal{L}_{\text{CE}} = -\log \frac{e^{z_c}}{\sum_{k=1}^{K} e^{z_k}}
\]

**效果**：

- 分类任务最常用；梯度清晰。
- **不适合**「一个格同时有多个独立属性」——那种用多标签 BCE 更合适。

**在本仓库**：旧版 `seg_head`（FCNHead）对 2 通道 road/lane 用过 CE/Dice；**当前 StaticLaneHead 的 conf/type 不用多类 CE**（conf 是二值，type 是 2 通道独立 BCE）。

---

### 2.2 二值交叉熵 BCE — 每格 0/1（或多标签每通道 0/1）

**原理**：把问题看成「这一格是不是线 / 这个属性是否为 1」。对每个元素独立算 log 损失。

**公式**（单格，真值 \(y\in\{0,1\}\)，概率 \(p\)）：

\[
\mathcal{L}_{\text{BCE}} = -\bigl[y\log p + (1-y)\log(1-p)\bigr]
\]

带 logit 时 PyTorch 用数值稳定的 `binary_cross_entropy_with_logits`。

**正样本权重 `pos_weight`**（本仓库 conf/type 使用）：

\[
\mathcal{L} = -\bigl[w_{\text{pos}}\, y\log p + (1-y)\log(1-p)\bigr],\quad
w_{\text{pos}}=\begin{cases}
\text{pos\_weight} & y=1 \\
1 & y=0
\end{cases}
\]

**效果**：

- 实现简单，逐像素优化。
- 类别极不平衡时：不加权 → 模型倾向全预测 0；**`pos_weight` 过大** → 容易全图 \(p\) 略升（「雾状 conf」）。
- 对 **稀疏细线**：大量简单负样本仍占平均 loss 的主导。

---

### 2.3 Focal Loss — BCE 的「难样本加权」

**原理**（Lin et al., RetinaNet）：在 BCE 上乘 \((1-p_t)^\gamma\)。\(p_t\) 为「当前格上模型对**正确类**的置信度」：

\[
p_t = p\cdot y + (1-p)\cdot(1-y)
\]

\[
\mathcal{L}_{\text{Focal}} = (1-p_t)^{\gamma}\,\mathcal{L}_{\text{BCE}}
\]

本仓库实现（`focal_gamma>0`）：先算 per-pixel BCE，再乘 \((1-p_t)^\gamma\)，并对 \(y=1\) 的格乘 `pos_weight_conf`（见 `_loss_conf_focal`）。`focal_gamma=0` 时退化为带 `pos_weight` 的普通 BCE。

**效果**：

- **简单背景格**（已预测得很准）loss 变小，梯度更多留给 **难样本、正样本**。
- 仍属 **逐格** 目标，不直接约束「整块前景形状」；可能出现 **每格都不大、但全图普遍 0.2~0.3** 的缓坡场（本项实验里一阶段/FT 常见现象）。

---

### 2.3.1 数字例子：用「这一格有没有车道线」串讲 CE / BCE / Focal

统一场景：判断 BEV **某一格** 是否存在车道线。模型输出 logit \(z\)，\(p=\sigma(z)\)。真值 \(y=1\) 有线，\(y=0\) 无。

#### BCE 例子

| 情况 | \(y\) | \(p\) | \(\mathcal{L}_{\text{BCE}}=-[y\log p+(1-y)\log(1-p)]\) | 含义 |
|------|-------|-------|--------------------------------------------------------|------|
| A 背景预测对 | 0 | 0.05 | \(-\log(0.95)\approx 0.05\) | 很小 |
| B 背景预测错 | 0 | 0.70 | \(-\log(0.30)\approx 1.20\) | 背景被点亮，罚得重 |
| C 线格预测偏低 | 1 | 0.30 | \(-\log(0.30)\approx 1.20\) | 正样本也要用力学 |

**全图不平衡**（例如 3750 格仅 50 格有线）：

- 3700 个背景格 \(p\approx 0.05\) → 每格 BCE \(\approx 0.05\)
- 50 个线格 \(p\approx 0.30\) → 每格 BCE \(\approx 1.20\)

平均 loss 仍被大量「已不错的背景」主导；模型也可能学出 **全图 \(p\approx 0.2\sim0.3\)**（每格都不算太差，但 vis 像雾）。加 `pos_weight=12` 会放大线格项，但过大时易 **全图略抬高**。

#### CE 例子（与 BCE 对比，conf 不用 CE）

三分类 **互斥**：0=背景，1=车道线，2=路沿。真值是类 1 → one-hot \([0,1,0]\)。

| 预测 softmax | \(\mathcal{L}_{\text{CE}}=-\log p_{\text{真类}}\) |
|--------------|--------------------------------------------------|
| \([0.1,\ 0.7,\ 0.2]\) | \(-\log(0.7)\approx 0.36\) |
| \([0.6,\ 0.2,\ 0.2]\)（更像背景） | \(-\log(0.2)\approx 1.61\) |

| | CE | BCE（conf） |
|---|-----|-------------|
| 每格标签 | **单选** \(K\) 类 | **0/1**（type 为 2 通道可多标签 BCE） |
| 输出 | softmax，概率和为 1 | 每通道 sigmoid |
| StaticLaneHead | det / 旧 seg_head | **conf 分支** |

记忆：**CE = 单选题；BCE = 判断题（每题独立）**。

#### Focal 例子（在 BCE 上乘 \((1-p_t)^\gamma\)，\(\gamma=2\)）

\(p_t = p\) 若 \(y=1\)，否则 \(p_t=1-p\)。\(\mathcal{L}_{\text{Focal}}=(1-p_t)^2\cdot\mathcal{L}_{\text{BCE}}\)。

| 情况 | \(y\) | \(p\) | \(p_t\) | BCE | \((1-p_t)^2\) | Focal |
|------|-------|-------|---------|-----|---------------|-------|
| D 简单背景 | 0 | 0.05 | 0.95 | \(\approx 0.05\) | \(0.0025\) | \(\approx 0.0001\) |
| E 难线格 | 1 | 0.30 | 0.30 | \(\approx 1.20\) | \(0.49\) | \(\approx 0.59\) |

简单背景格 Focal 几乎为 0，**3700 个易负样本不会淹没梯度**；难线格仍有可观 loss。

**「全图雾」**（3750 格全 \(p=0.28\)）：

- 背景：\(p_t=0.72\)，Focal 在 BCE 上再乘 \(\approx 0.08\)
- 线格：\(p_t=0.28\)，乘 \(\approx 0.52\)，仍有一定惩罚

train loss 能降，但没有 Tversky 的「整块不能乱亮」约束，故后来 conf_dice 使用 **Focal + Tversky**。

#### 三者对照（conf 存在性）

| | BCE | CE | Focal |
|---|-----|-----|-------|
| 任务 | 0/1 | 多类单选 | 0/1 + 难样本加权 |
| 简单背景 | 仍占平均 | 视类分布 | **强烈降权** |
| 稀疏细线 | 易被淹没 | 类不平衡也麻烦 | **更关注线格** |
| 全图 0.28 雾 | 每格 loss 不大 | — | 仍可能「糊弄」 |
| 本仓库 conf | 基础 | 不用 | `focal_gamma=2` |

---

### 2.4 Soft Dice Loss — 区域重叠（类似 soft IoU）

**原理**：不按格平均，而看 **预测前景与 GT 前景的整体重叠**。对 batch 内每张图在 H×W 上求和（本仓库 `dims=(2,3)`）。

记 \(P=\text{sigmoid}(z)\)，\(G\) 为 GT conf（0/1），\(\epsilon\) 为小常数：

\[
\text{inter} = \sum P\cdot G,\quad
\text{union} = \sum P + \sum G
\]

\[
\mathcal{L}_{\text{Dice}} = 1 - \frac{2\cdot\text{inter} + \epsilon}{\text{union} + \epsilon}
\]

**与 IoU 关系**：Dice 系数 \(\frac{2|A\cap B|}{|A|+|B|}\) 与 IoU 单调相关；loss 越小重叠越好。

**效果**：

- 惩罚「该亮的一片不亮、不该亮的一片亮」；对 **稀疏目标** 比纯 BCE 更不容易用「全图微亮」糊弄过去。
- 对小目标若预测为空，FN 大，梯度仍可能偏弱（故常 **与 BCE/Focal 联用**）。

---

### 2.5 Tversky Loss — 可调 FP / FN 的 Dice 推广

**原理**：用 TP/FP/FN 加权，\(\alpha+\beta=1\) 时常用于分割：

\[
\text{TP}=\sum P\cdot G,\quad
\text{FP}=\sum P\cdot(1-G),\quad
\text{FN}=\sum (1-P)\cdot G
\]

\[
\mathcal{L}_{\text{Tversky}} = 1 - \frac{\text{TP}+\epsilon}{\text{TP}+\alpha\cdot\text{FP}+\beta\cdot\text{FN}+\epsilon}
\]

本仓库 conf_dice config：**\(\alpha=0.7,\ \beta=0.3\)** → **更惩罚 FP**（背景被点亮），适合「线要 sparse、不能糊一片」。

**效果**：

- \(\alpha>\beta\)：更压 **误检**，conf 分布从「全图抬高」向 **少量高峰** 移动（conf_dice ep108 vis：`mean` 低、`pos@0.5` 仍少但 `max` 可达很高）。
- 阈值仍要配合重标定（例如 vis 用 **0.10~0.15** 而非 0.35）。

---

### 2.6 L1 / Smooth L1 — 回归

**L1**（本仓库 offset、dir）：

\[
\mathcal{L}_{\text{L1}} = | \hat{y} - y |
\]

**Smooth L1（Huber）**（det 里更常见，static 未用）：

\[
\mathcal{L}_{\text{smooth}} =
\begin{cases}
\frac{1}{2}(\hat{y}-y)^2 & |\hat{y}-y|<1 \\
|\hat{y}-y|-\frac{1}{2} & \text{otherwise}
\end{cases}
\]

**效果**：L1 对离群点比 L2 温和；dir 分支先 `F.normalize` 再 L1，避免角度 \(2\pi\) 跳变。

---

### 2.7 其他常见 loss（本 StaticLaneHead 未用，便于对照）

| Loss | 要点 | 典型场景 |
|------|------|----------|
| **多类 CE + softmax** | 互斥类 | 语义分割每像素一类 |
| **Lovász-Softmax** | 直接优化 IoU  surrogates | 分割 SOTA 常试 |
| **组合 loss** | CE + Dice 等 | 既要逐格又要区域 |

---

## 3. 本任务四分支具体怎么做

代码：`StaticLaneHead.loss()`。

### 3.1 conf（存在性）— 变化最大

**阶段 A/B（一阶段、FT）**：仅 Focal 路径（`use_conf_dice=False`）。

**阶段 C（conf_dice）**：

\[
\mathcal{L}_{\text{conf}} =
w_{\text{focal}}\mathcal{L}_{\text{Focal}} +
w_{\text{dice}}\mathcal{L}_{\text{Tversky}}
\]

默认 config：`w_{\text{focal}}=1`, `w_{\text{dice}}=2`，再乘 `loss_weight_conf`。

**conf 头初始化**：`conf_prior` 设 bias，使初始 sigmoid 均值约为 prior（如 0.01~0.03），避免一开始全 <0.1 无梯度。

### 3.2 type — 掩码 BCE

```text
loss_type_raw = BCE(type_logits, gt_type)   # 可带 pos_weight_type
valid_mask = (gt_conf > 0.5)
loss_type = sum(loss_type_raw * valid_mask) / 正样本格数
```

**原理**：只在「确实有线」的格子上学线型，背景不瞎监督。

### 3.3 offset / dir — 掩码 L1

仅在 `valid_mask` 上平均 L1；dir 对预测与 GT 做单位向量归一化后再比。

---

## 4. 三阶段训练：配置、动机、观测效果

### 4.1 一阶段 — `fastbev_m0_r18_static_lane.py`

| 项目 | 设置 |
|------|------|
| 目标 | det + static **联合** |
| conf | Focal，`focal_gamma=2`，`pos_weight_conf=12`，`conf_prior=0.03` |
| 无 | Dice/Tversky |
| epoch | 36 |
| 其他 | 前若干 epoch 冻 bbox，static `lr_mult` 较大 |

**动机**：极度不平衡，用大 `pos_weight` + Focal 把稀疏正样本「拉响」。

**观测效果（本仓库实验归纳）**：

- train `loss_static_lane_conf` 能降到 ~0.25 平台；
- val `static_conf_iou@0.5` ≈ 0，`static_conf_iou_03` 很低；
- vis：conf **全图偏亮**（mean≈0.28，`pos@0.5≈0`），要很低阈值才看见线。

**原因简析**：逐格 Focal 允许全局小幅抬高；GT 下采样削弱细线；det 与 static 共享 backbone 抢容量。

---

### 4.2 二阶段 FT — `fastbev_m0_r18_static_lane_ft.py`

| 项目 | 设置 |
|------|------|
| 起点 | `load_from` 一阶段 `epoch_36.pth` |
| 训练 | `train_static_only=True`，`FreezeDetForStaticHook` 永久冻 det |
| conf | **仍仅 Focal**，`pos_weight_conf=4`（↓），`loss_weight_conf=5`（↑），`conf_prior=0.01` |
| epoch | 36 |

**动机**：在已有特征上 **专训 static**；减轻 pos_weight，抑制「全图抬高」；加大 conf 在总 loss 中权重。

**观测效果**：

- val 最佳多在 **较早 epoch**（如 ep3，`static_conf_iou_03` ~0.022），后期可能变差；
- vis 仍偏弱，有时比一阶段更「空」（阈值敏感）。

**结论**：调权重 + static-only **有用但不够**；conf 形状问题仍在。

---

### 4.3 conf_dice — `fastbev_m0_r18_static_lane_conf_dice.py`

| 项目 | 设置 |
|------|------|
| 起点 | 一阶段 `epoch_36.pth`（亦可试 FT 最佳 ckpt） |
| conf | **Focal + Tversky**，`tversky_alpha=0.7, beta=0.3`，`conf_dice_weight=2` |
| 权重 | `loss_weight_conf=3`，`pos_weight_conf=2` |
| epoch | 150（可从 108 续训） |
| 评测 | `evaluate_det=False`（避免 static-only eval 崩） |

**动机**：在保留 Focal「逐格难样本」的同时，用 Tversky **约束前景区域形状、压 FP**。

**观测效果（至 ep108 左右）**：

- TB：`loss_static_lane_conf_dice` 下降；`conf_focal` 可平台 ~0.38；注意 `grad_norm` 升高；
- val `static_conf_iou_03` 可能仍低（@0.5 更苛刻）；
- vis：**分布质变** — mean 很低，少数格很高；`pos@0.1` 很少；需 **阈值 0.10~0.15**；
- 说明 Tversky 在推 **稀疏峰**，而非单纯多训 epoch。

---

## 5. 配置对照表

| 参数 | 一阶段 | FT | conf_dice |
|------|--------|-----|-----------|
| `use_conf_dice` | False | False | **True** |
| `use_tversky` | — | — | **True** |
| `focal_gamma` | 2 | 2 | 2 |
| `pos_weight_conf` | 12 | 4 | **2** |
| `loss_weight_conf` | 2 | 5 | **3** |
| `conf_prior` | 0.03 | 0.01 | 0.01 |
| `conf_dice_weight` | — | — | **2.0** |
| `train_static_only` | False | True | True |
| `total_epochs` | 36 | 36 | **150** |
| det loss | 有 | 无 | 无 |

---

## 6. 数值直觉小例子（为何加 Tversky）

> CE / BCE / Focal 的格级数字例子见上文 **§2.3.1**。

设某张图 **3750 格，仅 50 格 GT=1**。

**策略 1：全图 \(p=0.28\)**（一阶段式「雾」）

- 逐格 BCE：多数格 \(y=0,p=0.28\) 不算特别大；
- 平均后 Focal 仍可下降；
- 但 **Tversky/Dice**：\(\sum P\) 巨大（3750×0.28），FP 极大 → **loss 高**。

**策略 2：50 格 \(p=0.9\)，其余 \(p=0.01\)**（理想稀疏）

- 正样本 BCE 小；负样本多但 \(p\) 低；
- Tversky：TP 高、FP 低 → **loss 低**。

这就是为什么 **conf_dice 要改变 conf 的「形态」**，而不只是多训几个 epoch。

---

## 7. TensorBoard / log 键名

| 键名 | 含义 |
|------|------|
| `loss_static_lane_conf` | conf 总项 × `loss_weight_conf` |
| `loss_static_lane_conf_focal` | 仅 conf_dice 开启 |
| `loss_static_lane_conf_dice` | 实为 Tversky 项 × `conf_dice_weight` × `loss_weight_conf` |
| `loss_static_lane_type` | 掩码 BCE |
| `loss_static_lane_offset` | 掩码 L1 |
| `loss_static_lane_dir` | 掩码 L1 |

---

## 8. 调参与后续方向（简要）

1. **vis 阈值**：conf_dice 模型优先 **0.10~0.15**；看 `conf_pred_heatmap.png`、`polylines_compare.png`。
2. **选 ckpt**：按 val `static_conf_iou_03` 或目视，**勿默认最后一 epoch**。
3. **`grad_norm` 持续很高**：可略降 `conf_dice_weight`（2→1）或 `static_head` 的 `lr_mult`。
4. **结构向**：static head **上采样到 100×150** 再算 loss，比单纯加 epoch 更对症（细线监督）。
5. **GT 质量**：确认 `enable_legacy_seg_gt=False`，避免 7 通道被写坏（见 GT 文档）。

---

## 9. 参考文献与代码索引

- Focal Loss: Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017.
- Tversky / Dice: 图像分割常用；本实现见 `static_lane_head.py` 中 `_loss_conf_dice`、`_loss_conf_tversky`。
- Config：
  - `configs/fastbev/exp/paper/fastbev_m0_r18_static_lane.py`
  - `configs/fastbev/exp/paper/fastbev_m0_r18_static_lane_ft.py`
  - `configs/fastbev/exp/paper/fastbev_m0_r18_static_lane_conf_dice.py`

---

*文档版本：与当前 `StaticLaneHead` 实现一致；若改 loss 实现请同步更新本文。*
