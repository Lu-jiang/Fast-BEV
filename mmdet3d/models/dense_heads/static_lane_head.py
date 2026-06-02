# -*- coding: utf-8 -*-
"""
================================================================================
StaticLaneHead —— 静态车道线 BEV Head（训练流程第 9 步）
================================================================================

【在训练链路中的位置】
  run_dlc.sh
    → tools/train.py
      → FastBEV.forward_train()
        → self.static_head(feature_bev)   # 前向预测
        → self.static_head.loss(...)      # 与 gt_bev_seg 算 loss

【设计思路（与旧版 seg_head 的区别）】
  旧版 seg_head（mmseg FCNHead）：
    - 输入 BEV 特征，输出 2 通道 logits（road / lane）
    - GT 是 2 通道 0/1 mask，loss = CrossEntropy / Dice
    - 类似 BEVFormer / LSS 的 BEV 语义分割，只能回答「这个格是不是路/线」

  新版 StaticLaneHead（本文件）：
    - 四分支：存在性 + 线型 + 格内偏移 + 方向
    - GT 是 7 通道（见下方），能表达亚像素位置和切线方向
    - 更适合量产后处理（中心线提取、方向一致性、拓扑连接）

【输入 / 输出】
  输入：neck_3d 输出的 BEV 特征，通常 shape = [B, 192, 100, 100]
        （GT 在 dataset 里是 200×200，loss 里会 nearest 插值到 100×100）

  输出 dict：
    lane_conf_logits  [B, 1, H, W]  存在性 logits（sigmoid 后 → 概率）
    lane_type_logits  [B, 2, H, W]  线型 logits（ch0=lane_divider, ch1=road_divider）
    lane_offset       [B, 2, H, W]  格内偏移 (dx, dy)，单位「格」，约 [-0.5, 0.5]
    lane_dir          [B, 2, H, W]  方向 (sin, cos)，训练时会 normalize

【GT 格式 —— 来自 dataset 的 gt_bev_seg（字段名历史遗留，内容已是 7 通道）】
  shape: [B, 7, H, W] 或 [B, H, W, 7]（本 Head 会自动转成 BCHW）

  通道 index | 含义              | 取值说明
  -----------|-------------------|----------------------------------
  0          | conf              | 1=该格有车道线，0=背景
  1          | type_lane         | 1=lane_divider（车道分隔线）
  2          | type_road         | 1=road_divider（道路边界线）
  3          | offset_x          | 浮点格坐标 - round 后的整数格
  4          | offset_y          | 同上
  5          | dir_sin           | 切线单位向量 row 分量 u_row（非裸角 θ）
  6          | dir_cos           | 切线单位向量 col 分量 u_col；θ=atan2(5,6)

【四个 loss】
  loss_static_lane_conf   : Focal/BCE（可选 + Dice/Tversky，压背景、促稀疏线峰）
  loss_static_lane_type   : 仅 conf>0.5 的格上算 BCE
  loss_static_lane_offset : 仅正样本格上 L1
  loss_static_lane_dir    : 仅正样本格上 L1（预测/GT 都 normalize）
================================================================================
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.models import HEADS


@HEADS.register_module()
class StaticLaneHead(nn.Module):
    """
    量产化多分支静态车道 Head。

    config 示例（见 fastbev_m0_*.py）：
      static_head=dict(
          type='StaticLaneHead',
          in_channels=192,
          feat_channels=128,
          num_convs=2,
          loss_weight_conf=1.0,
          ...
      )
    """

    def __init__(
        self,
        in_channels,
        feat_channels=128,
        num_convs=2,
        upsample_output_hw=None,
        upsample_mode='bilinear',
        loss_weight_conf=1.0,
        loss_weight_type=1.0,
        loss_weight_offset=1.0,
        loss_weight_dir=1.0,
        pos_weight_conf=2.0,
        pos_weight_type=1.0,
        focal_gamma=0.0,
        conf_prior=0.02,
        use_conf_dice=False,
        conf_dice_weight=1.0,
        conf_focal_weight=1.0,
        tversky_alpha=0.7,
        tversky_beta=0.3,
        use_tversky=False,
    ):
        super().__init__()
        # ── loss 权重：可在 config 里调参 ──
        self.loss_weight_conf = loss_weight_conf
        self.loss_weight_type = loss_weight_type
        self.loss_weight_offset = loss_weight_offset
        self.loss_weight_dir = loss_weight_dir
        # ── BCE 正样本权重：车道线像素远少于背景，加大 conf 正样本权重 ──
        self.pos_weight_conf = pos_weight_conf
        self.pos_weight_type = pos_weight_type
        # focal_gamma>0 时对 conf 用 Focal，缓解全图低概率塌缩
        self.focal_gamma = float(focal_gamma)
        self.conf_prior = float(conf_prior)
        # ── conf 组合监督：Focal + Dice/Tversky（见 fastbev_m0_r18_static_lane_conf_dice.py）──
        self.use_conf_dice = bool(use_conf_dice)
        self.conf_dice_weight = float(conf_dice_weight)
        self.conf_focal_weight = float(conf_focal_weight)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.use_tversky = bool(use_tversky)
        # 可选：把 neck_3d 低分辨率特征上采样到原始 BEV 网格后再预测
        # 例如 upsample_output_hw=(100, 150)（H, W）
        self.upsample_output_hw = (
            tuple(upsample_output_hw) if upsample_output_hw is not None else None)
        self.upsample_mode = str(upsample_mode)

        # ── 1. 共享特征增强：num_convs 层 3×3 Conv + ReLU ──
        # 作用：在 BEV 特征上再提炼一层，四分支共享这部分参数
        layers = []
        c_in = in_channels
        for _ in range(num_convs):
            layers.append(nn.Conv2d(c_in, feat_channels, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
            c_in = feat_channels
        self.feat = nn.Sequential(*layers)

        # ── 2. 四分支 1×1 输出头（轻量，类似 FCN 的 classifier）──
        self.conf_head = nn.Conv2d(feat_channels, 1, kernel_size=1)    # 存在性
        self.type_head = nn.Conv2d(feat_channels, 2, kernel_size=1)  # 线型
        self.offset_head = nn.Conv2d(feat_channels, 2, kernel_size=1)  # 偏移
        self.dir_head = nn.Conv2d(feat_channels, 2, kernel_size=1)   # 方向
        self.init_weights()

    def init_weights(self):
        """conf 分支 bias 按稀疏正样本先验初始化，避免 sigmoid 长期 <0.1。"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None and m is not self.conf_head:
                    nn.init.constant_(m.bias, 0)
        prior = min(max(self.conf_prior, 1e-4), 1 - 1e-4)
        bias = -math.log((1.0 - prior) / prior)
        nn.init.constant_(self.conf_head.bias, bias)

    def _loss_conf_focal(self, conf_logits, gt_conf):
        """Focal（或纯 BCE）存在性 loss；pos_weight 仅作用在 Focal 项。"""
        pos_weight_conf = torch.full(
            (1,), self.pos_weight_conf, device=conf_logits.device)
        if self.focal_gamma <= 0:
            return F.binary_cross_entropy_with_logits(
                conf_logits, gt_conf,
                pos_weight=pos_weight_conf, reduction='mean')
        bce = F.binary_cross_entropy_with_logits(
            conf_logits, gt_conf, reduction='none')
        prob = torch.sigmoid(conf_logits)
        p_t = prob * gt_conf + (1.0 - prob) * (1.0 - gt_conf)
        focal = (1.0 - p_t).pow(self.focal_gamma) * bce
        weight = torch.where(
            gt_conf > 0.5,
            gt_conf.new_tensor(self.pos_weight_conf),
            gt_conf.new_tensor(1.0))
        return (focal * weight).mean()

    def _loss_conf_dice(self, conf_logits, gt_conf, eps=1e-6):
        """Soft Dice：惩罚前景-预测重叠不足，抑制「全图略高」的缓坡场。"""
        prob = torch.sigmoid(conf_logits)
        dims = (2, 3)
        inter = (prob * gt_conf).sum(dim=dims)
        union = prob.sum(dim=dims) + gt_conf.sum(dim=dims)
        dice = 1.0 - (2.0 * inter + eps) / (union + eps)
        return dice.mean()

    def _loss_conf_tversky(self, conf_logits, gt_conf, eps=1e-6):
        """Tversky：alpha>beta 更惩罚 FP（背景误激活），利于稀疏线。"""
        prob = torch.sigmoid(conf_logits)
        dims = (2, 3)
        tp = (prob * gt_conf).sum(dim=dims)
        fp = (prob * (1.0 - gt_conf)).sum(dim=dims)
        fn = ((1.0 - prob) * gt_conf).sum(dim=dims)
        denom = tp + self.tversky_alpha * fp + self.tversky_beta * fn + eps
        return (1.0 - (tp + eps) / denom).mean()

    def _loss_conf(self, conf_logits, gt_conf):
        """存在性总 loss = w_focal * Focal + w_dice * Dice/Tversky（可选）。"""
        loss_focal = self._loss_conf_focal(conf_logits, gt_conf)
        if not self.use_conf_dice:
            return loss_focal, None, None
        if self.use_tversky:
            loss_dice = self._loss_conf_tversky(conf_logits, gt_conf)
        else:
            loss_dice = self._loss_conf_dice(conf_logits, gt_conf)
        loss = (
            self.conf_focal_weight * loss_focal
            + self.conf_dice_weight * loss_dice)
        return loss, loss_focal, loss_dice

    def forward(self, feats):
        """
        前向传播。

        参数：
          feats : neck_3d 输出，通常是 list，取 feats[0] 作为 BEV 特征

        返回：
          dict，四个分支的 raw 输出（conf/type 是 logits，offset/dir 是回归值）
        """
        # FastBEV 里 feature_bev 是 list，例如 [(B, 192, 100, 100)]
        x = feats[0] if isinstance(feats, (list, tuple)) else feats
        x = self.feat(x)
        if self.upsample_output_hw is not None:
            if self.upsample_mode in ('bilinear', 'bicubic'):
                x = F.interpolate(
                    x,
                    size=self.upsample_output_hw,
                    mode=self.upsample_mode,
                    align_corners=False)
            else:
                x = F.interpolate(
                    x,
                    size=self.upsample_output_hw,
                    mode=self.upsample_mode)
        return dict(
            lane_conf_logits=self.conf_head(x),
            lane_type_logits=self.type_head(x),
            lane_offset=self.offset_head(x),
            lane_dir=self.dir_head(x),
        )

    def _unwrap_gt(self, gt_static_maps):
        """
        解包 DataLoader 传来的 gt_bev_seg。

        MMDetection 的 DataLoader 可能把 GT 包在多种结构里：
          - torch.Tensor 直接就是 GT
          - DataContainer：真实数据在 .data 里
          - list：batch 里每个 sample 一个元素，需要 stack

        本函数统一解包成单个 Tensor，供后续 loss 使用。
        """
        gt = gt_static_maps
        # DataContainer 解包（DefaultFormatBundle 会包一层 DC）
        if hasattr(gt, 'data'):
            gt = gt.data
        if isinstance(gt, (list, tuple)):
            if len(gt) == 1:
                gt = gt[0]
                if isinstance(gt, (list, tuple)):
                    gt = gt[0]
            else:
                gt = torch.stack(
                    [g if torch.is_tensor(g) else torch.as_tensor(g) for g in gt],
                    dim=0)
        if not torch.is_tensor(gt):
            gt = torch.as_tensor(gt)
        return gt

    def _to_bchw(self, gt):
        """
        统一 GT 布局为 [B, C, H, W]（PyTorch 卷积标准格式）。

        dataset / pipeline 可能给出：
          - [B, H, W, C]（numpy 习惯，通道在最后）
          - [B, C, H, W]（已经是 BCHW）

        判断逻辑：若 shape[1] 或 shape[-1] 是 7（或 3），则据此 permute。
        """
        if gt.dim() == 3:
            # 单样本 [H, W, C] → [1, H, W, C]
            gt = gt.unsqueeze(0)
        assert gt.dim() == 4, f'gt dim must be 4, got {gt.shape}'

        c_dim1 = gt.shape[1] in (3, 7)   # 通道在第 1 维 → 已是 BCHW
        c_last = gt.shape[-1] in (3, 7)  # 通道在最后一维 → BHWC，需 permute
        if c_last and not c_dim1:
            gt = gt.permute(0, 3, 1, 2).contiguous()
        elif (not c_dim1) and (not c_last) and gt.shape[-1] <= 8:
            # 兜底：小 channel 数通常在最后一维
            gt = gt.permute(0, 3, 1, 2).contiguous()
        return gt

    def _prepare_gt(self, gt_static_maps, hw, device):
        """
        GT 预处理流水线（loss 调用前必走）。

        步骤：
          1. _unwrap_gt：解包 DataContainer / list
          2. _to_bchw：转成 [B, C, H, W]
          3. 通道补齐/截断到 7（兼容旧 2 通道 GT 调试，不足通道补 0）
          4. F.interpolate nearest：200×200 → 100×100，与 BEV 特征空间对齐

        参数：
          gt_static_maps : forward_train 传入的 gt_bev_seg
          hw             : 预测特征图高宽，例如 (100, 100)
          device         : 与预测 tensor 同 device（GPU）
        """
        gt = self._unwrap_gt(gt_static_maps).to(device).float()
        gt = self._to_bchw(gt)

        if gt.shape[1] < 7:
            pad = gt.new_zeros(gt.shape[0], 7 - gt.shape[1], gt.shape[2], gt.shape[3])
            gt = torch.cat([gt, pad], dim=1)
        elif gt.shape[1] > 7:
            gt = gt[:, :7]

        # GT 在 dataset 是 200×200，neck_3d 输出 100×100，必须对齐
        if gt.shape[-2:] != hw:
            gt = F.interpolate(gt, size=hw, mode='nearest')
        return gt

    def loss(self, preds, gt_static_maps):
        """
        计算四分支监督 loss。

        参数：
          preds          : forward() 返回的四分支 dict
          gt_static_maps : gt_bev_seg（7 通道）

        返回：
          dict，四个 loss 键名会出现在训练 log 里：
            loss_static_lane_conf / type / offset / dir
        """
        conf_logits = preds['lane_conf_logits']
        type_logits = preds['lane_type_logits']
        offset_pred = preds['lane_offset']
        dir_pred = preds['lane_dir']

        gt = self._prepare_gt(gt_static_maps, conf_logits.shape[-2:], conf_logits.device)
        # 按通道切分 GT（与 dataset _get_map_by_sample_token 的 concat 顺序一致）
        gt_conf = gt[:, 0:1]      # [B, 1, H, W]
        gt_type = gt[:, 1:3]      # [B, 2, H, W]
        gt_offset = gt[:, 3:5]    # [B, 2, H, W]
        gt_dir = gt[:, 5:7]       # [B, 2, H, W]

        # ── loss 1：存在性（Focal + 可选 Dice/Tversky）──
        loss_conf, loss_conf_focal, loss_conf_dice = self._loss_conf(
            conf_logits, gt_conf)

        # ── loss 2：线型 BCE，仅在「有车道线」的格子上算 ──
        # valid_mask = conf>0.5 的格；背景格不监督 type（避免噪声）
        loss_type_raw = F.binary_cross_entropy_with_logits(
            type_logits, gt_type, reduction='none')
        if self.pos_weight_type != 1.0:
            type_weight = torch.where(
                gt_type > 0.5,
                gt_type.new_tensor(self.pos_weight_type),
                gt_type.new_tensor(1.0))
            loss_type_raw = loss_type_raw * type_weight
        valid_mask = (gt_conf > 0.5).float()
        denom = valid_mask.sum() * loss_type_raw.shape[1] + 1e-6
        loss_type = (loss_type_raw * valid_mask).sum() / denom

        # ── loss 3：格内偏移 L1，仅正样本格 ──
        # offset 表示「真实浮点位置 - 格中心」，用于亚像素精度的中心线
        loss_offset_raw = F.l1_loss(offset_pred, gt_offset, reduction='none')
        loss_offset = (loss_offset_raw * valid_mask).sum() / (valid_mask.sum() * 2 + 1e-6)

        # ── loss 4：方向 L1（监督 GT ch5/ch6 = dir_sin, dir_cos）──
        # GT 存的是单位方向 (u_row, u_col)，等价于平面角 θ=atan2(u_row, u_col)。
        # 为何不用单个 θ：θ 在 ±π 不连续（真值 +3.10、预测 -3.10 几何同向，
        # |Δθ|≈6.2，但 normalize 后向量 L1 很小）。详见 dataset _paint_lane_geom_targets。
        # 预测/GT 先 F.normalize 再 L1，只比方向不比模长。
        gt_dir = F.normalize(gt_dir, dim=1, eps=1e-6)
        dir_pred = F.normalize(dir_pred, dim=1, eps=1e-6)
        loss_dir_raw = F.l1_loss(dir_pred, gt_dir, reduction='none')
        loss_dir = (loss_dir_raw * valid_mask).sum() / (valid_mask.sum() * 2 + 1e-6)

        losses = {
            'loss_static_lane_conf': loss_conf * self.loss_weight_conf,
            'loss_static_lane_type': loss_type * self.loss_weight_type,
            'loss_static_lane_offset': loss_offset * self.loss_weight_offset,
            'loss_static_lane_dir': loss_dir * self.loss_weight_dir,
        }
        # TensorBoard 分项（仅 use_conf_dice 时写入）
        if loss_conf_focal is not None:
            losses['loss_static_lane_conf_focal'] = (
                loss_conf_focal * self.loss_weight_conf)
        if loss_conf_dice is not None:
            losses['loss_static_lane_conf_dice'] = (
                loss_conf_dice * self.conf_dice_weight * self.loss_weight_conf)
        return losses
