# Copyright (c) OpenMMLab. All rights reserved.
# =============================================================================
# 【阅读顺序第7步】FreeAnchor3DHead: 无监督anchor匹配的3D检测头
#
# 继承关系: FreeAnchor3DHead → Anchor3DHead → BaseDenseHead
#
# 核心思想（FreeAnchor 论文 https://arxiv.org/abs/1909.02466）：
#   传统方法：用 IoU 阈值把 anchor 硬性分为正/负样本，阈值附近的样本标签不稳定。
#   FreeAnchor：用概率软匹配，每个 GT box 维护一个 "bag of anchors"（前K个最近的
#               anchor），在 bag 内通过 MeanMax 聚合损失，让模型自己学习哪个
#               anchor 应该负责预测哪个 GT。
#
# 损失函数组成：
#   1. positive_bag_loss（正样本损失）：
#      对每个 GT box 的 bag，计算 P_cls × P_loc 的 MeanMax 后做 BCE
#      - P_cls = sigmoid(cls_score) → 分类概率
#      - P_loc = exp(-L_bbox) → 位置概率（回归损失越小，概率越高）
#      - MeanMax: 对 bag 内各 anchor 的概率做加权均值（权重=1/(1-P)，
#                  使高置信度 anchor 贡献更大）
#
#   2. negative_bag_loss（负样本损失）：
#      对不属于任何 GT bag 的 anchor，用 Focal Loss 压低其置信度
#      - P_neg = P_cls × (1 - P_box_belong)
#      其中 P_box_belong = max_i(P{anchor_j → gt_i}) 是 anchor 属于正样本的概率
#
# 与传统 AnchorHead 的区别：
#   - 传统 AnchorHead: IoU > 0.6 → 正样本，loss_cls + loss_bbox
#   - FreeAnchor: 无硬性阈值，通过端到端学习软匹配，更灵活
# =============================================================================
import torch
from mmcv.runner import force_fp32
from torch.nn import functional as F
from mmcv.runner import get_dist_info

from mmdet.core import multi_apply
from mmdet3d.core.bbox import bbox_overlaps_nearest_3d
from mmdet.models import HEADS
from .anchor3d_head import Anchor3DHead
from .train_mixins import get_direction_target
import ipdb


@HEADS.register_module()
class FreeAnchor3DHead(Anchor3DHead):
    r"""`FreeAnchor <https://arxiv.org/abs/1909.02466>`_ head for 3D detection.

    Note:
        This implementation is directly modified from the `mmdet implementation
        <https://github.com/open-mmlab/mmdetection/blob/master/mmdet/models/dense_heads/free_anchor_retina_head.py>`_.
        We find it also works on 3D detection with minor modification, i.e.,
        different hyper-parameters and a additional direction classifier.

    Args:
        pre_anchor_topk (int): 每个 GT box 的 bag 大小（选 top-K IoU 最近的 anchor）。
        bbox_thr (float): 饱和线性函数的 IoU 阈值（通常与 NMS IoU 阈值相同）。
        gamma (float): Focal loss 的 gamma 参数（负样本损失中使用）。
        alpha (float): Focal loss 的 alpha 参数（正/负样本损失的权重平衡）。
        kwargs (dict): 其余参数与 :class:`Anchor3DHead` 相同。
    """  # noqa: E501

    def __init__(self,
                 pre_anchor_topk=50,
                 bbox_thr=0.6,
                 gamma=2.0,
                 alpha=0.5,
                 init_cfg=None,
                 pos_loss_weight=1,
                 neg_loss_weight=1,
                 **kwargs):
        super().__init__(init_cfg=init_cfg, **kwargs)
        self.pre_anchor_topk = pre_anchor_topk
        self.bbox_thr = bbox_thr
        self.gamma = gamma
        self.alpha = alpha
        self.pos_loss_weight = pos_loss_weight
        self.neg_loss_weight = neg_loss_weight

    @force_fp32(apply_to=('cls_scores', 'bbox_preds', 'dir_cls_preds'))
    def loss(self,
             cls_scores,
             bbox_preds,
             dir_cls_preds,
             gt_bboxes,
             gt_labels,
             input_metas,
             gt_bboxes_ignore=None):
        """计算 FreeAnchor 损失（正样本袋损失 + 负样本袋损失）。

        整体流程：
        1. 生成所有 anchor（在 BEV 100×100 特征图上铺设，共约 320000 个）
        2. 对每个 batch 中的每个样本：
           a. 解码预测框，计算预测框与 GT 的 IoU → object_box_iou [i, j]
           b. 计算软匹配概率 P{anchor_j → gt_i} → object_box_prob [i, j]
           c. 对每个 GT box，选 top-K 个最近 anchor 构成 bag
           d. 在 bag 内用 MeanMax 计算正样本 bag 损失
        3. 计算负样本损失（压低不属于任何 bag 的 anchor 的置信度）

        Args:
            cls_scores (list[torch.Tensor]): 各 FPN 层的分类预测，shape [N, num_cls*num_anchor, H, W]
            bbox_preds (list[torch.Tensor]): 各层的回归预测，shape [N, box_code*num_anchor, H, W]
            dir_cls_preds (list[torch.Tensor]): 各层的方向预测，shape [N, 2*num_anchor, H, W]
            gt_bboxes (list[:obj:`BaseInstance3DBoxes`]): GT 3D 框列表。
            gt_labels (list[torch.Tensor]): GT 类别标签列表。
            input_metas (list[dict]): 输入 meta 信息（用于 anchor 生成）。

        Returns:
            dict:
                - positive_bag_loss: 正样本损失
                - negative_bag_loss: 负样本损失
        """
        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        assert len(featmap_sizes) == self.anchor_generator.num_levels

        # 【步骤1】生成 anchors：每个样本独立生成，shape [num_anchors, 9]
        # num_anchors = H × W × num_rotations × num_sizes ≈ 100×100×2×4 = 80000
        anchor_list = self.get_anchors(featmap_sizes, input_metas)
        anchors = [torch.cat(anchor) for anchor in anchor_list]

        # 【步骤2】重排预测张量：[N, num_cls*A, H, W] → [N, H*W*A, num_cls]
        cls_scores = [
            cls_score.permute(0, 2, 3, 1).reshape(
                cls_score.size(0), -1, self.num_classes)
            for cls_score in cls_scores
        ]
        bbox_preds = [
            bbox_pred.permute(0, 2, 3, 1).reshape(
                bbox_pred.size(0), -1, self.box_code_size)
            for bbox_pred in bbox_preds
        ]
        dir_cls_preds = [
            dir_cls_pred.permute(0, 2, 3,
                                 1).reshape(dir_cls_pred.size(0), -1, 2)
            for dir_cls_pred in dir_cls_preds
        ]

        # 合并所有 FPN 层 → [N, total_anchors, num_cls/box_code/2]
        cls_scores = torch.cat(cls_scores, dim=1)
        bbox_preds = torch.cat(bbox_preds, dim=1)
        dir_cls_preds = torch.cat(dir_cls_preds, dim=1)

        cls_prob = torch.sigmoid(cls_scores)  # 分类概率 P_cls [N, A, num_cls]
        box_prob = []      # 每个 anchor 属于正样本的概率 P{a_j ∈ A+}
        num_pos = 0        # 总 GT 数量（用于归一化损失）
        positive_losses = []

        # 【步骤3】逐样本计算正样本袋损失
        for _, (anchors_, gt_labels_, gt_bboxes_, cls_prob_, bbox_preds_,
                dir_cls_preds_) in enumerate(
                    zip(anchors, gt_labels, gt_bboxes, cls_prob, bbox_preds,
                        dir_cls_preds)):

            gt_bboxes_ = gt_bboxes_.tensor.to(anchors_.device)

            with torch.no_grad():
                # ---------------------------------------------------------------
                # 【计算软匹配概率 P{a_j → b_i}】
                # ---------------------------------------------------------------
                # 解码预测框（anchor + delta → 绝对坐标）
                pred_boxes = self.bbox_coder.decode(anchors_, bbox_preds_)

                # IoU 矩阵: shape [num_gt, num_anchors]
                # 用"最近邻 3D IoU"（只看 BEV 平面 IoU，忽略高度）
                object_box_iou = bbox_overlaps_nearest_3d(gt_bboxes_, pred_boxes)

                # 软匹配概率（饱和线性函数）：
                #   t1 = bbox_thr（例如 0.5）
                #   t2 = max IoU per GT（每行最大值，至少比 t1 大一点点）
                #   P{a_j → b_i} = clamp((IoU_ij - t1) / (t2 - t1), 0, 1)
                # 含义：IoU < t1 → 0（完全不匹配），IoU ≥ t2 → 1（完全匹配）
                t1 = self.bbox_thr
                t2 = object_box_iou.max(
                    dim=1, keepdim=True).values.clamp(min=t1 + 1e-12)
                object_box_prob = ((object_box_iou - t1) / (t2 - t1)).clamp(
                    min=0, max=1)  # shape [num_gt, num_anchors]

                # ---------------------------------------------------------------
                # 【计算每个 anchor 属于正样本的概率 P{a_j ∈ A+}】
                # 思路：取各 GT 对该 anchor 的最大 box_prob
                # ---------------------------------------------------------------
                gt_labels_ = gt_labels_.reshape(-1)
                num_obj = gt_labels_.size(0)
                # indices: shape [2, num_gt]，用于构建稀疏张量 [num_gt, num_cls, num_anchors]
                indices = torch.stack(
                    [torch.arange(num_obj).type_as(gt_labels_), gt_labels_],
                    dim=0)

                # 稀疏张量：只在 GT 对应的类别通道有值
                object_cls_box_prob = torch.sparse_coo_tensor(
                    indices, object_box_prob)

                # 等效于 torch.sparse.max(object_cls_box_prob, dim=0).t()
                # 但 PyTorch 1.x 不支持稀疏 max，用以下方式代替：
                # start
                box_cls_prob = torch.sparse.sum(
                    object_cls_box_prob, dim=0).to_dense()

                indices = torch.nonzero(box_cls_prob, as_tuple=False).t_()
                if indices.numel() == 0:
                    image_box_prob = torch.zeros(
                        anchors_.size(0),
                        self.num_classes).type_as(object_box_prob)
                else:
                    nonzero_box_prob = torch.where(
                        (gt_labels_.unsqueeze(dim=-1) == indices[0]),
                        object_box_prob[:, indices[1]],
                        torch.tensor(
                            [0]).type_as(object_box_prob)).max(dim=0).values

                    # image_box_prob[j, c] = max_i P{a_j → b_i} (for class c)
                    image_box_prob = torch.sparse_coo_tensor(
                        indices.flip([0]),
                        nonzero_box_prob,
                        size=(anchors_.size(0), self.num_classes)).to_dense()
                # end
                box_prob.append(image_box_prob)  # [num_anchors, num_cls]

            # ---------------------------------------------------------------
            # 【构建 bag 并计算正样本损失】
            # 每个 GT box 对应 top-K（pre_anchor_topk=25）个最近 anchor
            # ---------------------------------------------------------------
            match_quality_matrix = bbox_overlaps_nearest_3d(
                gt_bboxes_, anchors_)  # [num_gt, num_anchors]
            _, matched = torch.topk(
                match_quality_matrix,
                self.pre_anchor_topk,  # 选 top-25 anchor 构成 bag
                dim=1,
                sorted=False)
            del match_quality_matrix

            # matched_cls_prob: P_{ij}^{cls} = cls_prob[anchor_j, class_i]
            # shape [num_gt, pre_anchor_topk]
            matched_cls_prob = torch.gather(
                cls_prob_[matched], 2,
                gt_labels_.view(-1, 1, 1).repeat(1, self.pre_anchor_topk,
                                                 1)).squeeze(2)

            # matched_box_prob: P_{ij}^{loc} = exp(-L_bbox)（位置损失越小，概率越高）
            matched_anchors = anchors_[matched]
            matched_object_targets = self.bbox_coder.encode(
                matched_anchors,
                gt_bboxes_.unsqueeze(dim=1).expand_as(matched_anchors))

            # 加入方向分类损失（消除 180 度歧义）
            loss_dir = None
            if self.use_direction_classifier:
                matched_dir_targets = get_direction_target(
                    matched_anchors,
                    matched_object_targets,
                    self.dir_offset,
                    one_hot=False)
                loss_dir = self.loss_dir(
                    dir_cls_preds_[matched].transpose(-2, -1),
                    matched_dir_targets,
                    reduction_override='none')

            # 回归损失（用 sin 差消除角度周期性）
            if self.diff_rad_by_sin:
                pos_preds, matched_object_targets = \
                    self.add_sin_difference(
                        bbox_preds_[matched], matched_object_targets)
            bbox_weights = matched_anchors.new_ones(matched_anchors.size())
            code_weight = self.train_cfg.get('code_weight', None)
            if code_weight:
                bbox_weights = bbox_weights * bbox_weights.new_tensor(
                    code_weight)
            loss_bbox = self.loss_bbox(
                pos_preds,
                matched_object_targets,
                bbox_weights,
                reduction_override='none').sum(-1)

            if loss_dir is not None:
                loss_bbox += loss_dir
            # P_{ij}^{loc} = exp(-L_bbox)：回归损失越小，位置概率越高
            matched_box_prob = torch.exp(-loss_bbox)

            # positive_losses: {-log( MeanMax(P_{ij}^{cls} × P_{ij}^{loc}) )}
            num_pos += len(gt_bboxes_)
            positive_losses.append(self.positive_bag_loss(matched_cls_prob, matched_box_prob))

        # 正样本损失：对所有 GT 的 bag 损失求和，除以总 GT 数
        positive_loss = torch.cat(positive_losses).sum() / max(1, num_pos)

        # box_prob: P{a_j ∈ A+}，shape [N, num_anchors, num_cls]
        box_prob = torch.stack(box_prob, dim=0)

        # 负样本损失：对所有 anchor 的负样本 Focal Loss，除以 (num_pos × top-K)
        negative_loss = self.negative_bag_loss(cls_prob, box_prob).sum() / max(
            1, num_pos * self.pre_anchor_topk)

        losses = {
            'positive_bag_loss': positive_loss * self.pos_loss_weight,
            'negative_bag_loss': negative_loss * self.neg_loss_weight
        }
        return losses

    def positive_bag_loss(self, matched_cls_prob, matched_box_prob):
        """计算正样本袋损失（MeanMax BCE）。

        核心公式：
            P_ij = P_cls × P_loc
            weight_ij = 1 / (1 - P_ij)  （高置信度 anchor 权重更大）
            weight_ij = normalize(weight_ij)  （每行归一化为和=1）
            bag_prob_i = sum_j(weight_ij × P_ij)  （加权均值，近似 max）
            loss = alpha × BCE(bag_prob_i, 1)  （期望 bag 中存在预测概率为1的anchor）

        Args:
            matched_cls_prob (torch.Tensor): 每个 bag 中 anchor 的分类概率，
                shape [num_gt, pre_anchor_topk]
            matched_box_prob (torch.Tensor): 每个 bag 中 anchor 的位置概率，
                shape [num_gt, pre_anchor_topk]

        Returns:
            torch.Tensor: 每个 GT box 的正样本损失，shape [num_gt]
        """
        matched_prob = matched_cls_prob * matched_box_prob  # P_ij = P_cls × P_loc
        weight = 1 / torch.clamp(1 - matched_prob, 1e-12, None)  # 接近1的anchor权重更大
        weight /= weight.sum(dim=1).unsqueeze(dim=-1)  # 归一化，每行和为1
        bag_prob = (weight * matched_prob).sum(dim=1)  # 加权均值（软最大值）
        bag_prob = bag_prob.clamp(0, 1)

        return self.alpha * F.binary_cross_entropy(
            bag_prob, torch.ones_like(bag_prob), reduction='none')

    def negative_bag_loss(self, cls_prob, box_prob):
        """计算负样本损失（Focal Loss 变体）。

        核心公式：
            P_neg = P_cls × (1 - P_box_belong)
            loss = (1-alpha) × P_neg^gamma × BCE(P_neg, 0)

        含义：
            - P_cls: anchor 对任意类别的分类概率
            - P_box_belong: anchor 属于某个 GT box 正样本 bag 的概率
            - P_neg: anchor 不属于正样本 bag 且有高置信度的异常情况
            - Focal Loss 下调简单样本（P_neg 接近0）的权重，聚焦困难样本

        Args:
            cls_prob (torch.Tensor): 所有 anchor 的分类概率，shape [N, num_anchors, num_cls]
            box_prob (torch.Tensor): 每个 anchor 属于正样本的概率，shape [N, num_anchors, num_cls]

        Returns:
            torch.Tensor: 负样本损失，shape [N, num_anchors, num_cls]
        """
        prob = cls_prob * (1 - box_prob)  # 错误的高置信度预测概率
        prob = prob.clamp(0, 1)

        negative_bag_loss = prob**self.gamma * F.binary_cross_entropy(
            prob, torch.zeros_like(prob), reduction='none')

        return (1 - self.alpha) * negative_bag_loss
