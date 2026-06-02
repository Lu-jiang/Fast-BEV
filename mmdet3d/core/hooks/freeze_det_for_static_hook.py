# -*- coding: utf-8 -*-
"""
训练 Hook：按 epoch 冻结 / 解冻检测头，或全程冻结 det / backbone。

典型用法（见 config custom_hooks）：
  - 一阶段：freeze_epochs=5，前 5 epoch 只训 static，第 6 epoch 起 det 参与更新
  - 二阶段微调：freeze_forever=True，bbox_head 全程 requires_grad=False

注意：冻结只阻止优化器更新参数；若仍计算 det loss，梯度仍会回传到 backbone。
二阶段需配合 model.train_static_only=True 关闭 det loss（见 FastBEV）。
"""
from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class FreezeDetForStaticHook(Hook):
    """
    通过设置 requires_grad 冻结指定子模块。

    参数：
        freeze_epochs: 前多少个 epoch 冻结 bbox_head（从 0 计，不含该 epoch 则解冻）
        freeze_forever: True 时 bbox_head 全程不更新（二阶段 static-only 微调）
        freeze_backbone: True 时 backbone 全程不更新（仅训 neck + static_head 时用）
    """

    def __init__(self, freeze_epochs=5, freeze_forever=False, freeze_backbone=False):
        # 一阶段默认 5：与 config 注释「前 5 epoch 冻结 det」一致
        self.freeze_epochs = int(freeze_epochs)
        # 二阶段 static-only：设为 True，忽略 freeze_epochs 的解冻逻辑
        self.freeze_forever = bool(freeze_forever)
        # 可选：连 ImageNet backbone 一起冻住，只微调 BEV neck + static_head
        self.freeze_backbone = bool(freeze_backbone)

    def _model(self, runner):
        """DDP 时真实模型在 .module 下。"""
        m = runner.model
        return m.module if hasattr(m, 'module') else m

    def _set_module_grad(self, module, enabled):
        """统一开关某个 nn.Module 下所有 Parameter 的 requires_grad。"""
        if module is None:
            return
        for p in module.parameters():
            p.requires_grad = enabled

    def _set_bbox_head_grad(self, model, enabled):
        """FreeAnchor3DHead：检测分支。"""
        self._set_module_grad(getattr(model, 'bbox_head', None), enabled)

    def _set_backbone_grad(self, model, enabled):
        """ResNet 等 2D backbone。"""
        self._set_module_grad(getattr(model, 'backbone', None), enabled)

    def before_run(self, runner):
        """训练开始前先冻住 det（及可选 backbone），避免第 0 epoch 误更新。"""
        model = self._model(runner)
        self._set_bbox_head_grad(model, False)
        if self.freeze_backbone:
            self._set_backbone_grad(model, False)

    def before_train_epoch(self, runner):
        """每个 epoch 开头根据策略刷新冻结状态（DDP 每卡都会执行）。"""
        epoch = runner.epoch  # 从 0 开始
        if self.freeze_forever:
            # 二阶段：det 永远不训
            bbox_enabled = False
        else:
            # 一阶段：epoch >= freeze_epochs 时解冻 det，例如 freeze_epochs=5 → 第 6 个 epoch 起训 det
            bbox_enabled = epoch >= self.freeze_epochs
        model = self._model(runner)
        self._set_bbox_head_grad(model, bbox_enabled)
        if self.freeze_backbone:
            # 每 epoch 重申一次，防止被其它代码改回 requires_grad=True
            self._set_backbone_grad(model, False)
        if runner.logger is not None:
            bbox_state = 'train' if bbox_enabled else 'frozen'
            bb_state = 'frozen' if self.freeze_backbone else 'train'
            extra = ' (forever)' if self.freeze_forever else (
                f' (unfreeze after {self.freeze_epochs} epochs)')
            runner.logger.info(
                f'[FreezeDetForStaticHook] epoch={epoch + 1} '
                f'bbox_head={bbox_state}{extra} backbone={bb_state}')
