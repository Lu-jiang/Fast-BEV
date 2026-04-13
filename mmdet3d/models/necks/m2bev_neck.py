# =============================================================================
# 【阅读顺序第6步】M2BevNeck: 3D体素特征 → 2D BEV特征图
#
# 核心职责：将 backproject 得到的 5D 体素特征压缩为 2D BEV 特征图
#
# 数据流：
#   输入: [N, C*T, X, Y, Z]  (C*T=64*4=256, X=Y=200, Z=4)
#     ↓ reshape/permute: 把 Z 维"拍平"到通道维
#   中间: [N, Z*C*T, X, Y]   (Z*C*T=4*256=1024, X=Y=200)
#     ↓ fuse Conv1x1: 1024 → 256 (通道压缩)
#     ↓ ResModule2D × 1 (残差特征提取)
#     ↓ stride=2 Conv3x3: 256 → 192, 200×200 → 100×100 (下采样)
#     ↓ ResModule2D × num_layers (深度特征提取)
#   输出: [N, 192, 100, 100]  (BEV特征图，送入检测头)
#
# 与 backbone/FPN 的区别：
#   - backbone/FPN 在图像空间处理 2D 特征
#   - M2BevNeck 在 BEV 空间处理 3D→2D 压缩后的特征
# =============================================================================
import os
from mmcv.cnn import ConvModule
from torch import nn
import torch.utils.checkpoint as cp

from mmdet.models import NECKS
from mmcv.runner import auto_fp16
import ipdb


class ResModule2D(nn.Module):
    """2D残差模块：两个 3×3 Conv + shortcut connection

    结构：
        x → Conv3x3+BN+ReLU → Conv3x3+BN → (+x) → ReLU → 输出
    通道数保持不变（in_channels == out_channels）。
    用于在 BEV 空间做局部特征精炼，不改变空间分辨率。
    """
    def __init__(self, n_channels, norm_cfg=dict(type='BN2d'), groups=1):
        super().__init__()
        self.conv0 = ConvModule(
            in_channels=n_channels,
            out_channels=n_channels,
            kernel_size=3,
            padding=1,
            groups=groups,
            conv_cfg=dict(type='Conv2d'),
            norm_cfg=norm_cfg,
            act_cfg=dict(type='ReLU', inplace=True))
        self.conv1 = ConvModule(
            in_channels=n_channels,
            out_channels=n_channels,
            kernel_size=3,
            padding=1,
            groups=groups,
            conv_cfg=dict(type='Conv2d'),
            norm_cfg=norm_cfg,
            act_cfg=None)  # 最后一个 conv 不加 ReLU（加在残差相加之后）
        self.activation = nn.ReLU(inplace=True)

    @auto_fp16()
    def forward(self, x):
        """Forward function.

        Args:
            x (torch.Tensor): of shape (N, C, N_x, N_y, N_z).

        Returns:
            torch.Tensor: 5d feature map.
        """
        identity = x
        x = self.conv0(x)
        x = self.conv1(x)
        x = identity + x   # 残差相加
        x = self.activation(x)
        return x


@NECKS.register_module()
class M2BevNeck(nn.Module):
    """Neck for M2BEV: 将 3D 体素特征压缩为 2D BEV 特征图。

    关键思路：
        把 Z 维（高度）直接拼接到通道维，使 5D 变成 4D，
        然后用 2D 卷积在 BEV 平面上继续提取特征。
        这比 3D 卷积计算量更小，效果相当。

    配置参数（来自 config 文件）：
        in_channels=256   (= 64 FPN通道 × 4 Z层)
        out_channels=192
        num_layers=2      (ResModule2D 的重复次数)
        stride=2          (将 200×200 → 100×100)
        fuse=dict(in_channels=64*4*4, out_channels=64*4)
                          (先用 1×1 Conv 从 1024 → 256 再送入后续模块)
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_layers=2,
                 norm_cfg=dict(type='BN2d'),
                 stride=2,
                 is_transpose=True,
                 fuse=None,
                 with_cp=False):
        super().__init__()

        self.is_transpose = is_transpose
        self.with_cp = with_cp
        for i in range(3):
            print('neck transpose: {}'.format(is_transpose))

        # fuse: 1×1 卷积，将 Z*C*T 个通道压缩为 in_channels
        # 例：64×4×4=1024 → 256（先合并4个Z层再进后续卷积）
        if fuse is not None:
            self.fuse = nn.Conv2d(fuse["in_channels"], fuse["out_channels"], kernel_size=1)
        else:
            self.fuse = None

        # 构建主干网络序列：
        # [ResModule2D] + [stride Conv: in→out] + [ResModule2D + Conv] × num_layers
        model = nn.ModuleList()
        model.append(ResModule2D(in_channels, norm_cfg))   # BEV空间残差提取（分辨率不变）
        model.append(ConvModule(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=stride,        # stride=2: 200×200 → 100×100（下采样）
                padding=1,
                conv_cfg=dict(type='Conv2d'),
                norm_cfg=norm_cfg,
                act_cfg=dict(type='ReLU', inplace=True)))
        for i in range(num_layers):
            model.append(ResModule2D(out_channels, norm_cfg))
            model.append(ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,             # stride=1: 分辨率不变，只精炼特征
                padding=1,
                conv_cfg=dict(type='Conv2d'),
                norm_cfg=norm_cfg,
                act_cfg=dict(type='ReLU', inplace=True)))
        self.model = nn.Sequential(*model)

    @auto_fp16()
    def forward(self, x):
        """将 5D 体素特征 → 2D BEV 特征图。

        Args:
            x (torch.Tensor): shape [N, C*T, X, Y, Z]
                N=batch_size, C*T=256(FPN通道64×4帧), X=Y=200, Z=4

        Returns:
            list[torch.Tensor]: [shape [N, C_out, Y, X] 或 [N, C_out, X, Y]]
                is_transpose=True 时返回转置版（Y轴在前，匹配检测头的anchor顺序）
        """

        def _inner_forward(x):
            out = self.model.forward(x)
            return out

        # -----------------------------------------------------------------------
        # 【关键步骤】Z 维拍平：5D → 4D
        # -----------------------------------------------------------------------
        if bool(os.getenv("DEPLOY", False)):
            # 部署模式：输入格式不同
            N, X, Y, Z, C = x.shape
            x = x.reshape(N, X, Y, Z*C).permute(0, 3, 1, 2)
        else:
            # 训练/测试模式：
            # [N, C*T, X, Y, Z] → permute → [N, X, Y, Z, C*T]
            # → reshape → [N, X, Y, Z*C*T]
            # → permute → [N, Z*C*T, X, Y]
            # 结果：Z=4层拼接到通道维，空间维保持 (X=200, Y=200)
            N, C, X, Y, Z = x.shape
            x = x.permute(0, 2, 3, 4, 1).reshape(N, X, Y, Z*C).permute(0, 3, 1, 2)

        # fuse 1×1 卷积压缩通道（Z*C*T=1024 → in_channels=256）
        if self.fuse is not None:
            x = self.fuse(x)

        # gradient checkpoint 节省显存（训练时可选）
        if self.with_cp and x.requires_grad:
            x = cp.checkpoint(_inner_forward, x)
        else:
            x = _inner_forward(x)

        if self.is_transpose:
            # Anchor3DHead 的 anchor 顺序是 (y, x)，所以转置最后两维
            return [x.transpose(-1, -2)]
        else:
            return [x]
