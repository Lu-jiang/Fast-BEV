# Copyright (c) OpenMMLab. All rights reserved.
try:
    from mmcv.ops import (RoIAlign, SigmoidFocalLoss, get_compiler_version,
                          get_compiling_cuda_version, nms, roi_align,
                          sigmoid_focal_loss)
except ImportError:
    RoIAlign = SigmoidFocalLoss = get_compiler_version = None
    get_compiling_cuda_version = nms = roi_align = sigmoid_focal_loss = None

try:
    from .ball_query import ball_query
except ImportError:
    ball_query = None

try:
    from .furthest_point_sample import (Points_Sampler, furthest_point_sample,
                                        furthest_point_sample_with_dist)
except ImportError:
    Points_Sampler = furthest_point_sample = furthest_point_sample_with_dist = None

try:
    from .gather_points import gather_points
except ImportError:
    gather_points = None

try:
    from .group_points import (GroupAll, QueryAndGroup, group_points,
                               grouping_operation)
except ImportError:
    GroupAll = QueryAndGroup = group_points = grouping_operation = None

try:
    from .interpolate import three_interpolate, three_nn
except ImportError:
    three_interpolate = three_nn = None

try:
    from .knn import knn
except ImportError:
    knn = None

from .norm import NaiveSyncBatchNorm1d, NaiveSyncBatchNorm2d

try:
    from .paconv import PAConv, PAConvCUDA, assign_score_withk
except ImportError:
    PAConv = PAConvCUDA = assign_score_withk = None

try:
    from .pointnet_modules import (PAConvCUDASAModule, PAConvCUDASAModuleMSG,
                                   PAConvSAModule, PAConvSAModuleMSG,
                                   PointFPModule, PointSAModule, PointSAModuleMSG,
                                   build_sa_module)
except ImportError:
    PAConvCUDASAModule = PAConvCUDASAModuleMSG = PAConvSAModule = None
    PAConvSAModuleMSG = PointFPModule = PointSAModule = PointSAModuleMSG = None
    build_sa_module = None

try:
    from .roiaware_pool3d import (RoIAwarePool3d, points_in_boxes_batch,
                                  points_in_boxes_cpu, points_in_boxes_gpu)
except ImportError:
    RoIAwarePool3d = points_in_boxes_batch = points_in_boxes_cpu = points_in_boxes_gpu = None

try:
    from .sparse_block import (SparseBasicBlock, SparseBottleneck,
                               make_sparse_convmodule)
except ImportError:
    SparseBasicBlock = SparseBottleneck = make_sparse_convmodule = None

try:
    from .voxel import DynamicScatter, Voxelization, dynamic_scatter, voxelization
except ImportError:
    DynamicScatter = Voxelization = dynamic_scatter = voxelization = None

__all__ = [
    'nms', 'soft_nms', 'RoIAlign', 'roi_align', 'get_compiler_version',
    'get_compiling_cuda_version', 'NaiveSyncBatchNorm1d',
    'NaiveSyncBatchNorm2d', 'batched_nms', 'Voxelization', 'voxelization',
    'dynamic_scatter', 'DynamicScatter', 'sigmoid_focal_loss',
    'SigmoidFocalLoss', 'SparseBasicBlock', 'SparseBottleneck',
    'RoIAwarePool3d', 'points_in_boxes_gpu', 'points_in_boxes_cpu',
    'make_sparse_convmodule', 'ball_query', 'knn', 'furthest_point_sample',
    'furthest_point_sample_with_dist', 'three_interpolate', 'three_nn',
    'gather_points', 'grouping_operation', 'group_points', 'GroupAll',
    'QueryAndGroup', 'PointSAModule', 'PointSAModuleMSG', 'PointFPModule',
    'points_in_boxes_batch', 'get_compiler_version', 'assign_score_withk',
    'get_compiling_cuda_version', 'Points_Sampler', 'build_sa_module',
    'PAConv', 'PAConvCUDA', 'PAConvSAModuleMSG', 'PAConvSAModule',
    'PAConvCUDASAModule', 'PAConvCUDASAModuleMSG'
]
