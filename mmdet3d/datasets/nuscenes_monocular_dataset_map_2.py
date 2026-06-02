# -*- coding: utf-8 -*-
"""
================================================================================
nuScenes 数据集 + BEV 静态 map 监督（训练流程第 4 步）
================================================================================

【本文件在训练链路中的位置】
  run_dlc.sh → train.py → build_dataset → 本类 → pipeline → FastBEV → StaticLaneHead

【核心职责】
  在 get_data_info() 里，根据 sample_token 在线生成 gt_bev_seg，供静态车道线 Head 训练。

【gt_bev_seg 字段名历史说明 —— 重要】
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 改造前（Fast-BEV / M2BEV 原始设计）                                      │
  │   shape: [200, 200, 2]                                                  │
  │   ch0 = road mask（可行驶区域，drivable_area 多边形填充）                 │
  │   ch1 = lane mask（road_divider + lane_divider 合并画线）                 │
  │   用途：seg_head（mmseg FCNHead）做 BEV 语义分割，类似 BEVFormer/LSS 分割   │
  │   loss：CrossEntropy / Dice，评估 road IoU + lane IoU                    │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ 改造后（当前 StaticLaneHead 方案）                                        │
  │   shape: [200, 200, 7]                                                  │
  │   ch0=conf, ch1-2=线型, ch3-4=offset, ch5-6=dir                         │
  │   用途：StaticLaneHead 四分支回归（见 static_lane_head.py）               │
  │   字段名仍叫 gt_bev_seg，避免改 pipeline / Collect3D 多处代码              │
  └─────────────────────────────────────────────────────────────────────────┘

【数据来源】
  nuScenes 原生数据没有「每帧车道线像素标注」；
  这里用的是 nuScenes HD Map（lane_divider / road_divider 矢量线），
  根据 ego pose 投影到 BEV 网格，属于 map 弱监督（与 MapTR 同源，监督形式不同）。

【在线计算触发点】
  __getitem__ → prepare_train_data → get_data_info → _get_map_by_sample_token
  每个 sample 训练时都会算一次，首 epoch data_time 会偏大，属正常现象。

详细对比文档见：docs/GT_BEV_SEG_EXPLAIN.md

【死代码 / 无效路径清单】（当前 config：seg_head=None，static_head=StaticLaneHead）
  下列逻辑仍会执行、占用 CPU，但结果不进入训练 loss；后续可删或加 if self.enable_legacy_seg_gt 开关。

  | 位置 | 符号 | 状态 | 说明 |
  |------|------|------|------|
  | __init__ | dbound | 死 | 定义后未使用 |
  | __init__ | lane_thickness | 死 | 仅下方 cv2.polylines 用，polylines 不进 gt_bev_seg |
  | __init__ | print×5 lane thickness | 死 | 调试输出，可删 |
  | _get_map… | bev_seg_gt_road + fillPoly | 死 | 旧 road mask；7 通道 return 不含 |
  | _get_map… | if 'road' in ['road','lane'] | 恒真 | 历史写法，整块 road 为死代码 |
  | _get_map… | coord_transform + line | 死 | 整数折线仅给 polylines，训练不用 |
  | _get_map… | cv2.polylines → *_lane/road_divider | 死 | ~1m 宽带 mask；与 conf 稀疏点无关 |
  | _get_map… | flip(bev_seg_gt_road/lane_divider…) | 死 | 翻转的是未输出的 mask |
  | evaluate | eval_seg 分支 | 默认死 | 需模型输出 bev_seg；且 GT 按 ch0=road,ch1=lane 解析，与 7 通道不兼容 |
  | evaluate_bev | 整函数 | 默认死 | 仅 eval_seg 调用 |
  | 父类 show | bev_seg_gt[...,0/1] | 默认死 | vis_mode 时把 7 通道当 road/lane 上色，语义错误 |

  【有效路径 —— StaticLaneHead 训练/评估】
  | 位置 | 符号 | 状态 |
  |------|------|------|
  | get_data_info | gt_bev_seg = _get_map… | 有效 |
  | _get_map… | coord_transform_float + line_float | 有效 |
  | _get_map… | _paint_lane_geom_targets | 有效 | 唯一写入 conf/type/offset/dir |
  | _get_map… | flip(lane_conf/type/offset/dir) | 有效 |
  | _get_map… | concat → return bev_seg_gt [H,W,7] | 有效 |
  | evaluate | eval_static + evaluate_static | 有效 |
================================================================================
"""
import os
import os.path as osp

import numpy as np
from mmdet.datasets import DATASETS
from .nuscenes_monocular_dataset import NuScenesMultiViewDataset
import mmcv
import cv2  # fillPoly / polylines 仅死代码路径；有效 GT 不依赖 OpenCV 画线
from nuscenes.nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap
from pyquaternion import Quaternion
try:
    from tools.data_converter.nuscenes_converter import get_2d_boxes  # 仅 with_box2d=True
except:
    print('import error')

import ipdb  # 【调试遗留】训练不使用


@DATASETS.register_module()
class NuScenesMultiView_Map_Dataset2(NuScenesMultiViewDataset):
    """
    nuScenes 多视角时序数据集 + BEV map GT。

    继承 NuScenesMultiViewDataset，额外能力：
      - 加载 nuScenes map API（4 个城市地图）
      - 在线生成 gt_bev_seg（7 通道静态监督）
      - 可选 with_box2d：6 路相机 2D 检测框

    config 中对应：
      dataset_type = 'NuScenesMultiView_Map_Dataset2'
    """

    def __init__(self,
                 with_box2d=False,
                 version='v1.0-trainval',
                 enable_legacy_seg_gt=False,
                 cache_gt_bev_seg=True,
                 gt_bev_seg_cache_max=2048,
                 bev_xbound=None,
                 bev_ybound=None,
                 bev_zbound=None,
                 gt_bev_seg_dir=None,
                 # static-only 训练时 bbox_head 冻结，nuScenes det 评估会报 Invalid box type
                 evaluate_det=True,
                 **kwargs):
        # ── 1. 初始化父类：读取 pkl、相机路径、3D 框标注等 ──
        super().__init__(**kwargs)
        self.version = version
        # 旧版 fillPoly / cv2.polylines（2 通道 seg mask）默认关闭：
        # 折线坐标常越出 [0,200)，OpenCV 会写坏相邻 lane_conf 等数组，导致 7 通道 GT 全 0。
        self.enable_legacy_seg_gt = enable_legacy_seg_gt
        # 按 sample_token 缓存在线 GT，避免每个 epoch 重复扫整张 HD map（显著降低 data_time）
        self.cache_gt_bev_seg = cache_gt_bev_seg
        self.gt_bev_seg_cache_max = int(gt_bev_seg_cache_max)
        self._gt_bev_seg_cache = {}
        self.gt_bev_seg_dir = gt_bev_seg_dir
        if self.gt_bev_seg_dir is not None:
            if not osp.isabs(self.gt_bev_seg_dir):
                self.gt_bev_seg_dir = osp.join(self.data_root, self.gt_bev_seg_dir)
            self.gt_bev_seg_dir = osp.abspath(self.gt_bev_seg_dir)
            if not osp.isdir(self.gt_bev_seg_dir):
                raise FileNotFoundError(
                    f'gt_bev_seg_dir not found: {self.gt_bev_seg_dir}')

        self.with_box2d = with_box2d
        self.evaluate_det = bool(evaluate_det)
        self._lazy_map_api = (
            self.gt_bev_seg_dir is None or self.enable_legacy_seg_gt)

        # ── 2. nuScenes map API（离线 GT 目录已配置时可跳过，显著加快训练启动）──
        if self._lazy_map_api:
            self.nusc = NuScenes(version=version, dataroot=self.data_root, verbose=False)
            self.scene2map = get_scene2map(self.nusc)
            self.maps = get_nusc_maps(map_folder=self.data_root)
        # ── 3. BEV 网格（config 可设非对称 bev_xbound / bev_ybound，单位米，格宽 0.5m）──
        # 默认对称 [-50,50]；量产示例：x 后25+前50 → 150 列，y 左右25 → 100 行
        xbound = bev_xbound if bev_xbound is not None else [-50, 50, 0.5]
        ybound = bev_ybound if bev_ybound is not None else [-50, 50, 0.5]
        zbound = bev_zbound if bev_zbound is not None else [-10, 10, 20.0]
        self.bev_xbound = xbound
        self.bev_ybound = ybound
        # 【死代码】dbound 为 LSS/深度范围遗留，本文件未使用
        dbound = [4.0, 45.0, 1.0]

        self.nx_cols = int((xbound[1] - xbound[0]) / xbound[2])
        self.nx_rows = int((ybound[1] - ybound[0]) / ybound[2])
        self.nx = np.array([
            self.nx_cols, self.nx_rows,
            (zbound[1] - zbound[0]) / zbound[2],
        ], dtype='int64')
        self.dx = np.array([xbound[2], ybound[2], zbound[2]])
        self.bx = np.array([
            xbound[0] + xbound[2] / 2.0,
            ybound[0] + ybound[2] / 2.0,
            zbound[0] + zbound[2] / 2.0,
        ])

        # 【死代码】lane_thickness 仅用于 cv2.polylines（enable_legacy_seg_gt=True 时）
        self.lane_thickness = 2

        if not self._lazy_map_api:
            self.nusc = None
            self.scene2map = {}
            self.maps = {}
            self._check_precomputed_meta()

        self.debug = False

    def _check_precomputed_meta(self):
        meta_path = osp.join(self.gt_bev_seg_dir, 'meta.json')
        if not osp.isfile(meta_path):
            return
        import json
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('nx_rows') is not None and int(meta['nx_rows']) != self.nx_rows:
            print(f'[WARN] precomputed nx_rows={meta["nx_rows"]} != dataset {self.nx_rows}')
        if meta.get('nx_cols') is not None and int(meta['nx_cols']) != self.nx_cols:
            print(f'[WARN] precomputed nx_cols={meta["nx_cols"]} != dataset {self.nx_cols}')

    def _ensure_map_api(self):
        """离线 GT 缺失回退在线生成时，延迟加载 nuScenes map。"""
        if self.nusc is not None:
            return
        self.nusc = NuScenes(
            version=self.version,
            dataroot=self.data_root, verbose=False)
        self.scene2map = get_scene2map(self.nusc)
        self.maps = get_nusc_maps(map_folder=self.data_root)

    @staticmethod
    def _safe_sample_token(sample_token):
        token = str(sample_token)
        if not token or '/' in token or '\\' in token or token in ('.', '..'):
            raise ValueError(f'invalid sample_token: {sample_token!r}')
        return token

    def _precomputed_gt_path(self, sample_token):
        token = self._safe_sample_token(sample_token)
        return osp.join(self.gt_bev_seg_dir, f'{token}.npz')

    def _load_precomputed_gt(self, sample_token):
        path = self._precomputed_gt_path(sample_token)
        if not osp.isfile(path):
            return None
        with np.load(path, allow_pickle=False) as z:
            if 'gt' not in z:
                raise KeyError(f'precomputed npz missing key "gt": {path}')
            gt = z['gt'].astype(np.float32)
        if gt.ndim != 3 or gt.shape[2] != 7:
            raise ValueError(
                f'precomputed GT must be [H,W,7], got {gt.shape} in {path}')
        if gt.shape[:2] != (self.nx_rows, self.nx_cols):
            raise ValueError(
                f'precomputed GT shape {gt.shape} != '
                f'({self.nx_rows}, {self.nx_cols}, 7) for {sample_token}')
        return gt

    def _get_gt_bev_seg_cached(self, sample_token):
        """读取/生成 7 通道 GT；缓存存副本，取出再 copy 避免 pipeline 增强污染缓存。"""
        if self.cache_gt_bev_seg and sample_token in self._gt_bev_seg_cache:
            return self._gt_bev_seg_cache[sample_token].copy()
        if self.gt_bev_seg_dir is not None:
            bev_seg_gt = self._load_precomputed_gt(sample_token)
            if bev_seg_gt is None:
                self._ensure_map_api()
                bev_seg_gt = self._get_map_by_sample_token(sample_token)
        else:
            bev_seg_gt = self._get_map_by_sample_token(sample_token)
        if self.cache_gt_bev_seg:
            if (self.gt_bev_seg_cache_max > 0
                    and len(self._gt_bev_seg_cache) >= self.gt_bev_seg_cache_max):
                self._gt_bev_seg_cache.pop(next(iter(self._gt_bev_seg_cache)))
            self._gt_bev_seg_cache[sample_token] = bev_seg_gt.copy()
        return bev_seg_gt.copy()

    def __getitem__(self, idx):
        """
        DataLoader 每次取样本的入口。

        训练模式：
          prepare_train_data → get_data_info（生成 gt_bev_seg）→ pipeline → 返回 dict
        若样本无效（如无 GT），随机换另一个 idx 重试。
        """
        if self.test_mode:
            return self.prepare_test_data(idx)
        while True:
            data = self.prepare_train_data(idx)
            if data is None:
                idx = self._rand_another(idx)
                continue
            return data

    def get_data_info(self, index):
        """
        组装单帧 data_info（在 pipeline 运行之前调用）。

        流程：
          1. 调父类 get_data_info → 图像路径、lidar2img、3D 框等
          2. 【静态 GT 关键步骤】_get_map_by_sample_token → 7 通道 gt_bev_seg
          3. 写入 ann_info['gt_bev_seg']，后续 LoadAnnotations3D(with_bev_seg=True) 会读取
        """
        data_info = super().get_data_info(index)
        sample_token = data_info['sample_idx']

        if 'ann_info' in data_info:
            # ──【静态监督生成】在线计算，非读盘缓存 ──
            # 变量名 bev_seg_gt 是历史习惯；返回值已是 7 通道，不是旧的 2 通道 road/lane
            data_info['ann_info']['gt_bev_seg'] = self._get_gt_bev_seg_cached(sample_token)
            data_info['ann_info']['bev_grid_bx'] = self.bx[:2].astype(np.float32)
            data_info['ann_info']['bev_grid_dx'] = self.dx[:2].astype(np.float32)

            # ── 可选：6 路相机 2D 框（当前 config with_box2d=True 时会走这里）──
            if self.with_box2d:
                camera_types = [
                    'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
                    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
                info = self.data_infos[index]
                gt_bboxes_mv, gt_labels_mv, gt_bboxes_ignore_mv = [], [], []
                for cam in camera_types:
                    gt_bboxes, gt_labels, gt_bboxes_ignore = [], [], []
                    coco_infos = get_2d_boxes(self.nusc,
                                              info['cams'][cam]['sample_data_token'],
                                              visibilities=['', '1', '2', '3', '4'],
                                              mono3d=False)
                    for coco_info in coco_infos:
                        if coco_info is None:
                            continue
                        elif coco_info.get('ignore', False):
                            continue
                        x1, y1, w, h = coco_info['bbox']
                        inter_w = max(0, min(x1 + w, 1600) - max(x1, 0))
                        inter_h = max(0, min(y1 + h, 900) - max(y1, 0))
                        if inter_w * inter_h == 0:
                            continue
                        if coco_info['area'] <= 0 or w < 1 or h < 1:
                            continue
                        if coco_info['category_id'] < 0 or coco_info['category_id'] > 9:
                            continue
                        bbox = [x1, y1, x1 + w, y1 + h]
                        if coco_info.get('iscrowd', False):
                            gt_bboxes_ignore.append(bbox)
                        else:
                            gt_bboxes.append(bbox)
                            gt_labels.append(coco_info['category_id'])

                    if gt_bboxes:
                        gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
                        gt_labels = np.array(gt_labels, dtype=np.int64)
                    else:
                        gt_bboxes = np.zeros((0, 4), dtype=np.float32)
                        gt_labels = np.array([], dtype=np.int64)

                    if gt_bboxes_ignore:
                        gt_bboxes_ignore = np.array(gt_bboxes_ignore, dtype=np.float32)
                    else:
                        gt_bboxes_ignore = np.zeros((0, 4), dtype=np.float32)

                    gt_bboxes_mv.append(gt_bboxes)
                    gt_labels_mv.append(gt_labels)
                    gt_bboxes_ignore_mv.append(gt_bboxes_ignore)

                data_info['ann_info']['bboxes'] = gt_bboxes_mv
                data_info['ann_info']['labels'] = gt_labels_mv
                data_info['ann_info']['bboxes_ignore'] = gt_bboxes_ignore_mv

        return data_info

    def coord_transform(self, pts, pose):
        """
        世界坐标系下的点 → BEV 网格 **整数** 坐标。

        【仅死代码路径调用】cv2.polylines / fillPoly（旧 2 通道分割 mask）。
        StaticLaneHead 训练使用 coord_transform_float + _paint_lane_geom_targets，不调用本函数。

        步骤：
          1. convert_points_to_local：平移到 ego、旋转到 ego 朝向
          2. (pts - bx) / dx：米 → 格索引（浮点再 round）
          3. 交换 x/y 列：对齐 OpenCV 的 (col, row) 习惯

        参数：
          pts  : [N, 2] 地图上的点（米，ego 系）
          pose : [tx, ty, cos_yaw, sin_yaw]
        返回：
          [N, 2] int32 网格坐标
        """
        pts = convert_points_to_local(pts, pose)
        pts = np.round((pts - self.bx[:2]) / self.dx[:2]).astype(np.int32)
        pts[:, [1, 0]] = pts[:, [0, 1]]
        return pts

    def coord_transform_float(self, pts, pose):
        """
        世界坐标 → BEV 网格 **浮点** 坐标（给 offset/dir 监督用）。

        与 coord_transform 相同，但不 round，保留亚像素信息。

        坐标约定（后续 _paint_lane_geom_targets 均用此约定）：
          p[0] = row 方向（对应 ego 平面 y，格索引）
          p[1] = col 方向（对应 ego 平面 x，格索引）
          每格物理尺寸 self.dx = [0.5, 0.5] m（xbound/ybound 均为 [-50,50,0.5]）

        格内偏移：
          offset_x = p[0] - round(p[0])   # 相对整数 row 的亚像素偏移，约 [-0.5, 0.5] 格
          offset_y = p[1] - round(p[1])   # 相对整数 col
        """
        pts = convert_points_to_local(pts, pose)
        pts = (pts - self.bx[:2]) / self.dx[:2]
        pts[:, [1, 0]] = pts[:, [0, 1]]
        return pts

    @staticmethod
    def _line_may_hit_bev(line_float, h, w, margin=2.0):
        """折线在 BEV 网格外则跳过，避免每帧遍历全城上千条线。"""
        if line_float.shape[0] < 2:
            return False
        r0, c0 = line_float[:, 0], line_float[:, 1]
        return not (
            r0.max() < -margin or r0.min() > h - 1 + margin
            or c0.max() < -margin or c0.min() > w - 1 + margin
        )

    def _paint_lane_geom_targets(self, line_geom, lane_conf, lane_type, lane_offset, lane_dir, type_id):
        """
        【唯一有效的 GT 写入函数】沿一条 HD Map 折线采样，向 BEV 刷入 7 通道中的几何监督。

        全文件仅此函数（加上面的 lane_* 数组）决定 StaticLaneHead 的 gt_bev_seg；
        cv2.polylines / fillPoly / bev_seg_gt_*_divider 等不参与训练。

        【重要】7 个值不是「一条线一个向量」，而是每个被线穿过的格子 (row,col) 各有一套；
        最终 _get_map_by_sample_token 里 concat 为 shape [H,W,7]。

        7 通道含义（与 StaticLaneHead 四分支一一对应）：
          ch0  lane_conf       该格是否有车道线（0/1）
          ch1  lane_divider    是否为车道分隔线（type_id=0 时置 1）
          ch2  road_divider    是否为道路边界线（type_id=1 时置 1）
          ch3  offset_x        p[0] - row，row 方向亚像素偏移（单位：格，×0.5m→米）
          ch4  offset_y        p[1] - col，col 方向亚像素偏移
          ch5  dir_sin         本段折线单位方向在 row 上的分量 u_row
          ch6  dir_cos         本段折线单位方向在 col 上的分量 u_col
          约束：dir_sin^2 + dir_cos^2 = 1

        【数值例子】折线段 p0=(100,50), p1=(102,53)（格坐标，非米）：
          delta = (2, 3), ||delta|| = sqrt(13) ≈ 3.606
          unit = (2/sqrt(13), 3/sqrt(13)) ≈ (0.555, 0.832)
          → 该段所有采样格共用 dir_sin≈0.555, dir_cos≈0.832

          取中点 p = (101.0, 51.5) → row=101, col=52：
            conf=1, lane_divider=1（若 type_id=0）
            offset_x = 101.0-101 = 0.0
            offset_y = 51.5-52  = -0.5  （线中心在格心 col 负方向半格，约 -0.25m）

        【dir_sin / dir_cos 与角度 θ】
          几何上一个方向只需一个 θ；这里存的是单位向量 (u_row, u_col)。
          若把 col 当 x 轴、row 当 y 轴：θ = atan2(dir_sin, dir_cos)。
          上例：θ = atan2(2,3) ≈ 56.3°。
          训练用 (sin,cos) 分量而非裸 θ，是为避免 θ 在 ±π 处不连续导致 L1 爆炸
          （例如真值 3.10、预测 -3.10 弧度几何同向，|Δθ|≈6.2，但向量 L1 很小）。
          推理：theta = np.arctan2(dir_sin, dir_cos)。

        【为何不只画 0/1 mask（旧 seg_head）】
          mask 只有 0.5m 栅格精度；offset 做亚像素中心线，dir 做走向/后处理连接。

        参数：
          line_geom   : [N,2] 浮点格坐标折线（coord_transform_float 输出）
          lane_*      : 整张 [H,W] 或 [H,W,2] 累积图（多条线会覆盖写入）
          type_id     : 0=lane_divider → ch1；1=road_divider → ch2
        """
        if line_geom.shape[0] < 2:
            return
        for idx in range(line_geom.shape[0] - 1):
            p0 = line_geom[idx]
            p1 = line_geom[idx + 1]
            delta = p1 - p0
            norm = np.linalg.norm(delta)
            if norm < 1e-6:
                continue
            # 地图顶点可能隔多格，按段长密采样避免断线（step ≈ 2*段长格数）
            step = max(int(np.ceil(norm * 2.0)), 1)
            unit = delta / norm
            # 命名 dir_sin/dir_cos：即单位方向 (u_row, u_col)，见 docstring 数值例
            dir_sin = float(unit[0])
            dir_cos = float(unit[1])
            for t in np.linspace(0.0, 1.0, step + 1):
                p = p0 + t * delta
                row = int(np.round(p[0]))
                col = int(np.round(p[1]))
                if row < 0 or row >= lane_conf.shape[0] or col < 0 or col >= lane_conf.shape[1]:
                    continue
                lane_conf[row, col] = 1.0
                lane_type[row, col, type_id] = 1.0
                # 线中心相对格整数坐标的偏移（非米；米 = 偏移格数 × 0.5）
                lane_offset[row, col, 0] = float(p[0] - row)
                lane_offset[row, col, 1] = float(p[1] - col)
                lane_dir[row, col, 0] = dir_sin
                lane_dir[row, col, 1] = dir_cos

    def _get_map_by_sample_token(self, sample_token):
        """
        【核心函数】从 nuScenes HD Map 生成 7 通道 BEV 静态监督。

        输入：sample_token（当前帧唯一 ID）
        输出：bev_seg_gt，numpy float32，shape [200, 200, 7]

        7 通道含义（最后一维 index，由 _paint_lane_geom_targets 写入）：
          [0] lane_conf        该格是否有线（0/1）
          [1] lane_divider     车道分隔线 one-hot
          [2] road_divider     道路边界 one-hot
          [3] offset_x         p[0]-row，row 向亚像素偏移（格）
          [4] offset_y         p[1]-col，col 向亚像素偏移（格）
          [5] dir_sin          切线单位向量 row 分量 u_row（见 _paint_lane_geom_targets 数值例）
          [6] dir_cos          切线单位向量 col 分量 u_col；θ=atan2(ch5,ch6)

        与旧版 2 通道的区别：
          旧版 return stack([road, lane], axis=-1)  → 给 seg_head 分割
          新版 return concat([conf, type, offset, dir]) → 给 StaticLaneHead

        ┌─ 有效输出（训练 / evaluate_static）────────────────────────────┐
        │  lane_conf, lane_type, lane_offset, lane_dir                    │
        │  ← 仅 _paint_lane_geom_targets 写入                             │
        │  ← 仅下面「步骤 5 有效分支」的 line_float 参与                   │
        └────────────────────────────────────────────────────────────────┘
        ┌─ 死代码（仍会跑，不进入 return，不影响 loss）──────────────────┐
        │  bev_seg_gt_road, bev_seg_gt_lane_divider, bev_seg_gt_road_divider │
        │  ← fillPoly / cv2.polylines / coord_transform(整数 line)      │
        └────────────────────────────────────────────────────────────────┘
        """
        # ── 1. 获取当前帧 ego 位姿（用于 map 全局坐标 → ego 局部坐标）──
        lidar_token = self.nusc.get('sample', sample_token)['data']['LIDAR_TOP']
        ego_pose_token = self.nusc.get('sample_data', lidar_token)['ego_pose_token']
        egopose = self.nusc.get('ego_pose', ego_pose_token)
        rot = Quaternion(egopose['rotation']).rotation_matrix
        rot = np.arctan2(rot[1, 0], rot[0, 0])
        pose = [egopose['translation'][0], egopose['translation'][1],
                np.cos(rot), np.sin(rot)]

        # ── 2. 初始化 ──
        bev_seg_gt_road = bev_seg_gt_lane_divider = bev_seg_gt_road_divider = None
        if self.enable_legacy_seg_gt:
            bev_seg_gt_road = np.zeros((self.nx_rows, self.nx_cols), dtype=np.float32)
            bev_seg_gt_lane_divider = np.zeros((self.nx_rows, self.nx_cols))
            bev_seg_gt_road_divider = np.zeros((self.nx_rows, self.nx_cols))
        # 【有效】StaticLaneHead 7 通道；shape [H,W]=[y格数, x格数]
        lane_conf = np.zeros((self.nx_rows, self.nx_cols), dtype=np.float32)
        lane_type = np.zeros((self.nx_rows, self.nx_cols, 2), dtype=np.float32)
        lane_offset = np.zeros((self.nx_rows, self.nx_cols, 2), dtype=np.float32)
        lane_dir = np.zeros((self.nx_rows, self.nx_cols, 2), dtype=np.float32)

        # ── 3. 定位该 scene 对应哪张城市 map ──
        scene_name = self.nusc.get('scene', self.nusc.get('sample', sample_token)['scene_token'])['name']
        map_name = self.scene2map[scene_name]
        nmap = self.maps[map_name]

        # ── 4.【死代码】可行驶区域 road mask（旧 seg_head）──
        if self.enable_legacy_seg_gt:
            records = getattr(nmap, 'drivable_area')
            for record in records:
                polygons = [nmap.extract_polygon(polygon_token) for polygon_token in record['polygon_tokens']]
                for poly in polygons:
                    ext = self.coord_transform(np.array(poly.exterior.coords), pose)
                    bev_seg_gt_road = cv2.fillPoly(bev_seg_gt_road, [ext], 1)
                    intes = [self.coord_transform(np.array(pi.coords), pose) for pi in poly.interiors]
                    bev_seg_gt_road = cv2.fillPoly(bev_seg_gt_road, intes, 0)

        # ── 5. 车道线矢量：lane_divider + road_divider ──
        for layer_name in ['lane_divider', 'road_divider']:
            records = getattr(nmap, layer_name)
            for record in records:
                line_geom = nmap.extract_line(record['line_token'])
                if line_geom.is_empty:
                    continue
                pts = np.array(line_geom.xy).T  # shapely LineString → [N,2] 全局坐标
                line_float = self.coord_transform_float(pts.astype(np.float32), pose)
                if not self._line_may_hit_bev(line_float, self.nx_rows, self.nx_cols):
                    continue
                type_id = 0 if layer_name == 'lane_divider' else 1
                if self.enable_legacy_seg_gt:
                    line = self.coord_transform(pts, pose)
                    mask = (bev_seg_gt_lane_divider if type_id == 0
                            else bev_seg_gt_road_divider)
                    mask = cv2.polylines(
                        mask, [line], isClosed=False,
                        color=1, thickness=self.lane_thickness)
                    if type_id == 0:
                        bev_seg_gt_lane_divider = mask
                    else:
                        bev_seg_gt_road_divider = mask
                self._paint_lane_geom_targets(
                    line_float, lane_conf, lane_type, lane_offset, lane_dir, type_id)

        # ── 6. 水平翻转：对齐 Fast-BEV ViewTransformer 的 BEV 特征坐标系 ──
        if self.enable_legacy_seg_gt:
            bev_seg_gt_road = np.flip(bev_seg_gt_road, axis=1).copy()
            bev_seg_gt_lane_divider = np.flip(bev_seg_gt_lane_divider, axis=1).copy()
            bev_seg_gt_road_divider = np.flip(bev_seg_gt_road_divider, axis=1).copy()
        # 【有效】翻转 7 通道训练真值
        lane_conf = np.flip(lane_conf, axis=1).copy()
        lane_type = np.flip(lane_type, axis=1).copy()
        lane_offset = np.flip(lane_offset, axis=1).copy()
        lane_dir = np.flip(lane_dir, axis=1).copy()
        lane_dir = lane_dir / (np.linalg.norm(lane_dir, axis=-1, keepdims=True) + 1e-6)

        # ── 7.【有效】拼接 7 通道 → pipeline 字段 gt_bev_seg ──
        # 不含 bev_seg_gt_road / *_lane_divider / *_road_divider（那些是死代码）
        # StaticLaneHead.loss 内会把 [200,200] 最近邻插值到 [100,100]（neck_3d 输出尺寸）
        bev_seg_gt = np.concatenate(
            [lane_conf[..., None], lane_type, lane_offset, lane_dir],
            axis=-1).astype(np.float32)

        return bev_seg_gt

    def evaluate(self, results, vis_mode=False, *args, **kwargs):
        """
        测试集评估入口（tools/test.py 调用）。

        支持三种结果并存：
          - eval_det    : 3D 检测 mAP（父类 NuScenes 协议）
          - eval_seg    : 旧版 seg_head 的 road/lane IoU（需 seg_head 输出 bev_seg）
          - eval_static : 新版 StaticLaneHead 的 conf/type/offset/dir 指标

        注意：eval_seg / evaluate_bev 为【死代码路径】（seg_head=None 时不触发；
        若强行开启，GT 仍按 ch0=road/ch1=lane 解析，与 7 通道不兼容）。
        """
        eval_seg = 'bev_seg' in results[0]  # 【死代码】需 results 含 bev_seg 且 config 开 seg_head
        eval_det = self.evaluate_det and ('boxes_3d' in results[0])
        eval_static = 'static_map' in results[0]
        assert eval_seg or eval_det or eval_static, (
            'evaluate: no eval_seg / eval_det / eval_static in results')

        new_bevseg_results = None
        new_det_results = None
        if eval_seg:
            new_bevseg_results = []
            new_bevseg_gts_road, new_bevseg_gts_lane = [], []
        if eval_static:
            new_static_results = []
            new_static_gts = []
        if eval_det:
            new_det_results = []

        for i in range(len(results)):
            if eval_det:
                box_type = type(results[i]['boxes_3d'])
                boxes_3d = results[i]['boxes_3d'].tensor
                boxes_3d = box_type(boxes_3d, box_dim=9, origin=(0.5, 0.5, 0)).convert_to(self.box_mode_3d)
                new_det_results.append(dict(
                    boxes_3d=boxes_3d,
                    scores_3d=results[i]['scores_3d'],
                    labels_3d=results[i]['labels_3d']))

            # ──【死代码】旧版 seg_head：road/lane mask IoU ──
            if eval_seg:
                assert results[i]['bev_seg'].shape[0] == 1
                seg_pred = results[i]['bev_seg'][0]
                seg_pred_road, seg_pred_lane = seg_pred[0], seg_pred[1]
                seg_pred_road = (seg_pred_road.sigmoid() > 0.5).int().data.cpu().numpy()
                seg_pred_lane = (seg_pred_lane.sigmoid() > 0.5).int().data.cpu().numpy()
                new_bevseg_results.append(dict(seg_pred_road=seg_pred_road,
                                               seg_pred_lane=seg_pred_lane))
                seg_gt_path = 'data/nuscenes/maps_bev_seg_gt_2class/'
                if not mmcv.is_filepath(seg_gt_path):
                    if i == 0:
                        print('### first time need generate bev seg map online ###')
                    sample_token = self.get_data_info(i)['sample_idx']
                    seg_gt = self._get_map_by_sample_token(sample_token)
                    # ⚠ 此处仍假设 ch0=road, ch1=lane；与当前 7 通道格式不兼容
                    seg_gt_road, seg_gt_lane = seg_gt[..., 0], seg_gt[..., 1]
                    mmcv.imwrite(seg_gt_road, seg_gt_path+'road/{}.png'.format(i), auto_mkdir=True)
                    mmcv.imwrite(seg_gt_lane, seg_gt_path+'lane/{}.png'.format(i), auto_mkdir=True)
                seg_gt_road = mmcv.imread(seg_gt_path+'road/{}.png'.format(i), flag='grayscale').astype('float64')
                seg_gt_lane = mmcv.imread(seg_gt_path+'lane/{}.png'.format(i), flag='grayscale').astype('float64')
                new_bevseg_gts_road.append(seg_gt_road)
                new_bevseg_gts_lane.append(seg_gt_lane)

            # ──【有效】StaticLaneHead：conf/type/offset/dir 指标 ──
            if eval_static:
                static_pred = results[i]['static_map']
                static_dict = dict(
                    lane_conf=static_pred['lane_conf'][0, 0].detach().cpu().numpy(),
                    lane_type=static_pred['lane_type'][0].detach().cpu().numpy(),
                    lane_offset=static_pred['lane_offset'][0].detach().cpu().numpy(),
                    lane_dir=static_pred['lane_dir'][0].detach().cpu().numpy(),
                )
                new_static_results.append(static_dict)
                sample_token = self.get_data_info(i)['sample_idx']
                new_static_gts.append(self._get_gt_bev_seg_cached(sample_token))

        if vis_mode:
            # 【注意】父类 show 把 gt_bev_seg[...,0/1] 当 road/lane 上色，对 7 通道语义错误，仅适合作图参考
            print('### vis nus test data ###')
            self.show(new_det_results, 'figs/test', bev_seg_results=new_bevseg_results, thr=0.3, fps=3)
            print('### finish vis ###')
            exit()

        result_dict = dict()
        if eval_seg:
            bev_res_dict = self.evaluate_bev(new_bevseg_results,
                                             new_bevseg_gts_road,
                                             new_bevseg_gts_lane)
            result_dict.update(bev_res_dict)
        if eval_static:
            static_res_dict = self.evaluate_static(new_static_results, new_static_gts)
            result_dict.update(static_res_dict)
        if eval_det:
            det_result_dict = super().evaluate(new_det_results, *args, **kwargs)
            result_dict.update(det_result_dict)
        elif 'static_map' in results[0] and not self.evaluate_det:
            print('### skip nuScenes det eval (evaluate_det=False, static-only train) ###')
        return result_dict

    def evaluate_bev(self, new_bevseg_results, new_bevseg_gts_road, new_bevseg_gts_lane):
        """
        【死代码】旧版 seg_head 评估：road IoU + lane IoU（mmseg eval_metrics）。

        仅 evaluate() 在 eval_seg=True 时调用；当前 static_head 训练 config 不会进入。
        依赖 2 通道 road/lane GT，与 7 通道 gt_bev_seg 不兼容。
        """
        from mmseg.core import eval_metrics
        assert len(new_bevseg_results) == len(new_bevseg_gts_road) == len(new_bevseg_gts_lane)
        print('### evaluate BEV segmentation start ###')
        categories = ['road', 'lane']
        results_road, results_lane = [], []
        for i in range(len(new_bevseg_results)):
            seg_pred_road = cv2.resize(
                new_bevseg_results[i]['seg_pred_road'],
                new_bevseg_gts_road[0].shape, interpolation=cv2.INTER_NEAREST)
            seg_pred_lane = cv2.resize(
                new_bevseg_results[i]['seg_pred_lane'],
                new_bevseg_gts_lane[0].shape, interpolation=cv2.INTER_NEAREST)
            results_road.append(seg_pred_road)
            results_lane.append(seg_pred_lane)
        ret_metrics_road = eval_metrics(results_road, new_bevseg_gts_road, num_classes=2, ignore_index=255)
        ret_metrics_lane = eval_metrics(results_lane, new_bevseg_gts_lane, num_classes=2, ignore_index=255)
        IoU_road = ret_metrics_road['IoU'][-1]
        IoU_lane = ret_metrics_lane['IoU'][-1]
        IoU = [IoU_road, IoU_lane]
        res_dict = {}
        for idx, c in enumerate(categories):
            print("{} IoU: {:.3f}".format(c, IoU[idx]))
            res_dict[c] = IoU[idx]
        print("mIoU: {:.3f}".format(sum(IoU) / len(IoU)))
        print('### evaluate BEV segmentation finish ###')
        return res_dict

    def evaluate_static(self, static_results, static_gts):
        """
        新版 StaticLaneHead 评估指标。

        输出：
          static_conf_iou           存在性 IoU
          static_lane_divider_iou   车道分隔线 IoU
          static_road_divider_iou   道路边界 IoU
          static_offset_l1          偏移 L1 误差（米，×0.5m/格）
          static_dir_cos            方向余弦相似度均值
        """
        assert len(static_results) == len(static_gts)
        eps = 1e-6
        conf_iou_list, conf_iou_03_list = [], []
        lane_type_iou_list, road_type_iou_list = [], []
        offset_err_list, dir_cos_list = [], []

        for pred, gt in zip(static_results, static_gts):
            gt_conf = gt[..., 0] > 0.5
            gt_lane_type = gt[..., 1] > 0.5
            gt_road_type = gt[..., 2] > 0.5
            gt_offset = gt[..., 3:5]
            gt_dir = gt[..., 5:7]
            gt_h, gt_w = gt_conf.shape

            pred_conf_prob = _resize_hw_map(
                pred['lane_conf'], gt_h, gt_w, interpolation=cv2.INTER_NEAREST)
            for thr, bucket in ((0.5, conf_iou_list), (0.3, conf_iou_03_list)):
                pred_conf_bin = pred_conf_prob > thr
                bucket.append(np.logical_and(pred_conf_bin, gt_conf).sum() /
                              (np.logical_or(pred_conf_bin, gt_conf).sum() + eps))

            pred_lane_type = _resize_hw_map(
                pred['lane_type'][0], gt_h, gt_w, interpolation=cv2.INTER_NEAREST)
            pred_lane_type = pred_lane_type > 0.5
            lane_type_iou_list.append(np.logical_and(pred_lane_type, gt_lane_type).sum() /
                                      (np.logical_or(pred_lane_type, gt_lane_type).sum() + eps))

            pred_road_type = _resize_hw_map(
                pred['lane_type'][1], gt_h, gt_w, interpolation=cv2.INTER_NEAREST)
            pred_road_type = pred_road_type > 0.5
            road_type_iou_list.append(np.logical_and(pred_road_type, gt_road_type).sum() /
                                      (np.logical_or(pred_road_type, gt_road_type).sum() + eps))

            mask = gt_conf
            if mask.sum() > 0:
                pred_offset = _resize_chw_map(
                    pred['lane_offset'], gt_h, gt_w, interpolation=cv2.INTER_LINEAR)
                pred_dir = _resize_chw_map(
                    pred['lane_dir'], gt_h, gt_w, interpolation=cv2.INTER_LINEAR)
                pred_dir = pred_dir / (np.linalg.norm(pred_dir, axis=-1, keepdims=True) + eps)
                gt_dir = gt_dir / (np.linalg.norm(gt_dir, axis=-1, keepdims=True) + eps)
                offset_err = np.abs(pred_offset - gt_offset).sum(axis=-1) * 0.5  # 格 → 米
                offset_err_list.append(offset_err[mask].mean())
                dir_cos_list.append((pred_dir * gt_dir).sum(axis=-1)[mask].mean())

        res = dict(
            static_conf_iou=float(np.mean(conf_iou_list)) if conf_iou_list else 0.0,
            static_conf_iou_03=float(np.mean(conf_iou_03_list)) if conf_iou_03_list else 0.0,
            static_lane_divider_iou=float(np.mean(lane_type_iou_list)) if lane_type_iou_list else 0.0,
            static_road_divider_iou=float(np.mean(road_type_iou_list)) if road_type_iou_list else 0.0,
            static_offset_l1=float(np.mean(offset_err_list)) if offset_err_list else 0.0,
            static_dir_cos=float(np.mean(dir_cos_list)) if dir_cos_list else 0.0,
        )
        print('### evaluate static lane finish ###')
        print(res)
        return res


def _resize_chw_map(chw, target_h, target_w, interpolation=cv2.INTER_NEAREST):
    """[C,H,W] → resize 到 (target_h, target_w)，返回 [H,W,C] float32。

    OpenCV 对 2 通道 float + INTER_LINEAR 的 HWC 图会触发 resize 内部 func==0 断言失败，
    因此按通道逐张 resize（与 tools/vis_static_lane.py 一致）。
    """
    chw = np.ascontiguousarray(chw, dtype=np.float32)
    if chw.ndim != 3:
        raise ValueError(f'expected [C,H,W], got {chw.shape}')
    c, h, w = chw.shape
    if (h, w) == (target_h, target_w):
        return np.transpose(chw, (1, 2, 0))
    out = np.empty((c, target_h, target_w), dtype=np.float32)
    for i in range(c):
        out[i] = cv2.resize(chw[i], (target_w, target_h), interpolation=interpolation)
    return np.transpose(out, (1, 2, 0))


def _resize_hw_map(hw, target_h, target_w, interpolation=cv2.INTER_NEAREST):
    """[H,W] → (target_h, target_w) float32。"""
    hw = np.ascontiguousarray(hw, dtype=np.float32)
    if hw.shape == (target_h, target_w):
        return hw
    return cv2.resize(hw, (target_w, target_h), interpolation=interpolation)


def get_scene2map(nusc):
    """建立 scene 名 → map 城市名 的映射表。"""
    scene2map = {}
    for rec in nusc.scene:
        log = nusc.get('log', rec['log_token'])
        scene2map[rec['name']] = log['location']
    return scene2map


def get_rot(h):
    """2D 旋转矩阵（yaw 角 h）。"""
    return np.array([
        [np.cos(h), np.sin(h)],
        [-np.sin(h), np.cos(h)],
    ])


def convert_points_to_local(points, pose):
    """
    全局坐标点 → ego 局部坐标（仅 x-y 平面）。

    pose = [tx, ty, cos_yaw, sin_yaw]
    先平移到 ego 位置，再旋转使 ego 朝向对齐 x 轴。
    """
    points -= pose[:2]
    rot = get_rot(np.arctan2(pose[3], pose[2])).T
    points = np.dot(points, rot)
    return points


def get_nusc_maps(map_folder='./data/nuscenes'):
    """预加载 nuScenes 4 个城市的 HD Map 对象。"""
    nusc_maps = {
        map_name: NuScenesMap(dataroot=map_folder, map_name=map_name) for map_name in
        [
            "singapore-hollandvillage",
            "singapore-queenstown",
            "boston-seaport",
            "singapore-onenorth",
        ]
    }
    return nusc_maps
