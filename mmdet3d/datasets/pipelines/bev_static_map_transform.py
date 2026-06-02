# -*- coding: utf-8 -*-
"""
BEV 静态 map GT（gt_bev_seg）与 3D 几何增强同步工具。

问题背景：
  RandomFlip3D / GlobalRotScaleTrans 会更新点云外参（update_img2lidar=True），
  ViewTransformer 据此生成增强后的 BEV 特征；若 gt_bev_seg 不随增强变换，
  则 StaticLaneHead / seg_head 的监督与特征坐标系不一致。

坐标约定（与 nuscenes_monocular_dataset_map_2 一致）：
  - GT shape [H, W, C]，row 对应 ego y，col 对应 ego x（coord_transform 里 swap 后）
  - LiDAR horizontal flip：y -> -y  =>  flip GT axis=0（row）
  - LiDAR vertical flip：x -> -x    =>  flip GT axis=1（col）
  - offset: [...,3]=row 方向亚像素, [...,4]=col 方向亚像素
  - dir:    [...,5]=sin(row 向), [...,6]=cos(col 向)

增强顺序须与 pipeline 一致：先 Flip（RandomFlip3D），再 RST（GlobalRotScaleTrans）。
"""
import numpy as np

# 对称 [-50,50] 默认；非对称时由 pipeline results['bev_grid_bx/dx'] 传入
DEFAULT_BEV_BX = np.array([-49.75, -49.75], dtype=np.float32)
DEFAULT_BEV_DX = np.array([0.5, 0.5], dtype=np.float32)


def _bev_grid_params(input_dict):
    bx = np.asarray(input_dict.get('bev_grid_bx', DEFAULT_BEV_BX), dtype=np.float32)
    dx = np.asarray(input_dict.get('bev_grid_dx', DEFAULT_BEV_DX), dtype=np.float32)
    return bx, dx


def _grid_xy_to_lidar(row_f, col_f, bx=DEFAULT_BEV_BX, dx=DEFAULT_BEV_DX):
    """网格浮点坐标 (row=y_g, col=x_g) -> LiDAR (x, y) 米。"""
    y_lidar = row_f * dx[1] + bx[1]
    x_lidar = col_f * dx[0] + bx[0]
    return x_lidar, y_lidar


def _lidar_to_grid_xy(x_lidar, y_lidar, bx=DEFAULT_BEV_BX, dx=DEFAULT_BEV_DX):
    """LiDAR (x, y) -> 网格浮点 (row, col)。"""
    x_g = (x_lidar - bx[0]) / dx[0]
    y_g = (y_lidar - bx[1]) / dx[1]
    return y_g, x_g


def _forward_rst_lidar_xy(x_lidar, y_lidar, rot_mat_T, scale, trans):
    """与 GlobalRotScaleTrans 点云一致：先旋转，再缩放，再平移。"""
    if rot_mat_T is not None:
        xy = np.stack([x_lidar, y_lidar], axis=-1)
        xy = np.einsum('...j,ij->...i', xy, rot_mat_T[:2, :2])
        x_lidar, y_lidar = xy[..., 0], xy[..., 1]
    if scale is not None and scale != 1.0:
        x_lidar = x_lidar * scale
        y_lidar = y_lidar * scale
    if trans is not None:
        x_lidar = x_lidar + trans[0]
        y_lidar = y_lidar + trans[1]
    return x_lidar, y_lidar


def _rotate_dir_grid(dir_sin, dir_cos, rot_mat_T, dx=DEFAULT_BEV_DX):
    """将网格方向 (sin,cos) 按 LiDAR 平面旋转（与点云 rotate 一致）。"""
    vx = dir_cos * dx[0]
    vy = dir_sin * dx[1]
    v = np.stack([vx, vy], axis=-1)
    v = np.einsum('...j,ij->...i', v, rot_mat_T[:2, :2])
    norm = np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6
    v = v / norm
    dir_cos_new = v[..., 0] / dx[0]
    dir_sin_new = v[..., 1] / dx[1]
    norm2 = np.sqrt(dir_sin_new ** 2 + dir_cos_new ** 2) + 1e-6
    return dir_sin_new / norm2, dir_cos_new / norm2


def flip_gt_bev_seg_horizontal(gt):
    """
    LiDAR horizontal flip（y 轴取反）对应的 GT 变换。
    支持 7 通道 StaticLaneHead GT 与 2 通道 legacy road/lane mask。
    """
    gt = np.flip(gt, axis=0).copy()
    if gt.shape[-1] >= 7:
        gt[..., 3] *= -1.0
        gt[..., 5] *= -1.0
    return gt


def flip_gt_bev_seg_vertical(gt):
    """LiDAR vertical flip（x 轴取反）对应的 GT 变换。"""
    gt = np.flip(gt, axis=1).copy()
    if gt.shape[-1] >= 7:
        gt[..., 4] *= -1.0
        gt[..., 6] *= -1.0
    return gt


def flip_gt_bev_seg_with_bev_aug(gt, horizontal_flip, vertical_flip):
    """按 RandomFlip3D 的标志同步翻转 gt_bev_seg。"""
    if gt is None:
        return gt
    gt = np.asarray(gt)
    if horizontal_flip:
        gt = flip_gt_bev_seg_horizontal(gt)
    if vertical_flip:
        gt = flip_gt_bev_seg_vertical(gt)
    return gt


def apply_global_rst_to_gt_bev_seg(
        gt,
        rot_mat_T=None,
        scale=1.0,
        trans=None,
        bx=DEFAULT_BEV_BX,
        dx=DEFAULT_BEV_DX):
    """
    对 gt_bev_seg 施加与 GlobalRotScaleTrans 相同的 R/S/T（前向稀疏重投影）。

    对 7 通道：在 conf 正样本格上取 (row+off_x, col+off_y)，变换到 LiDAR 再 RST，
    写回新格并更新 offset/dir。
    对 2 通道 legacy mask：仅对 ch0/ch1 做同样几何变换（无 offset/dir）。
    """
    if gt is None:
        return gt
    gt = np.asarray(gt, dtype=np.float32)
    if rot_mat_T is None and (scale is None or scale == 1.0):
        if trans is None or np.allclose(trans, 0):
            return gt

    if scale is None:
        scale = 1.0
    if trans is None:
        trans = np.zeros(3, dtype=np.float32)
    else:
        trans = np.asarray(trans, dtype=np.float32).reshape(-1)

    h, w = gt.shape[0], gt.shape[1]
    num_ch = gt.shape[2] if gt.ndim == 3 else 1
    out = np.zeros_like(gt)

    if num_ch >= 7:
        conf = gt[..., 0]
        pos = np.argwhere(conf > 0.5)
        if pos.size == 0:
            return out
        for r, c in pos:
            off_x, off_y = gt[r, c, 3], gt[r, c, 4]
            type_lane, type_road = gt[r, c, 1], gt[r, c, 2]
            d_sin, d_cos = gt[r, c, 5], gt[r, c, 6]
            row_f = float(r) + off_x
            col_f = float(c) + off_y
            x_l, y_l = _grid_xy_to_lidar(row_f, col_f, bx, dx)
            x_l2, y_l2 = _forward_rst_lidar_xy(x_l, y_l, rot_mat_T, scale, trans)
            row_f2, col_f2 = _lidar_to_grid_xy(x_l2, y_l2, bx, dx)
            r2 = int(np.round(row_f2))
            c2 = int(np.round(col_f2))
            if r2 < 0 or r2 >= h or c2 < 0 or c2 >= w:
                continue
            out[r2, c2, 0] = 1.0
            out[r2, c2, 1] = max(out[r2, c2, 1], type_lane)
            out[r2, c2, 2] = max(out[r2, c2, 2], type_road)
            out[r2, c2, 3] = float(row_f2 - r2)
            out[r2, c2, 4] = float(col_f2 - c2)
            if rot_mat_T is not None:
                d_sin, d_cos = _rotate_dir_grid(
                    np.array(d_sin), np.array(d_cos), rot_mat_T, dx)
                d_sin, d_cos = float(d_sin), float(d_cos)
            out[r2, c2, 5] = d_sin
            out[r2, c2, 6] = d_cos
    else:
        # legacy 2 通道 [road, lane] mask，无 offset/dir
        for ch in range(min(num_ch, 2)):
            pos = np.argwhere(gt[..., ch] > 0.5)
            for r, c in pos:
                row_f, col_f = float(r), float(c)
                x_l, y_l = _grid_xy_to_lidar(row_f, col_f, bx, dx)
                x_l2, y_l2 = _forward_rst_lidar_xy(x_l, y_l, rot_mat_T, scale, trans)
                row_f2, col_f2 = _lidar_to_grid_xy(x_l2, y_l2, bx, dx)
                r2 = int(np.round(row_f2))
                c2 = int(np.round(col_f2))
                if 0 <= r2 < h and 0 <= c2 < w:
                    out[r2, c2, ch] = 1.0

    return out


def sync_gt_bev_seg_after_flip3d(input_dict):
    """RandomFlip3D 末尾调用：同步 gt_bev_seg。"""
    if 'gt_bev_seg' not in input_dict:
        return input_dict
    input_dict['gt_bev_seg'] = flip_gt_bev_seg_with_bev_aug(
        input_dict['gt_bev_seg'],
        input_dict.get('pcd_horizontal_flip', False),
        input_dict.get('pcd_vertical_flip', False),
    )
    return input_dict


def sync_gt_bev_seg_after_global_rst(input_dict):
    """GlobalRotScaleTrans 末尾调用：同步 gt_bev_seg。"""
    if 'gt_bev_seg' not in input_dict:
        return input_dict
    rot = input_dict.get('pcd_rotation', None)
    scale = input_dict.get('pcd_scale_factor', 1.0)
    trans = input_dict.get('pcd_trans', None)
    if rot is None and scale == 1.0 and (trans is None or np.allclose(trans, 0)):
        return input_dict
    bx, dx = _bev_grid_params(input_dict)
    input_dict['gt_bev_seg'] = apply_global_rst_to_gt_bev_seg(
        input_dict['gt_bev_seg'],
        rot_mat_T=rot,
        scale=scale,
        trans=trans,
        bx=bx,
        dx=dx,
    )
    return input_dict
