# -*- coding: utf-8 -*-
"""
静态车道线（StaticLaneHead）推理结果可视化。

两种用法：
  1) 先 test 再画图（推荐，与正式评估一致）：
       python tools/test.py CONFIG CKPT --out work_dirs/.../results.pkl
       python tools/vis_static_lane.py CONFIG --pkl work_dirs/.../results.pkl \\
           --out-dir work_dirs/.../vis_static --num-samples 20

  2) 直接加载权重跑若干样本并画图（无需 pkl）：
       python tools/vis_static_lane.py CONFIG --checkpoint CKPT \\
           --out-dir outputs/vis_static_lane --num-samples 10

  开发机注意：work_dirs 若由 DLC/root 创建则不可写，请用 outputs/ 或任意自己有写权限的路径。

输出（每个 sample 一个子目录）：
  conf_gt.png / conf_pred.png                    GT vs 预测存在性（二值）
  conf_pred_heatmap.png / conf_pred_adaptive.png 连续 conf / 相对阈值
  polylines_gt.png / polylines_pred.png            栅格后处理折线（非模型直出实例）
  polylines_compare.png                          折线左右对比（推荐看这个，避免只看色块）
  type_gt.png / type_pred.png                    线型（绿=lane_divider, 蓝=road_divider）
  bev_compare.png                                色块拼图总览
"""
from __future__ import annotations

import argparse
import copy
import os
import os.path as osp
import sys

import cv2
import mmcv
import numpy as np
import torch
from mmcv import Config, DictAction
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint, wrap_fp16_model

# 保证项目根在 path 中
_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model

# 默认可写目录（项目根下）；勿默认 work_dirs/（DLC 训练常为 root 属主不可写）
_DEFAULT_OUT_DIR = osp.join(_ROOT, 'outputs', 'vis_static_lane')


def _safe_makedirs(path):
    try:
        os.makedirs(path, exist_ok=True)
    except PermissionError:
        parent = osp.dirname(osp.abspath(path)) or '.'
        raise SystemExit(
            f'无法创建输出目录（无写权限）: {path}\n'
            f'  父目录属主: {parent}\n'
            f'  开发机请改用可写路径，例如:\n'
            f'    --out-dir {_DEFAULT_OUT_DIR}\n'
            f'    --out-dir /tmp/vis_static_lane\n'
            f'  （work_dirs 若由 DLC/root 训练产生，当前用户通常不能在其下新建子目录）'
        ) from None


def _to_numpy(x):
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _unwrap_batch_result(result):
    """MMDet/MMDet3D test 返回 list[dict]（每 batch 一条）；与 single_gpu_test.extend 一致。"""
    if isinstance(result, (list, tuple)):
        if len(result) == 0:
            return None
        if len(result) == 1:
            return result[0]
        # 多样本 batch：调用方应按条 extend，此处取首条并提示
        return result[0]
    return result


def _static_from_result(result):
    """从 test 输出的 dict 中取出 static_map 各分支 numpy [C,H,W]。"""
    result = _unwrap_batch_result(result)
    if result is None or not isinstance(result, dict):
        return None
    if 'static_map' not in result:
        return None
    sm = result['static_map']
    conf = _to_numpy(sm['lane_conf'])
    typ = _to_numpy(sm['lane_type'])
    off = _to_numpy(sm['lane_offset'])
    direc = _to_numpy(sm['lane_dir'])
    if conf is None:
        return None
    # [B,C,H,W] or [C,H,W]
    if conf.ndim == 4:
        conf = conf[0, 0]
        typ = typ[0] if typ is not None else None
        off = off[0] if off is not None else None
        direc = direc[0] if direc is not None else None
    elif conf.ndim == 3:
        conf = conf[0]
    return dict(conf=conf, type=typ, offset=off, dir=direc)


def _to_chw2(arr):
    """[H,W,2] 或 [2,H,W] → [2,H,W]。"""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3 and a.shape[-1] == 2:
        return np.transpose(a, (2, 0, 1))
    if a.ndim == 3 and a.shape[0] == 2:
        return a
    raise ValueError(f'Expected 2-channel map, got {a.shape}')


def _static_from_gt(gt_bev_seg):
    """gt_bev_seg: [H,W,7] 或 [7,H,W]。"""
    g = np.asarray(gt_bev_seg, dtype=np.float32)
    if g.shape[-1] == 7:
        return dict(
            conf=g[..., 0],
            type=_to_chw2(g[..., 1:3]),
            offset=_to_chw2(g[..., 3:5]),
            dir=_to_chw2(g[..., 5:7]),
        )
    if g.shape[0] == 7:
        return dict(
            conf=g[0],
            type=g[1:3],
            offset=g[3:5],
            dir=g[5:7],
        )
    raise ValueError(f'Unexpected gt shape {g.shape}')


def _resize_hw(arr, hw):
    """arr: [H,W] or [C,H,W] → 与 hw=(H,W) 对齐。"""
    if arr is None:
        return None
    h, w = hw
    if arr.ndim == 2:
        if arr.shape == (h, w):
            return arr
        return cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
    out = []
    for c in range(arr.shape[0]):
        ch = arr[c]
        if ch.shape != (h, w):
            ch = cv2.resize(ch, (w, h), interpolation=cv2.INTER_NEAREST)
        out.append(ch)
    return np.stack(out, axis=0)


def _for_display(img_bgr):
    """BEV 显示：车头朝上（网格 row≈横向 col≈纵向，水平 flip 对齐常见鸟瞰习惯）。"""
    return cv2.flip(img_bgr, 0)


def _conf_heatmap_bgr(conf, hw):
    """连续置信度热力图（Pred 常呈整块平高 conf，二值图看不出结构）。"""
    h, w = hw
    c = _resize_hw(conf, hw)
    if c is None:
        return _for_display(np.zeros((h, w, 3), dtype=np.uint8))
    c = np.clip(c.astype(np.float32), 0.0, 1.0)
    lo, hi = float(c.min()), float(c.max())
    if hi - lo < 1e-5:
        norm = np.zeros_like(c, dtype=np.uint8)
    else:
        norm = ((c - lo) / (hi - lo) * 255.0).astype(np.uint8)
    img = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    return _for_display(img)


def _conf_line_bgr(conf, hw, thresh=0.5, color=(255, 255, 255)):
    """存在性：黑底 + 亮线（稀疏 GT 比 JET 热力图更易读）。"""
    h, w = hw
    c = _resize_hw(conf, hw)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    if c is not None:
        img[c > thresh] = color
    return _for_display(img)


def _conf_adaptive_bgr(conf, hw, ratio=0.92, color=(0, 200, 255)):
    """相对阈值：max*ratio，便于看 Pred 里略高的条带（平高 conf 时固定阈值无效）。"""
    h, w = hw
    c = _resize_hw(conf, hw)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    if c is not None:
        thr = float(c.max()) * ratio
        img[c >= thr] = color
    return _for_display(img), thr if c is not None else 0.0


def _type_line_bgr(type_arr, conf, hw, thresh=0.5):
    """线型：仅在 conf>thresh 的格子上着色。绿=lane_divider，蓝=road_divider（BGR）。"""
    h, w = hw
    if type_arr is not None and type_arr.ndim == 3 and type_arr.shape[-1] == 2:
        type_arr = np.transpose(type_arr, (2, 0, 1))
    t = _resize_hw(type_arr, hw)
    c = _resize_hw(conf, hw)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    if t is None or c is None:
        return _for_display(img)
    valid = c > thresh
    lane = valid & (t[0] > 0.5)
    road = valid & (t[1] > 0.5)
    img[lane] = (0, 255, 0)
    img[road] = (255, 128, 0)
    img[lane & road] = (0, 255, 255)
    return _for_display(img)


def _overlay_conf_on_canvas(conf, hw, color_bgr=(0, 0, 255), thresh=0.5, alpha=0.85):
    """灰底 + conf 正样本点（用于方向叠加底图）。"""
    h, w = hw
    c = _resize_hw(conf, hw)
    base = np.full((h, w, 3), 40, dtype=np.uint8)
    mask = c > thresh
    base[mask] = (
        (1 - alpha) * base[mask] + alpha * np.array(color_bgr, dtype=np.float32)
    ).astype(np.uint8)
    return _for_display(base)


def _draw_direction(img_bgr, dir_arr, conf, hw, step=8, thresh=0.5):
    """在图上画方向箭头（仅 conf 正样本格）。"""
    d = _resize_hw(dir_arr, hw)
    c = _resize_hw(conf, hw)
    if d is None or c is None:
        return img_bgr
    h, w = hw
    out = img_bgr.copy()
    d0 = d[0]
    d1 = d[1]
    norm = np.sqrt(d0 ** 2 + d1 ** 2) + 1e-6
    d0, d1 = d0 / norm, d1 / norm
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]
    for y, x in zip(ys.ravel(), xs.ravel()):
        if c[y, x] <= thresh:
            continue
        dx = int(d1[y, x] * step * 0.5)
        dy = int(-d0[y, x] * step * 0.5)  # 与 _for_display 的 flip 一致
        cv2.arrowedLine(
            out, (x, y), (x + dx, y + dy), (255, 255, 255), 1, tipLength=0.3)
    return out


def _panel_label(img, text, sub=''):
    cv2.putText(
        img, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if sub:
        cv2.putText(
            img, sub, (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return img


def _mask_border(arr, border=0):
    """将边界若干像素清零，抑制卷积 padding 常见的边缘伪响应。"""
    if arr is None or border <= 0:
        return arr
    b = int(border)
    if arr.ndim == 2:
        out = arr.copy()
        out[:b, :] = 0
        out[-b:, :] = 0
        out[:, :b] = 0
        out[:, -b:] = 0
        return out
    out = arr.copy()
    out[:, :b, :] = 0
    out[:, -b:, :] = 0
    out[:, :, :b] = 0
    out[:, :, -b:] = 0
    return out


def _legend_text(conf_arr, conf_thresh, prefix=''):
    n_pos = int((conf_arr > conf_thresh).sum()) if conf_arr is not None else 0
    return (f'{prefix}conf>{conf_thresh} pos={n_pos} | '
            f'cyan=conf green=lane blue=road')


def _resize_chw2(arr, hw):
    """将 offset/dir 等双通道图统一到 (H,W)，供折线追踪与 GT 对齐。"""
    if arr is None:
        return None
    return _resize_hw(_to_chw2(arr), hw)


# ---------------------------------------------------------------------------
# 折线可视化（后处理，非训练目标里的「实例直出」）
# 流程：conf 阈值 → 8 连通域 → 格心+offset 子像素坐标 → 沿 dir 贪心追踪 → cv2 画线
# 与 MapTR 不同：网络输出仍是 [H,W] 栅格，折线仅供 debug / 量产矢量化的原型
# ---------------------------------------------------------------------------

def _polyline_thresh(conf, thresh, adaptive=True):
    """
    决定二值化阈值。

    当预测 conf 过密（>35% 像素超过 thresh）时，用 max*0.92 抬高阈值，
    避免 epoch_33 那种「整图略高」的场连成一块色块。
    """
    if not adaptive:
        return float(thresh)
    if float((conf > thresh).mean()) > 0.35:
        return max(float(thresh), float(conf.max()) * 0.92)
    return float(thresh)


def _trace_bidirectional(seed_yx, points, dirs, remaining):
    """
    从种子格双向沿切线方向追踪一条折线。

    参数：
        seed_yx: (row, col) 整数格坐标
        points: dict (row,col) -> (subpixel_row, subpixel_col)，已加 offset
        dirs: [2,H,W]，ch0=sin(row), ch1=cos(col)，与 dataset GT 一致
        remaining: 本连通域尚未访问的格集合（会被原地 discard）

    返回：
        [N,2] float32，列为 (col, row)，与 cv2.polylines 的 (x,y) 一致
    """
    if dirs is None:
        # 无方向预测时默认沿列方向走
        dirs = np.zeros((2, 1, 1), dtype=np.float32)
        dirs[1, 0, 0] = 1.0

    def _walk(start_yx, sign):
        """sign=+1 沿 dir 正向，-1 沿反向；在 8 邻域选与 dir 最对齐的下一格。"""
        cur = start_yx
        chain = []
        for _ in range(len(points) * 3):
            if cur not in remaining:
                break
            remaining.discard(cur)
            y, x = cur
            rf, cf = points[cur]
            chain.append((cf, rf))  # cv2 用 (x,y)=(col,row)
            d0 = float(dirs[0, y, x])
            d1 = float(dirs[1, y, x])
            dn = float(np.hypot(d0, d1)) + 1e-6
            d0, d1 = d0 / dn, d1 / dn
            best_nb = None
            best_align = -2.0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nb = (y + dy, x + dx)
                    if nb not in remaining:
                        continue
                    vr = points[nb][0] - rf
                    vc = points[nb][1] - cf
                    vn = float(np.hypot(vr, vc)) + 1e-6
                    # 邻边方向与 dir 的点积，乘 sign 区分正向/反向延伸
                    align = sign * ((vr / vn) * d0 + (vc / vn) * d1)
                    if align > best_align:
                        best_align = align
                        best_nb = nb
            if best_nb is None or best_align < 0.15:
                break
            cur = best_nb
        return chain

    sy, sx = seed_yx
    if seed_yx not in remaining:
        return None
    fwd = _walk((sy, sx), 1.0)
    # 正向 walk 已消费 seed；放回 seed 再从同点反向走，拼成完整链
    remaining.add((sy, sx))
    bwd = _walk((sy, sx), -1.0)
    bwd.reverse()
    if fwd and bwd and bwd[-1] == fwd[0]:
        pts = bwd[:-1] + fwd
    else:
        pts = bwd + fwd
    if len(pts) < 2:
        return None
    return np.asarray(pts, dtype=np.float32)


def _trace_component_polylines(ys, xs, conf, off, dir_chw, min_len=4):
    """
    单个连通域可能含 Y 形分叉；这里用「多次取最高 conf 种子」启发式拆多条折线。
    """
    points = {}
    for y, x in zip(ys, xs):
        yi, xi = int(y), int(x)
        # offset：格内亚像素偏移，与 StaticLaneHead GT ch3/ch4 一致
        points[(yi, xi)] = (
            float(y) + float(off[0, yi, xi]),
            float(x) + float(off[1, yi, xi]),
        )
    remaining = set(points.keys())
    polylines = []
    while remaining:
        seed = max(remaining, key=lambda k: float(conf[k[0], k[1]]))
        chain = _trace_bidirectional(seed, points, dir_chw, remaining)
        if chain is not None and len(chain) >= min_len:
            polylines.append(chain)
        if not remaining:
            break
        if chain is None:
            remaining.discard(seed)
    return polylines


def extract_polylines(conf, offset, dir_chw, thresh, min_len=4, ignore_border=0,
                      adaptive=True):
    """
    从 StaticLaneHead 四分支输出还原折线列表（可视化 / debug 用）。

    返回：
        polylines: list of ndarray [N,2]，每点为 (col, row)
        thr: 实际使用的二值化阈值（可能经 adaptive 抬高）
    """
    if conf is None:
        return [], thresh
    conf = np.asarray(conf, dtype=np.float32)
    off = _resize_chw2(offset, conf.shape[:2]) if offset is not None else np.zeros(
        (2, *conf.shape[:2]), dtype=np.float32)
    dir_chw = _resize_chw2(dir_chw, conf.shape[:2]) if dir_chw is not None else None
    if ignore_border > 0:
        conf = _mask_border(conf, ignore_border)
        off = _mask_border(off, ignore_border)
        dir_chw = _mask_border(dir_chw, ignore_border)

    thr = _polyline_thresh(conf, thresh, adaptive=adaptive)
    mask = conf > thr
    if not mask.any():
        return [], thr

    num_labels, labels = cv2.connectedComponents(mask.astype(np.uint8))
    polylines = []
    for lab in range(1, num_labels):
        ys, xs = np.where(labels == lab)
        polylines.extend(
            _trace_component_polylines(ys, xs, conf, off, dir_chw, min_len=min_len))
    return polylines, thr


def _draw_polylines_bgr(hw, polylines, color=(0, 200, 255), thickness=1, base=None):
    """在黑底（或 base）上画折线；坐标 clip 后转 int32 以满足 OpenCV 要求。"""
    h, w = hw
    canvas = np.zeros((h, w, 3), dtype=np.uint8) if base is None else base.copy()
    for pl in polylines:
        if pl is None or len(pl) < 2:
            continue
        pts = np.asarray(pl, dtype=np.float32).reshape(-1, 2)
        if not np.isfinite(pts).all():
            continue
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        pts_i = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            canvas, [pts_i], isClosed=False, color=color,
            thickness=thickness, lineType=cv2.LINE_AA)
    return _for_display(canvas)


def render_sample(static_gt, static_pred, out_path, conf_thresh=0.5, ignore_border=5,
                  polyline_min_len=4, polyline_adaptive=True):
    """
    保存一组对比图。

    polyline_* 参数控制折线后处理；色块图仍用 conf_thresh 二值化。
    """
    os.makedirs(out_path, exist_ok=True)
    gt = static_gt
    pr = static_pred
    hw = gt['conf'].shape[:2]
    gt_legend = _legend_text(gt['conf'], conf_thresh, 'GT ')

    pr_conf = _resize_hw(pr['conf'], hw) if pr else None
    pr_type = _resize_chw2(pr['type'], hw) if pr else None
    # 折线追踪需要与 conf 同分辨率的 offset/dir（原始预测可能是 75×50）
    pr_off = _resize_chw2(pr['offset'], hw) if pr else None
    pr_dir = _resize_chw2(pr['dir'], hw) if pr else None
    gt_off = _resize_chw2(gt['offset'], hw)
    gt_dir = _resize_chw2(gt['dir'], hw)
    # 色块/箭头图：边界置零；折线 extract 对 pred 在函数内再 mask_border
    pr_conf_vis = _mask_border(pr_conf, ignore_border) if pr_conf is not None else None
    pr_type_vis = _mask_border(pr_type, ignore_border) if pr_type is not None else None
    pr_dir_vis = _mask_border(pr_dir, ignore_border) if pr_dir is not None else None

    gt_conf_img = _conf_line_bgr(gt['conf'], hw, conf_thresh, color=(0, 255, 255))
    gt_conf_img = _panel_label(gt_conf_img, 'GT conf', gt_legend)
    mmcv.imwrite(gt_conf_img, osp.join(out_path, 'conf_gt.png'))

    gt_type_img = _type_line_bgr(gt['type'], gt['conf'], hw, conf_thresh)
    gt_type_img = _panel_label(gt_type_img, 'GT type', gt_legend)
    mmcv.imwrite(gt_type_img, osp.join(out_path, 'type_gt.png'))

    # ── 折线还原：GT 用固定 thresh；Pred 可对「全图偏高」做 adaptive ──
    gt_pls, gt_thr = extract_polylines(
        gt['conf'], gt_off, gt_dir, conf_thresh,
        min_len=polyline_min_len, ignore_border=0, adaptive=False)
    gt_pl_img = _draw_polylines_bgr(hw, gt_pls, color=(0, 255, 255), thickness=1)
    gt_pl_img = _panel_label(
        gt_pl_img, 'GT polylines',
        f'thr={gt_thr:.2f} n_line={len(gt_pls)} (conf+offset+dir)')
    mmcv.imwrite(gt_pl_img, osp.join(out_path, 'polylines_gt.png'))

    pred_pls, pred_thr = [], conf_thresh
    if pr_conf is not None:
        pred_pls, pred_thr = extract_polylines(
            pr_conf, pr_off, pr_dir, conf_thresh,
            min_len=polyline_min_len, ignore_border=ignore_border,
            adaptive=polyline_adaptive)
    pred_pl_img = _draw_polylines_bgr(hw, pred_pls, color=(0, 200, 255), thickness=1)
    pred_pl_img = _panel_label(
        pred_pl_img, 'Pred polylines',
        f'thr={pred_thr:.2f} n_line={len(pred_pls)} (8-nb+dir trace)')
    mmcv.imwrite(pred_pl_img, osp.join(out_path, 'polylines_pred.png'))

    pl_compare = np.hstack([gt_pl_img, pred_pl_img])
    mmcv.imwrite(pl_compare, osp.join(out_path, 'polylines_compare.png'))

    if pr_conf_vis is not None:
        pr_legend = _legend_text(pr_conf_vis, conf_thresh, 'Pred ')
        pr_conf_img = _conf_line_bgr(pr_conf_vis, hw, conf_thresh, color=(0, 200, 255))
        pr_conf_img = _panel_label(pr_conf_img, 'Pred conf', pr_legend)
        mmcv.imwrite(pr_conf_img, osp.join(out_path, 'conf_pred.png'))

        pr_hm = _conf_heatmap_bgr(pr_conf_vis, hw)
        pr_hm = _panel_label(
            pr_hm, 'Pred conf heatmap',
            f'min={pr_conf_vis.min():.3f} max={pr_conf_vis.max():.3f} '
            f'mean={pr_conf_vis.mean():.3f}')
        mmcv.imwrite(pr_hm, osp.join(out_path, 'conf_pred_heatmap.png'))

        pr_adapt, adapt_thr = _conf_adaptive_bgr(pr_conf_vis, hw, ratio=0.92)
        n_adapt = int((pr_conf_vis >= adapt_thr).sum()) if adapt_thr > 0 else 0
        pr_adapt = _panel_label(
            pr_adapt, 'Pred conf adaptive',
            f'thr=max*0.92={adapt_thr:.3f} pos={n_adapt}')
        mmcv.imwrite(pr_adapt, osp.join(out_path, 'conf_pred_adaptive.png'))

        pr_type_img = _type_line_bgr(pr_type_vis, pr_conf_vis, hw, conf_thresh)
        pr_type_img = _panel_label(pr_type_img, 'Pred type', pr_legend)
        mmcv.imwrite(pr_type_img, osp.join(out_path, 'type_pred.png'))

        overlay = _overlay_conf_on_canvas(pr_conf_vis, hw, (0, 0, 255), conf_thresh)
        overlay = _draw_direction(overlay, pr_dir_vis, pr_conf_vis, hw, thresh=conf_thresh)
        overlay = _panel_label(overlay, 'Pred conf+dir', pr_legend)
        mmcv.imwrite(overlay, osp.join(out_path, 'conf_pred_dir.png'))

        gt_ov = _overlay_conf_on_canvas(gt['conf'], hw, (0, 255, 0), conf_thresh)
        gt_ov = _draw_direction(gt_ov, gt_dir, gt['conf'], hw, thresh=conf_thresh)
        gt_ov = _panel_label(gt_ov, 'GT conf+dir', gt_legend)
        mmcv.imwrite(gt_ov, osp.join(out_path, 'conf_gt_dir.png'))

        compare = np.hstack([
            np.vstack([gt_conf_img, gt_type_img]),
            np.vstack([pr_conf_img, pr_type_img]),
        ])
        mmcv.imwrite(compare, osp.join(out_path, 'bev_compare.png'))
    else:
        compare = np.hstack([gt_conf_img, gt_type_img])
        mmcv.imwrite(compare, osp.join(out_path, 'bev_compare.png'))


def _prepare_dataset_cfg(data_cfg):
    """去掉 samples_per_gpu 等 dataloader 字段（与 tools/test.py 一致）。"""
    cfg = copy.deepcopy(data_cfg)
    cfg.pop('samples_per_gpu', None)
    cfg.pop('workers_per_gpu', None)
    cfg.pop('persistent_workers', None)
    cfg['test_mode'] = True
    return cfg


def load_results_and_dataset(cfg, pkl_path):
    outputs = mmcv.load(pkl_path)
    # 与 tools/test.py 一致用 test split，保证 sample 顺序与 pkl 对齐
    dataset = build_dataset(_prepare_dataset_cfg(cfg.data.test))
    return outputs, dataset


def _map_dataset(dataset):
    """CBGSDataset 等 wrapper 解包到带 _get_gt_bev_seg_cached 的 map dataset。"""
    ds = dataset
    while hasattr(ds, 'dataset'):
        ds = ds.dataset
    return ds


def run_inference(cfg, checkpoint, num_samples):
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    test_cfg = _prepare_dataset_cfg(cfg.data.test)
    samples_per_gpu = cfg.data.test.get('samples_per_gpu', 1)
    dataset = build_dataset(test_cfg)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.get('workers_per_gpu', 4),
        dist=False,
        shuffle=False,
    )
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=[0])
    model.eval()

    # 与 mmdet3d/apis/test.py single_gpu_test 相同：extend 展平 batch，勿 append 整 list
    outputs = []
    for i, data in enumerate(data_loader):
        if len(outputs) >= num_samples:
            break
        with torch.no_grad():
            batch_result = model(return_loss=False, rescale=True, **data)
        if isinstance(batch_result, (list, tuple)):
            outputs.extend(batch_result)
        else:
            outputs.append(batch_result)
    return outputs[:num_samples], dataset


def parse_args():
    p = argparse.ArgumentParser(description='Visualize StaticLaneHead GT vs pred')
    p.add_argument('config', help='config 路径')
    p.add_argument('--checkpoint', default=None, help='权重；不填则需 --pkl')
    p.add_argument('--pkl', default=None, help='tools/test.py 生成的 results.pkl')
    p.add_argument(
        '--out-dir',
        default=_DEFAULT_OUT_DIR,
        help='可视化输出目录（默认项目下 outputs/vis_static_lane，避免 root 属主的 work_dirs）',
    )
    p.add_argument('--num-samples', type=int, default=20, help='可视化样本数')
    p.add_argument('--start-idx', type=int, default=0, help='从 val 集第几个样本开始')
    p.add_argument(
        '--conf-thresh', type=float, default=0.15,
        help='存在性/上色阈值；早期模型可试 0.3',
    )
    p.add_argument(
        '--ignore-border', type=int, default=5,
        help='可视化时将预测边界像素置零（抑制低阈值边框伪响应）；设 0 可关闭',
    )
    p.add_argument(
        '--polyline-min-len', type=int, default=4,
        help='折线后处理：最少顶点数，短于该长度的链丢弃',
    )
    p.add_argument(
        '--no-polyline-adaptive', action='store_true',
        help='折线后处理：禁用 pred 侧自适应阈值（默认 conf 过密时用 max*0.92）',
    )
    p.add_argument('--cfg-options', nargs='+', action=DictAction, help='覆盖 config')
    return p.parse_args()


def main():
    args = parse_args()
    if args.pkl is None and args.checkpoint is None:
        raise SystemExit('请指定 --pkl 或 --checkpoint 之一')

    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)

    if args.pkl:
        outputs, dataset = load_results_and_dataset(cfg, args.pkl)
    else:
        outputs, dataset = run_inference(
            cfg, args.checkpoint, args.num_samples + args.start_idx)

    _safe_makedirs(args.out_dir)
    n = min(args.num_samples, len(outputs) - args.start_idx)
    print(f'Visualizing {n} samples -> {args.out_dir}')

    for k in range(n):
        idx = args.start_idx + k
        result = _unwrap_batch_result(outputs[idx])
        static_pred = _static_from_result(result)
        if static_pred is None:
            keys = list(result.keys()) if isinstance(result, dict) else type(result)
            print(f'[skip] sample {idx}: no static_map in result, keys={keys}')
            continue

        pc = static_pred['conf']
        n05 = int((pc > 0.5).sum())
        n01 = int((pc > 0.1).sum())
        flat = (pc.max() - pc.min()) < 0.08
        print(
            f'  [{idx}] pred conf: min={pc.min():.4f} max={pc.max():.4f} '
            f'mean={pc.mean():.4f} pos@0.5={n05} pos@0.1={n01}'
            + (' [WARN flat conf — see conf_pred_heatmap.png]' if flat else ''))

        info = dataset.get_data_info(idx)
        sample_token = info['sample_idx']
        map_ds = _map_dataset(dataset)
        if hasattr(map_ds, '_get_gt_bev_seg_cached'):
            gt_raw = map_ds._get_gt_bev_seg_cached(sample_token)
        else:
            gt_raw = map_ds._get_map_by_sample_token(sample_token)
        static_gt = _static_from_gt(gt_raw)

        sub = osp.join(args.out_dir, f'{idx:05d}_{sample_token[:8]}')
        render_sample(
            static_gt, static_pred, sub, args.conf_thresh, args.ignore_border,
            polyline_min_len=args.polyline_min_len,
            polyline_adaptive=not args.no_polyline_adaptive)
        print(f'  saved {sub} (see polylines_compare.png)')

    print('Done.')


if __name__ == '__main__':
    main()
