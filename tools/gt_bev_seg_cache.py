# -*- coding: utf-8 -*-
"""按 config 的 BEV 范围解析/校验/生成离线 gt_bev_seg 缓存（供 run_dlc.sh 调用）。"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys
import time

import mmcv
import numpy as np

_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))


def _split_dataset_cfg(data_cfg):
    if data_cfg.get('type') == 'CBGSDataset':
        return data_cfg['dataset']
    return data_cfg


def needs_gt_bev_seg_cache(cfg):
    """仅 StaticLaneHead + Map_Dataset2 需要离线 GT。"""
    if cfg.model.get('static_head') is None:
        return False
    ds = _split_dataset_cfg(cfg.data.get('train', {}))
    ds_type = ds.get('type', '')
    return ds_type == 'NuScenesMultiView_Map_Dataset2'


def resolve_bev_bounds(cfg):
    """从 config 读取 BEV 范围；未写则用对称 [-50,50]。"""
    ds = _split_dataset_cfg(cfg.data.get('train', {}))
    xbound = (
        ds.get('bev_xbound')
        or getattr(cfg, 'bev_xbound', None)
        or [-50, 50, 0.5]
    )
    ybound = (
        ds.get('bev_ybound')
        or getattr(cfg, 'bev_ybound', None)
        or [-50, 50, 0.5]
    )
    return list(xbound), list(ybound)


def safe_sample_token(sample_token):
    """防止 token 含路径字符写出缓存目录之外。"""
    token = str(sample_token)
    if not token or '/' in token or '\\' in token or token in ('.', '..'):
        raise ValueError(f'invalid sample_token for cache path: {sample_token!r}')
    return token


def npz_path(out_dir, sample_token):
    return osp.join(out_dir, f'{safe_sample_token(sample_token)}.npz')


def _num_tag(v):
    v = float(v)
    if abs(v - round(v)) < 1e-6:
        v = int(round(v))
    s = str(v).replace('.', 'p')
    return ('n' + s[1:]) if s.startswith('-') else s


def cache_subdir_name(xbound, ybound, enable_legacy_seg_gt=False):
    """不同 BEV 参数 → 不同子目录名。"""
    if enable_legacy_seg_gt:
        raise ValueError('enable_legacy_seg_gt=True 不可用于 StaticLaneHead 离线缓存')
    xpart = f"x{_num_tag(xbound[0])}_{_num_tag(xbound[1])}_r{_num_tag(xbound[2])}"
    ypart = f"y{_num_tag(ybound[0])}_{_num_tag(ybound[1])}_r{_num_tag(ybound[2])}"
    return f'gt_bev_seg_{xpart}_{ypart}'


def resolve_data_root(cfg, project_root):
    data_root = cfg.get('data_root', './data/nuscenes/')
    if not osp.isabs(data_root):
        data_root = osp.join(project_root, data_root)
    return osp.abspath(data_root)


def resolve_gt_bev_seg_dir(cfg, project_root, explicit_dir=None):
    """
    返回绝对路径缓存目录。
    explicit_dir: config 里写了 gt_bev_seg_dir 时优先（仍建议与 BEV 参数一致）。
    """
    data_root = resolve_data_root(cfg, project_root)
    if explicit_dir:
        d = explicit_dir
        if not osp.isabs(d):
            d = osp.join(data_root, d)
        return osp.abspath(d)
    xbound, ybound = resolve_bev_bounds(cfg)
    ds = _split_dataset_cfg(cfg.data.get('train', {}))
    legacy = bool(ds.get('enable_legacy_seg_gt', False))
    sub = cache_subdir_name(xbound, ybound, legacy)
    return osp.join(data_root, sub)


def ann_files_from_config(cfg):
    paths = []
    for key in ('train', 'val', 'test'):
        if key not in cfg.data:
            continue
        ds = _split_dataset_cfg(cfg.data[key])
        ann = ds.get('ann_file')
        if ann and ann not in paths:
            paths.append(ann)
    return paths


def resolve_ann_path(project_root, data_root, ann_file):
    """ann_file 在 config 里常为相对项目根的路径（含 data/nuscenes/ 前缀）。"""
    if osp.isabs(ann_file):
        return ann_file
    candidates = [
        osp.join(project_root, ann_file),
        osp.join(data_root, ann_file),
        osp.join(data_root, osp.basename(ann_file)),
    ]
    for path in candidates:
        if osp.isfile(path):
            return osp.abspath(path)
    # 默认相对项目根（勿 data_root+ann 双拼 data/nuscenes/）
    return osp.abspath(osp.join(project_root, ann_file))


def load_ann_info_list(ann_path):
    """与 NuScenesDataset.load_annotations 一致：pkl 为 dict['infos']，不是裸 list。"""
    data = mmcv.load(ann_path)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if 'infos' in data:
            infos = data['infos']
        elif 'data_list' in data:
            infos = data['data_list']
        else:
            raise KeyError(
                f'ann pkl must contain "infos", got keys {list(data.keys())}: {ann_path}')
        if isinstance(infos, list):
            return infos
    raise TypeError(f'unsupported ann pkl format: {type(data)} @ {ann_path}')


def _token_from_info(info):
    if isinstance(info, str):
        return info
    if isinstance(info, dict):
        return info.get('token') or info.get('sample_idx')
    return None


def collect_sample_tokens(ann_paths, project_root, data_root):
    tokens = []
    seen = set()
    for ann in ann_paths:
        path = resolve_ann_path(project_root, data_root, ann)
        infos = load_ann_info_list(path)
        for info in infos:
            token = _token_from_info(info)
            if token is None or token in seen:
                continue
            seen.add(token)
            tokens.append(token)
    return tokens


def expected_meta_from_bounds(xbound, ybound, enable_legacy_seg_gt=False):
    res_x, res_y = float(xbound[2]), float(ybound[2])
    return dict(
        bev_xbound=[float(xbound[0]), float(xbound[1]), res_x],
        bev_ybound=[float(ybound[0]), float(ybound[1]), res_y],
        enable_legacy_seg_gt=bool(enable_legacy_seg_gt),
    )


def _meta_matches(meta, expected):
    if bool(meta.get('enable_legacy_seg_gt', False)):
        return False
    for key in ('bev_xbound', 'bev_ybound'):
        if key not in meta:
            return False
        a = [float(x) for x in meta[key]]
        b = [float(x) for x in expected[key]]
        if len(a) != len(b) or any(abs(x - y) > 1e-4 for x, y in zip(a, b)):
            return False
    return True


def cache_is_complete(out_dir, tokens, expected_meta):
    meta_path = osp.join(out_dir, 'meta.json')
    if not osp.isfile(meta_path):
        return False
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    if not _meta_matches(meta, expected_meta):
        return False
    missing = [t for t in tokens if not osp.isfile(npz_path(out_dir, t))]
    return len(missing) == 0


def build_map_dataset(cfg):
    from mmdet3d.datasets import build_dataset

    ds_cfg = _split_dataset_cfg(cfg.data.train).copy()
    ds_cfg['pipeline'] = []
    ds_cfg['test_mode'] = True
    ds_cfg['filter_empty_gt'] = False
    return build_dataset(ds_cfg)


def write_meta(out_dir, dataset):
    meta = dict(
        format='gt_bev_seg_v1',
        channels=7,
        channel_names=[
            'conf', 'lane_divider', 'road_divider',
            'offset_x', 'offset_y', 'dir_sin', 'dir_cos',
        ],
        bev_xbound=list(dataset.bev_xbound),
        bev_ybound=list(dataset.bev_ybound),
        nx_rows=int(dataset.nx_rows),
        nx_cols=int(dataset.nx_cols),
        bev_grid_bx=dataset.bx[:2].astype(float).tolist(),
        bev_grid_dx=dataset.dx[:2].astype(float).tolist(),
        enable_legacy_seg_gt=bool(dataset.enable_legacy_seg_gt),
        num_samples=-1,
    )
    with open(osp.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    return meta


def run_precompute(cfg, project_root, out_dir, overwrite=False, max_samples=-1):
    from tqdm import tqdm

    data_root = resolve_data_root(cfg, project_root)
    mmcv.mkdir_or_exist(out_dir)

    ann_paths = ann_files_from_config(cfg)
    if not ann_paths:
        raise RuntimeError('No ann_file in config')

    tokens = collect_sample_tokens(ann_paths, project_root, data_root)
    if max_samples > 0:
        tokens = tokens[:max_samples]

    dataset = build_map_dataset(cfg)
    meta = write_meta(out_dir, dataset)
    meta['num_samples'] = len(tokens)
    with open(osp.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    n_skip = n_ok = n_empty = 0
    pos_sum = 0.0
    t0 = time.time()
    for token in tqdm(tokens, desc='precompute gt_bev_seg'):
        out_path = npz_path(out_dir, token)
        if osp.isfile(out_path) and not overwrite:
            n_skip += 1
            continue
        gt = dataset._get_map_by_sample_token(token)
        pos = float(gt[..., 0].sum())
        pos_sum += pos
        if pos == 0:
            n_empty += 1
        np.savez_compressed(out_path, gt=gt.astype(np.float32))
        n_ok += 1

    print(f'[PRECOMPUTE] dir={out_dir}')
    print(f'[PRECOMPUTE] grid rows={meta["nx_rows"]} cols={meta["nx_cols"]} '
          f'xbound={meta["bev_xbound"]} ybound={meta["bev_ybound"]}')
    print(f'[PRECOMPUTE] written={n_ok} skipped={n_skip} empty={n_empty} '
          f'mean_pos={pos_sum / max(n_ok, 1):.1f} time={time.time() - t0:.1f}s')
    return out_dir


def ensure_cache(cfg, project_root, overwrite=False):
    """
    若缓存齐全则跳过，否则生成。
    返回 (gt_dir_abs, gt_dir_rel_to_data_root) 或 (None, None)。
    """
    if not needs_gt_bev_seg_cache(cfg):
        print('[GT_CACHE] skip: no static_head or not Map_Dataset2')
        return None, None

    data_root = resolve_data_root(cfg, project_root)
    ds = _split_dataset_cfg(cfg.data.train)
    # 目录名仅由 bev_xbound / bev_ybound 决定，不同 config 互不覆盖
    out_dir = resolve_gt_bev_seg_dir(cfg, project_root, explicit_dir=None)

    xbound, ybound = resolve_bev_bounds(cfg)
    legacy = bool(ds.get('enable_legacy_seg_gt', False))
    expected = expected_meta_from_bounds(xbound, ybound, legacy)

    ann_paths = ann_files_from_config(cfg)
    tokens = collect_sample_tokens(ann_paths, project_root, data_root)
    rel = osp.relpath(out_dir, data_root)

    if cache_is_complete(out_dir, tokens, expected):
        print(f'[GT_CACHE] hit: {rel} ({len(tokens)} samples, meta ok)')
        return out_dir, rel

    print(f'[GT_CACHE] miss: {rel} — start precompute ({len(tokens)} tokens) ...')
    run_precompute(cfg, project_root, out_dir, overwrite=overwrite)
    if not cache_is_complete(out_dir, tokens, expected):
        raise RuntimeError(f'precompute finished but cache still incomplete: {out_dir}')
    print(f'[GT_CACHE] ready: {rel}')
    return out_dir, rel


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_ensure = sub.add_parser('ensure', help='检查并生成缓存（run_dlc.sh 用）')
    p_ensure.add_argument('--config', required=True)
    p_ensure.add_argument('--project-dir', default=_ROOT)
    p_ensure.add_argument('--overwrite', action='store_true')
    p_ensure.add_argument('--shell-export', action='store_true',
                          help='打印 GT_BEV_SEG_DIR_REL=... 供 eval')

    p_dir = sub.add_parser('print-dir', help='仅打印缓存目录名')
    p_dir.add_argument('--config', required=True)
    p_dir.add_argument('--project-dir', default=_ROOT)

    args = parser.parse_args()
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)

    cfg = mmcv.Config.fromfile(args.config)

    if args.cmd == 'print-dir':
        if not needs_gt_bev_seg_cache(cfg):
            print('')
            return
        d = resolve_gt_bev_seg_dir(cfg, args.project_dir, explicit_dir=None)
        print(osp.relpath(d, resolve_data_root(cfg, args.project_dir)))
        return

    out_abs, rel = ensure_cache(
        cfg, args.project_dir, overwrite=args.overwrite)
    if args.shell_export:
        if rel:
            print(f'GT_BEV_SEG_DIR_REL={rel}')
        else:
            print('GT_BEV_SEG_DIR_REL=')
        return
    if rel:
        print(rel)


if __name__ == '__main__':
    main()
