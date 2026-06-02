#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
离线预生成 7 通道 gt_bev_seg（一般无需手调，run_dlc.sh 会自动 ensure）。

手动用法：
  python tools/precompute_gt_bev_seg.py CONFIG
  python tools/precompute_gt_bev_seg.py CONFIG --overwrite

  # 查看该 config 对应的缓存目录名（由 BEV 范围决定）
  python tools/gt_bev_seg_cache.py print-dir --config CONFIG
"""
from __future__ import annotations

import argparse
import os.path as osp
import sys

_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tools.gt_bev_seg_cache import (  # noqa: E402
    ensure_cache,
    resolve_gt_bev_seg_dir,
    resolve_bev_bounds,
    cache_subdir_name,
    needs_gt_bev_seg_cache,
)


def parse_args():
    p = argparse.ArgumentParser(description='Precompute gt_bev_seg (see gt_bev_seg_cache.py)')
    p.add_argument('config', help='训练 config')
    p.add_argument('--project-dir', default=_ROOT)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument(
        '--out-dir',
        default=None,
        help='强制输出目录（默认按 config 的 bev_xbound/ybound 自动命名）',
    )
    return p.parse_args()


def main():
    import mmcv
    from tools.gt_bev_seg_cache import run_precompute, collect_sample_tokens
    from tools.gt_bev_seg_cache import ann_files_from_config, resolve_data_root
    from tools.gt_bev_seg_cache import cache_is_complete, expected_meta_from_bounds
    from tools.gt_bev_seg_cache import _split_dataset_cfg

    args = parse_args()
    cfg = mmcv.Config.fromfile(args.config)
    if not needs_gt_bev_seg_cache(cfg):
        print('[INFO] config does not need gt_bev_seg cache (no static_head / Map_Dataset2)')
        return

    if args.out_dir:
        out_dir = args.out_dir
        if not osp.isabs(out_dir):
            out_dir = osp.join(resolve_data_root(cfg, args.project_dir), out_dir)
        data_root = resolve_data_root(cfg, args.project_dir)
        tokens = collect_sample_tokens(ann_files_from_config(cfg), data_root)
        xb, yb = resolve_bev_bounds(cfg)
        ds = _split_dataset_cfg(cfg.data.train)
        exp = expected_meta_from_bounds(xb, yb, ds.get('enable_legacy_seg_gt', False))
        if not args.overwrite and cache_is_complete(out_dir, tokens, exp):
            print(f'[INFO] cache already complete: {out_dir}')
            return
        run_precompute(cfg, args.project_dir, out_dir, overwrite=args.overwrite)
        return

    xb, yb = resolve_bev_bounds(cfg)
    sub = cache_subdir_name(xb, yb)
    print(f'[INFO] auto cache subdir from BEV bounds: {sub}')
    ensure_cache(cfg, args.project_dir, overwrite=args.overwrite)


if __name__ == '__main__':
    main()
