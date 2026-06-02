# -*- coding: utf-8 -*-
"""启动训练前抽查 gt_bev_seg（供 run_dlc.sh 调用）。"""
from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from mmcv import Config
from mmdet3d.datasets import build_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--gt-bev-seg-dir', default='',
                        help='相对 data_root 的离线 GT 目录，空则在线')
    parser.add_argument('--num-samples', type=int, default=5)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    gt_rel = (args.gt_bev_seg_dir or '').strip()
    if gt_rel:
        for split in ('train', 'val', 'test'):
            if split not in cfg.data:
                continue
            d = cfg.data[split]
            if d.get('type') == 'CBGSDataset':
                d['dataset']['gt_bev_seg_dir'] = gt_rel
            else:
                d['gt_bev_seg_dir'] = gt_rel

    ds = build_dataset(cfg.data.train)
    core = ds
    while hasattr(core, 'dataset'):
        core = core.dataset

    legacy = getattr(core, 'enable_legacy_seg_gt', None)
    gt_dir = getattr(core, 'gt_bev_seg_dir', None)
    n = min(args.num_samples, len(core))
    pos = []
    for i in range(n):
        ann = core.get_data_info(i).get('ann_info', {})
        gt = ann.get('gt_bev_seg')
        pos.append(float(gt[..., 0].sum()) if gt is not None else 0.0)
    zero = sum(p == 0 for p in pos)
    mean_pos = sum(pos) / max(len(pos), 1)
    print(
        f'[GT_CHECK] legacy={legacy} gt_dir={gt_dir} '
        f'zero_gt={zero}/{n} mean_pos={mean_pos:.1f}')
    if zero >= n // 2 + 1:
        print('[GT_CHECK][ERROR] Too many empty GT — check map / precompute cache.')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
