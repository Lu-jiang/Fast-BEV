# -*- coding: utf-8 -*-
"""兼容 PyTorch 2.x + 旧版 mmcv：eval 时 MMDDP 的 _run_ddp_forward / DataContainer。"""


def patch_mmcv_ddp():
    """PyTorch 2 走 _run_ddp_forward；旧 mmcv 缺该方法或缺属性，且须先 scatter。"""
    try:
        from mmcv.parallel.distributed import MMDistributedDataParallel
    except ImportError:
        return

    if getattr(MMDistributedDataParallel, '_fastbev_ddp_patched', False):
        return

    def _run_ddp_forward(self, *inputs, **kwargs):
        if not hasattr(self, '_use_replicated_tensor_module'):
            object.__setattr__(self, '_use_replicated_tensor_module', False)

        if getattr(self, '_use_replicated_tensor_module', False):
            module_to_run = getattr(
                self, '_replicated_tensor_module', self.module)
        else:
            module_to_run = self.module

        device_ids = getattr(self, 'device_ids', None)
        if device_ids:
            # 与 mmcv>=1.7 一致：先 to_kwargs/scatter，再 forward（否则 img 仍是 DataContainer）
            if hasattr(self, 'to_kwargs'):
                inputs, kwargs = self.to_kwargs(
                    inputs, kwargs, device_ids[0])
            else:
                inputs, kwargs = self.scatter(inputs, kwargs, device_ids)
            return module_to_run(*inputs[0], **kwargs[0])
        return module_to_run(*inputs, **kwargs)

    MMDistributedDataParallel._run_ddp_forward = _run_ddp_forward
    MMDistributedDataParallel._fastbev_ddp_patched = True
