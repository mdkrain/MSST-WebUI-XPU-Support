"""
Intel Arc (XPU) 垫片 — import 即自动激活，零文件写入，零原始仓库修改。

原理:
    主进程内通过 monkey-patch 覆盖 torch.cuda / autocast / MSSeparator / VRSeparator。
    子进程（multiprocessing.spawn）通过注入 get_command_line 自动在子进程启动时
    导入本模块，确保所有进程都能使用 XPU。

安全设计:
    - CUDA 优先: 仅在 torch.cuda 真正不可用且 torch.xpu 可用时激活
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

import torch


def _patch_amp():
    _orig_amp_autocast = torch.amp.autocast

    def _patched_autocast(device_type=None, *args, **kwargs):
        if device_type == "cuda":
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                device_type = "xpu"
        elif device_type is None and args:
            if args[0] == "cuda":
                if hasattr(torch, "xpu") and torch.xpu.is_available():
                    args = ("xpu",) + args[1:]
        return _orig_amp_autocast(device_type, *args, **kwargs)

    torch.amp.autocast = _patched_autocast
    if hasattr(torch, "autocast"):
        _orig_autocast = torch.autocast

        def _patched_legacy_autocast(*args, **kwargs):
            if kwargs.get("device_type") == "cuda":
                if hasattr(torch, "xpu") and torch.xpu.is_available():
                    kwargs["device_type"] = "xpu"
            elif args and args[0] == "cuda":
                if hasattr(torch, "xpu") and torch.xpu.is_available():
                    args = ("xpu",) + args[1:]
            return _orig_autocast(*args, **kwargs)

        torch.autocast = _patched_legacy_autocast


def _patch_cuda():
    if not hasattr(torch, "xpu"):
        return

    _cuda_module = torch.cuda
    _xpu_module = torch.xpu

    _real_cuda_available = _cuda_module.is_available()
    _xpu_available = _xpu_module.is_available()

    if not _xpu_available:
        return

    def _proxy_is_available():
        return _xpu_available

    def _proxy_device_count():
        return _xpu_module.device_count()

    def _proxy_get_device_name(i=0):
        return _xpu_module.get_device_name(i)

    def _proxy_empty_cache():
        _xpu_module.empty_cache()

    def _proxy_current_device():
        return 0

    _save = {
        "is_available": _cuda_module.is_available,
        "device_count": _cuda_module.device_count,
        "get_device_name": _cuda_module.get_device_name,
        "empty_cache": _cuda_module.empty_cache,
        "current_device": _cuda_module.current_device if hasattr(_cuda_module, "current_device") else None,
    }

    if not _real_cuda_available:
        _cuda_module.is_available = _proxy_is_available
        _cuda_module.device_count = _proxy_device_count
        _cuda_module.get_device_name = _proxy_get_device_name
        _cuda_module.empty_cache = _proxy_empty_cache
        if hasattr(_cuda_module, "current_device"):
            _cuda_module.current_device = _proxy_current_device

    globals()["_CUDA_SAVED"] = _save
    globals()["_REAL_CUDA_AVAILABLE"] = _real_cuda_available
    globals()["_XPU_ACTIVE"] = not _real_cuda_available and _xpu_available


def _patch_msst_separator():
    if not globals().get("_XPU_ACTIVE"):
        return
    try:
        from inference.msst_infer import MSSeparator
    except ImportError:
        return

    _orig_init = MSSeparator.__init__

    def _patched_init(self, model_type, model_path, config_path, device, device_ids,
                      output_format, use_tta, store_dirs="results", audio_params=None,
                      logger=None, debug=False, inference_params=None, callback=None):
        xpu_mode = device not in ("cpu", "cuda", "mps") or globals().get("_XPU_ACTIVE")
        if xpu_mode and not globals().get("_REAL_CUDA_AVAILABLE", True):
            device = "xpu"

        init_kwargs = dict(
            model_type=model_type, model_path=model_path, config_path=config_path,
            device=device, device_ids=device_ids, output_format=output_format,
            use_tta=use_tta, store_dirs=store_dirs, audio_params=audio_params,
            logger=logger, debug=debug, callback=callback,
        )
        if inference_params is not None:
            init_kwargs["inference_params"] = inference_params

        import torch.cuda as cuda_mod
        _proxy_saved = cuda_mod.is_available
        cuda_mod.is_available = globals().get("_CUDA_SAVED", {}).get("is_available", cuda_mod.is_available)
        try:
            _orig_init(self, **init_kwargs)
        finally:
            cuda_mod.is_available = _proxy_saved

        if xpu_mode and hasattr(torch, "xpu") and torch.xpu.is_available():
            self.device = f"xpu:{self.device_ids[0]}"
            if hasattr(self, "model") and self.model is not None:
                self.model = self.model.to(self.device)

    MSSeparator.__init__ = _patched_init


def _patch_vr_separator():
    if not globals().get("_XPU_ACTIVE"):
        return
    try:
        from inference.vr_infer import VRSeparator
    except ImportError:
        return

    _orig_setup_torch_device = VRSeparator.setup_torch_device

    @classmethod
    def _patched_setup_torch_device(cls, device, device_ids, logger):
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            if device not in ("cpu", "cuda", "mps") or not globals().get("_REAL_CUDA_AVAILABLE", True):
                device = "xpu"
            logger.info(f"XPU device selected: {device}")
            return device, device_ids
        return _orig_setup_torch_device(device, device_ids, logger)

    VRSeparator.setup_torch_device = _patched_setup_torch_device

    if hasattr(VRSeparator, "del_cache"):
        _orig_del_cache = VRSeparator.del_cache

        def _patched_del_cache(self):
            _orig_del_cache(self)
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                torch.xpu.empty_cache()

        VRSeparator.del_cache = _patched_del_cache


def _patch_spawn():
    """
    注入 multiprocessing.spawn 子进程启动命令行，使子进程自动 import xpu_patch。
    零文件写入，仅在内存中修改子进程的启动参数。
    """
    import multiprocessing.spawn as spawn_mod
    _orig_get_command_line = spawn_mod.get_command_line

    def _patched_get_command_line(**kwds):
        cmdline = list(_orig_get_command_line(**kwds))
        c_idx = None
        for i, arg in enumerate(cmdline):
            if arg == "-c":
                c_idx = i
                break
        if c_idx is not None and c_idx + 1 < len(cmdline):
            cmdline[c_idx + 1] = (
                f"import sys; sys.path.insert(0, r'{PROJECT_ROOT}'); "
                f"import xpu_patch; "
                + cmdline[c_idx + 1]
            )
        return cmdline

    spawn_mod.get_command_line = _patched_get_command_line


def _apply():
    _patch_amp()
    _patch_cuda()
    _patch_spawn()
    _patch_msst_separator()
    _patch_vr_separator()

    if hasattr(torch, "xpu") and not globals().get("_REAL_CUDA_AVAILABLE", True):
        print(f"Intel Arc XPU detected: {torch.xpu.device_count()} device(s)")
        for i in range(torch.xpu.device_count()):
            print(f"  XPU device {i}: {torch.xpu.get_device_name(i)}")
    print("All XPU patches applied successfully")


_apply()