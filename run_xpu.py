"""
Intel Arc (XPU) 启动包装器 — 在 webUI.py 之前注入 xpu_patch。

用法:
    python run_xpu.py                     # 等同于 python webUI.py
    python run_xpu.py -p 8080 --debug     # 参数透传
    python run_xpu.py --webview           # 启动 webview-gui 模式

原理:
    import xpu_patch 会立即应用所有 monkey-patch，包括 multiprocessing.spawn 注入。
    spawn 注入确保推理子进程也能自动加载 xpu_patch（零文件写入）。
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["PYTHONPATH"] = (
    PROJECT_ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")
).rstrip(os.pathsep)

import xpu_patch  # noqa: E402

import runpy

webview_mode = "--webview" in sys.argv
if webview_mode:
    sys.argv.remove("--webview")
    target = "webview-gui.py"
else:
    target = "webUI.py"

sys.argv[0] = target
runpy.run_path(target, run_name="__main__")