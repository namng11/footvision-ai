from __future__ import annotations

import json
import platform
import time
from pathlib import Path


def get_ram_gb() -> float | None:
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return round(stat.ullTotalPhys / (1024**3), 2)
    except Exception:
        return None


def main() -> int:
    report: dict[str, object] = {}
    report["python_version"] = platform.python_version()
    report["platform"] = platform.platform()

    try:
        import torch

        report["torch_version"] = torch.__version__
        report["cuda_available"] = torch.cuda.is_available()
        report["cuda_version"] = torch.version.cuda
        report["cudnn_version"] = torch.backends.cudnn.version()
        report["gpu_count"] = torch.cuda.device_count()
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            report["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            report["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            # quick tensor op on GPU
            t0 = time.perf_counter()
            a = torch.randn((1024, 1024), device="cuda")
            b = torch.randn((1024, 1024), device="cuda")
            c = (a @ b).sum().item()
            torch.cuda.synchronize()
            report["gpu_tensor_op_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            report["gpu_tensor_op_ok"] = True
            report["gpu_tensor_result_sample"] = float(c)
        else:
            # CPU smoke tensor op
            t0 = time.perf_counter()
            a = torch.randn((512, 512))
            b = torch.randn((512, 512))
            _ = (a @ b).sum().item()
            report["cpu_tensor_op_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            report["gpu_tensor_op_ok"] = False
    except Exception as e:
        report["torch_error"] = str(e)

    try:
        import cv2

        report["opencv_version"] = cv2.__version__
    except Exception as e:
        report["opencv_error"] = str(e)

    try:
        import ultralytics
        from ultralytics import __version__ as ul_ver

        report["ultralytics_version"] = ul_ver
    except Exception as e:
        report["ultralytics_error"] = str(e)

    report["ram_gb"] = get_ram_gb()

    out = Path("outputs")
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / "environment_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nSaved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
