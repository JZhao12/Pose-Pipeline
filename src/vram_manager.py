"""全仓共享 SAM 2.1 模型池与 24 GB GPU 显存阶段调度器。

职责：
1. 进程内共享单份 SAM 2.1 Hiera-Large 权重（避免 Sam2PromptSegmentor / CNOSService / CnosReDetector 重复占用 2-3 份显存）。
2. 提供显式 CPU 卸载 / GPU 恢复调度（`offload_for_reconstruction` / `restore_for_tracking`），
   确保 24 GB 显卡在运行 SAM 3D Objects 重建前释放 >21.5 GB 显存，摆脱 3 阶段 CPU<->GPU 慢搬运。
"""
from __future__ import annotations

import gc
import logging
import os
import sys
import threading
from typing import Any, Dict, Optional, Tuple

_SAM2_LOCK = threading.Lock()
_SHARED_SAM2_CACHE: Dict[Tuple[str, str, bool], Any] = {}


def _same_torch_device(dev_a: Any, dev_b: Any) -> bool:
    """比较两个 torch.device 是否指向同一逻辑设备（将 'cuda' 与 'cuda:<current>' 归一化对齐）。"""
    import torch

    da = torch.device(dev_a)
    db = torch.device(dev_b)
    if da.type != db.type:
        return False
    if da.type == "cuda":
        cur_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        ia = cur_idx if da.index is None else int(da.index)
        ib = cur_idx if db.index is None else int(db.index)
        return ia == ib
    return da.index == db.index


def get_shared_sam2_model(
    model_cfg: str,
    checkpoint_path: str,
    device: str = "cuda",
    apply_postprocessing: bool = False,
    loader_fn=None,
) -> Any:
    """获取或构建进程级共享 SAM 2.1 模型实例，并确保其位于目标设备上。"""
    import torch

    abs_ckpt = os.path.abspath(str(checkpoint_path))
    key = (str(model_cfg), abs_ckpt, bool(apply_postprocessing))
    resolved_device = str(device)
    if resolved_device.startswith("cuda") and not torch.cuda.is_available():
        resolved_device = "cpu"

    with _SAM2_LOCK:
        model = _SHARED_SAM2_CACHE.get(key)
        if model is None:
            if loader_fn is None:
                raise RuntimeError("get_shared_sam2_model 首次加载必须提供 loader_fn")
            model = loader_fn(
                model_cfg=model_cfg,
                checkpoint_path=abs_ckpt,
                device=resolved_device,
                apply_postprocessing=apply_postprocessing,
            )
            _SHARED_SAM2_CACHE[key] = model
            logging.info(f"共享 SAM 2.1 模型池已缓存权重: {os.path.basename(abs_ckpt)} -> {resolved_device}")
        else:
            try:
                cur_dev = next(model.parameters()).device
                if not _same_torch_device(cur_dev, resolved_device):
                    model.to(resolved_device).eval()
            except Exception as exc:
                logging.warning(f"共享 SAM 2.1 迁移至 {resolved_device} 失败：{exc}")
        return model


def offload_shared_sam2_to_cpu() -> None:
    """将共享池中全部 SAM 2.1 模型权重卸载至 CPU 内存以腾出显存。"""
    import torch

    with _SAM2_LOCK:
        for model in _SHARED_SAM2_CACHE.values():
            try:
                model.to("cpu")
            except Exception as exc:
                logging.debug(f"共享 SAM 2.1 卸载至 CPU 跳过：{exc}")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def restore_shared_sam2_to_gpu(device: str = "cuda") -> None:
    """将共享池中 SAM 2.1 模型恢复至目标 GPU。"""
    import torch

    if str(device).startswith("cuda") and not torch.cuda.is_available():
        return
    with _SAM2_LOCK:
        for model in _SHARED_SAM2_CACHE.values():
            try:
                model.to(device).eval()
            except Exception as exc:
                logging.debug(f"共享 SAM 2.1 恢复至 {device} 跳过：{exc}")


def offload_components_for_reconstruction(
    *,
    model_pool: Any = None,
    cnos_service: Any = None,
    sam2_segmentor: Any = None,
    redetector: Any = None,
) -> Dict[str, Any]:
    """在启动 Model-Free 3D 重建（尤其 SAM 3D）前将全部追踪/检测模型卸载至 CPU，最大化空闲显存。"""
    import torch

    report: Dict[str, Any] = {"offloaded": []}
    for name, comp in (
        ("sam2_segmentor", sam2_segmentor),
        ("cnos_service", cnos_service),
        ("redetector", redetector),
        ("model_pool", model_pool),
    ):
        if comp is None:
            continue
        fn = getattr(comp, "offload_to_cpu", None)
        if callable(fn):
            try:
                fn()
                report["offloaded"].append(name)
            except Exception as exc:
                logging.warning(f"VRAM 调度卸载 {name} 失败（继续运行）：{exc}")

    offload_shared_sam2_to_cpu()
    # 同步释放 LoFTR 缓存：清理所有已加载命名空间别名，避免双路径导入脑裂残留显存
    cleared_any_loftr = False
    for _pe_mod_name in ("src.model_free.pose_estimator", "model_free.pose_estimator"):
        _pe_mod = sys.modules.get(_pe_mod_name)
        _clear_fn = getattr(_pe_mod, "clear_loftr_cache", None) if _pe_mod is not None else None
        if callable(_clear_fn):
            try:
                _clear_fn()
                cleared_any_loftr = True
            except Exception:
                pass
    if not cleared_any_loftr:
        try:
            try:
                from src.model_free.pose_estimator import clear_loftr_cache
            except ImportError:
                from model_free.pose_estimator import clear_loftr_cache
            clear_loftr_cache()
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            report["free_vram_gb"] = round(free_b / (1024.0 ** 3), 2)
            report["total_vram_gb"] = round(total_b / (1024.0 ** 3), 2)
            logging.info(
                f"VRAM 重建前调度完成：已卸载 {report['offloaded']}，"
                f"当前可用显存 {report['free_vram_gb']:.2f}/{report['total_vram_gb']:.2f} GB"
            )
        except Exception:
            pass
    return report


def restore_components_after_reconstruction(
    *,
    model_pool: Any = None,
    cnos_service: Any = None,
    sam2_segmentor: Any = None,
    redetector: Any = None,
) -> None:
    """重建结束后按需将追踪/检测模型及共享 SAM 2.1 恢复至 GPU。"""
    restore_shared_sam2_to_gpu()
    for name, comp in (
        ("model_pool", model_pool),
        ("cnos_service", cnos_service),
        ("sam2_segmentor", sam2_segmentor),
        ("redetector", redetector),
    ):
        if comp is None:
            continue
        fn = getattr(comp, "restore_to_gpu", None)
        if callable(fn):
            try:
                fn()
            except Exception as exc:
                logging.warning(f"VRAM 调度恢复 {name} 失败：{exc}")


# 将 'vram_manager' 与 'src.vram_manager' 延迟双向收敛为同一单例模块对象，
# 绝不在父包 'src' 尚未加载时预填 'src.vram_manager'（防止 PEP 420 命名空间与 cnosv2 冲突）。
_SELF_MOD = sys.modules.get(__name__)
if _SELF_MOD is not None:
    _other_name = (
        "vram_manager"
        if __name__ == "src.vram_manager"
        else ("src.vram_manager" if __name__ == "vram_manager" else None)
    )
    _existing = sys.modules.get(_other_name) if _other_name else None
    if _existing is not None and _existing is not _SELF_MOD:
        _SHARED_SAM2_CACHE = getattr(_existing, "_SHARED_SAM2_CACHE", _SHARED_SAM2_CACHE)
        _SAM2_LOCK = getattr(_existing, "_SAM2_LOCK", _SAM2_LOCK)
        sys.modules[__name__] = _existing
    elif __name__ == "src.vram_manager":
        sys.modules["vram_manager"] = _SELF_MOD
