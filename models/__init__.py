# -*- coding: utf-8 -*-
"""模型包。

推荐用法：
    from models import build_model
    net = build_model("hartmann", base_ch=24)
"""
from .blocks import CBAM, ConvBNAct, DoubleConv, Down, DownRes, ResBlock, Up
from .hartmann import HartmannFFNet
from .hartmann_geometry import build_circular_subap_coords, grid_spacing_from_coords
from .losses import (ShackRestoreLoss, SlopeLoss, WeightedSlopeLoss,
                     slope_loss_per_sample)
from .shack import ShackRestoreNet
from .zernike import ZernikeNet, ZernikeUNet

#: 任务名 → (模型类, 构造函数关键字)
_REGISTRY = {
    "zernike_resnet": ZernikeNet,
    "zernike_unet": ZernikeUNet,
    "hartmann": HartmannFFNet,
    "shack": ShackRestoreNet,
}


def build_model(name, **kwargs):
    """按名字构建模型。

    Args:
        name:   "hartmann" | "shack" | "zernike_resnet" | "zernike_unet"
        kwargs: 透传给模型构造函数
    """
    if name not in _REGISTRY:
        raise KeyError(f"未知模型 '{name}'，可选: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def list_models():
    return sorted(_REGISTRY)


__all__ = [
    "CBAM", "ConvBNAct", "DoubleConv", "Down", "DownRes", "ResBlock", "Up",
    "HartmannFFNet", "ShackRestoreNet", "ZernikeNet", "ZernikeUNet",
    "build_circular_subap_coords", "grid_spacing_from_coords",
    "SlopeLoss", "WeightedSlopeLoss", "slope_loss_per_sample", "ShackRestoreLoss",
    "build_model", "list_models",
]
