# -*- coding: utf-8 -*-
"""向后兼容转发层 —— 原 model.py。

新代码请用 `from models import ...`。本文件保留是为了让旧脚本
（train_adapter.py / train_learn_merge.py / train_continual.py / ao_control.py）
的 `from model import ZernikeUNet, ...` 继续可用。

已删除的模型（仓库中无实现或不再维护）：
    ZernikeViT / ZernikeEffNet / ZernikeSiamese* / ZernikeMamba* / ZernikeDualCrossNet
"""
import warnings

from models import (CBAM, ConsistentUnderCorrectLoss, DoubleConv, Down,
                    HartmannFFNet, SignMarginLoss, SignMarginShrinkLoss,
                    SignWeightedMSELoss, SlopeLoss, ZernikeNet, ZernikeUNet,
                    build_model, list_models)

_REMOVED = {
    "ZernikeViT", "ZernikeEffNet", "ZernikeSiameseViTAttnResRoPE",
    "ZernikeSiameseResNetCBAM", "ZernikeDualCrossNet", "ZernikeUNetMambaDeepFusion",
    "ZernikeFusionMambaPure", "ZernikeMambaPure",
}


def __getattr__(name):
    if name in _REMOVED:
        raise ImportError(
            f"'{name}' 已从本项目删除。保留的模型: {list_models()}。"
            f"如需 Transformer / EfficientNet / Mamba 路线，请从 torchvision 或第三方库引入。")
    raise AttributeError(f"module 'model' has no attribute '{name}'")


__all__ = ["CBAM", "DoubleConv", "Down", "ZernikeNet", "ZernikeUNet",
           "HartmannFFNet", "SignMarginLoss", "SignMarginShrinkLoss",
           "SignWeightedMSELoss", "ConsistentUnderCorrectLoss", "SlopeLoss",
           "build_model", "list_models"]
