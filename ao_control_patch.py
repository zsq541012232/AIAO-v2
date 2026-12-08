# -*- coding: utf-8 -*-
"""ao_control.py 的模型加载补丁。

原文件从 `model` 导入已删除的 ZernikeEffNet / ZernikeSiameseResNetCBAM，
这里给出修正后的 WavefrontSensorNN，直接替换原文件中的同名类即可。

改动要点：
  1. 模型映射改为 build_model 注册表，删除已不存在的模型
  2. 新增 hartmann 任务：输出 [1, 296] 展平斜率
  3. 预处理与训练 / 部署统一：
       hartmann：只做 x = raw / img_scale（默认 255），不做 log1p
       zernike ：/255 + log1p（与训练时一致）

用法：在 ao_control.py 中
    from ao_control_patch import WavefrontSensorNN
替换原来的 class WavefrontSensorNN 定义。
"""
import os

import numpy as np
import torch

from models import build_model


class WavefrontSensorNN:
    """兼容 train.py / models / datasets 的推理接口。

    Args:
        model_path:       权重路径
        model_name:       "zernike_unet" | "zernike_resnet" | "hartmann"
        num_modes:        Zernike 系数数量（zernike 任务）
        num_subap:        子孔径数量（hartmann 任务）
        in_channels:      输入通道数
        base_ch:          HartmannFFNet 基础通道
        base_channels:    ZernikeUNet 基础通道
        img_scale:        hartmann 输入缩放（x = raw / img_scale），须与训练
                          --img_scale、部署端 NORMALIZE_DIVISOR 一致
        device:           推理设备
    """

    def __init__(self, model_path=None, model_name="zernike_unet", num_modes=35,
                 num_subap=148, in_channels=2, base_ch=24, base_channels=64,
                 img_scale=255.0, device=None):
        self.model_path = model_path
        self.model_name = model_name
        self.has_model = False
        self.num_modes = num_modes
        self.num_subap = num_subap
        self.in_channels = in_channels
        self.img_scale = img_scale
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.task = "hartmann" if model_name == "hartmann" else "zernike"

        if model_path and os.path.exists(model_path):
            if model_name == "hartmann":
                net = build_model("hartmann", base_ch=base_ch, in_channels=in_channels)
            elif model_name == "zernike_resnet":
                from models import ZernikeNet
                net = ZernikeNet(num_outputs=num_modes, in_channels=in_channels,
                                 weight_path=None)
            else:
                net = build_model(model_name, num_outputs=num_modes,
                                  in_channels=in_channels,
                                  base_channels=base_channels)
            self.model = net.to(self.device)

            ck = torch.load(model_path, map_location=self.device, weights_only=False)
            sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
            self.model.load_state_dict(sd)
            self.model.eval()
            self.has_model = True
            print(f"成功加载模型: {model_name} @ {model_path}")
        else:
            print("未加载模型，交互时将使用高保真模拟器预测（用于流程验证）。")

    def _preprocess(self, img_infocus, img_defocus):
        """zernike：/255 + log1p（与训练一致）；
        hartmann：只做 x = raw / img_scale，不做压缩变换。"""
        stacked = np.stack([img_infocus, img_defocus], axis=-1).astype(np.float32)
        if self.task == "zernike":
            if stacked.max() > 1.0:
                stacked = stacked / 255.0
            x = torch.log1p(torch.from_numpy(stacked).permute(2, 0, 1))
        else:
            if self.img_scale:
                stacked = stacked / self.img_scale
            x = torch.from_numpy(stacked).permute(2, 0, 1)
        return x.unsqueeze(0).to(self.device)          # [1, C, H, W]

    def predict(self, img_infocus, img_defocus):
        """返回预测向量。

        zernike:  [num_modes]
        hartmann: [296] 展平斜率，顺序 [x0,y0,x1,y1,...]
        """
        if not self.has_model:
            return None
        x = self._preprocess(img_infocus, img_defocus)
        with torch.no_grad():
            return self.model(x).detach().cpu().numpy()[0]

    def predict_slopes(self, img_infocus, img_defocus):
        """hartmann 专用：返回 [148, 2] 斜率。"""
        if self.task != "hartmann":
            raise ValueError("predict_slopes 仅用于 hartmann 模型")
        v = self.predict(img_infocus, img_defocus)
        return None if v is None else v.reshape(self.num_subap, 2)
