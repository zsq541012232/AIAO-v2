# -*- coding: utf-8 -*-
"""导出 ONNX，对接 AO-model-inference-api（TensorRT）。

推理端约定（见 AO-model-inference-api/tensorrt_infer.cpp）：
  - engine 只有两个 binding，名字必须是 "input" / "output"
  - input : NCHW [1, 2, 256, 256] float32，**原始图像，推理端无预处理**
  - output: [1, 296] float32，展平顺序 [x0, y0, x1, y1, ...]
  - batch 固定为 1

用法：
    python export_onnx.py --weights weights/hartmann_hartmann_best.pth \
        --out weights/hartmann.onnx --verify
"""
import argparse
import os

import numpy as np
import torch

from models import build_model


def parse_args():
    p = argparse.ArgumentParser(description="导出 ONNX")
    p.add_argument("--weights", type=str, required=True)
    p.add_argument("--out", type=str, default="weights/hartmann.onnx")
    p.add_argument("--base_ch", type=int, default=24)
    p.add_argument("--in_channels", type=int, default=2)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--fp16", action="store_true", help="导出后给出 TensorRT FP16 建议命令")
    p.add_argument("--verify", action="store_true", help="用 onnxruntime 校验数值一致")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    net = build_model("hartmann", base_ch=args.base_ch,
                      in_channels=args.in_channels)
    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    net.load_state_dict(sd)
    net.eval()
    print(f">>> 权重: {args.weights}")
    print(f"    参数量 {net.num_parameters()/1e6:.3f} M，"
          f"输出维度 {net.out_dim}")

    dummy = torch.rand(1, args.in_channels, args.image_size, args.image_size)
    torch.onnx.export(
        net, dummy, args.out,
        input_names=["input"], output_names=["output"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    size_kb = os.path.getsize(args.out) / 1024
    print(f">>> 已导出: {args.out}  ({size_kb:.0f} KB, opset {args.opset})")
    print(f"    input : [1, {args.in_channels}, {args.image_size}, {args.image_size}]")
    print(f"    output: [1, {net.out_dim}]  展平顺序 [x0,y0,x1,y1,...]")

    if args.verify:
        try:
            import onnxruntime as ort
        except ImportError:
            print(">>> 未安装 onnxruntime，跳过校验（pip install onnxruntime）")
        else:
            sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
            x = np.random.rand(1, args.in_channels, args.image_size,
                               args.image_size).astype(np.float32)
            with torch.no_grad():
                ref = net(torch.from_numpy(x)).numpy()
            got = sess.run(["output"], {"input": x})[0]
            err = float(np.abs(ref - got).max())
            print(f">>> ONNX 校验: PyTorch {ref.shape} vs ONNX {got.shape}，"
                  f"最大绝对误差 {err:.3e}")
            if err > 1e-3:
                raise SystemExit("!!! 数值不一致，请检查导出")
            print("    一致 ✓")

    if args.fp16:
        print("\n>>> 下一步：构建 TensorRT engine")
        print(f"    python deploy/build_engine.py --onnx={args.out} "
              f"--out=weights/hartmann.engine --fp16 --verify")
        print("    或直接用 trtexec：")
        print(f"    trtexec --onnx={args.out} --saveEngine=hartmann.engine \\")
        print(f"            --fp16 --memPoolSize=workspace:1024 --shapes=input:1x"
              f"{args.in_channels}x{args.image_size}x{args.image_size}")


if __name__ == "__main__":
    main()
