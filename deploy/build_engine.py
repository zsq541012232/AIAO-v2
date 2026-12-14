# -*- coding: utf-8 -*-
"""pth → ONNX → TensorRT engine（目标显卡：Quadro RTX 4000 Turing，sm_75）。

不依赖 onnxruntime，也不依赖 tensorrt / cuda-python 这两个 Python 包
（离线环境通常装不上）：

  - ONNX：torch.onnx.export(model, dummy_input, ONNX_PATH, ...) 直接从 .pth 导出
    （dummy input 写死，导出的是静态 shape 模型，trtexec 不接受 --shapes）
  - 构建：trtexec --onnx=... --saveEngine=... --fp16
  - 校验（可选）：trtexec --loadEngine=... --loadInputs=input:xxx.bin --dumpOutput
    跑一次推理，与 PyTorch 前向的结果比较

脚本仍然负责：
  - 固定输入 shape、FP16、workspace 一次配好，避免每次手抄参数
  - 打印 SM 架构并提示是否符合目标 SM 75，装错 CUDA / TRT 版本时给出提示
  - 找不到 trtexec 时直接报错，并提示 --trtexec / TENSORRT_ROOT / TRTEXEC

用法：
    # 从 .pth 出发（导出 ONNX + 构建 + 校验）
    python deploy/build_engine.py --weights weights/hartmann_best.pth \
        --out weights/hartmann.engine --fp16 --verify

    # 已有 ONNX 时只构建（校验需要 --weights 提供 PyTorch 参考值）
    python deploy/build_engine.py --onnx weights/hartmann.onnx \
        --out weights/hartmann.engine --fp16

等价的 trtexec 命令（脚本运行后也会打印）：
    trtexec --onnx=weights/hartmann.onnx --saveEngine=weights/hartmann.engine \
            --fp16 --memPoolSize=workspace:1024

依赖：TensorRT 自带的 trtexec；--weights 另需 torch + numpy
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

# Quadro RTX 4000 Turing 的 compute capability
TARGET_SM = (7, 5)

FLOAT_TOKEN = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")
LOG_PREFIX = re.compile(r"^\s*(?:\[[^\]]*\]\s*)+")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def parse_args():
    p = argparse.ArgumentParser(description="pth → ONNX → TensorRT engine（调用 trtexec）")
    p.add_argument("--weights", type=str, default=None,
                   help="PyTorch 权重 .pth；给出时用 torch.onnx.export 导出 ONNX，"
                        "并作为 --verify 的参考")
    p.add_argument("--onnx", type=str, default="weights/hartmann.onnx",
                   help="ONNX 路径：给出 --weights 时为导出目标，否则为已有 ONNX")
    p.add_argument("--out", type=str, default="weights/hartmann.engine")
    p.add_argument("--fp16", action="store_true", help="启用 FP16（Turing GPU 支持）")
    p.add_argument("--workspace", type=int, default=1024, help="workspace 上限（MB）")
    p.add_argument("--input_shape", type=str, default="1,2,256,256",
                   help="输入 shape，逗号分隔；用于导出 dummy input 与校验输入")
    p.add_argument("--base_ch", type=int, default=24,
                   help="HartmannFFNet 基础通道数（需与训练时一致）")
    p.add_argument("--opset", type=int, default=17, help="ONNX opset 版本")
    p.add_argument("--trtexec", type=str, default=None,
                   help="trtexec 可执行文件路径（默认按 TRTEXEC / PATH / TENSORRT_ROOT 查找）")
    p.add_argument("--verbose", action="store_true", help="打印 trtexec 详细日志")
    p.add_argument("--verify", action="store_true",
                   help="用 trtexec 跑一次 engine，与 PyTorch 前向比较数值误差"
                        "（需要 --weights）")
    p.add_argument("--tolerance", type=float, default=2e-2,
                   help="允许的最大相对误差（最大绝对误差 / max|ref|）")
    return p.parse_args()


def shape_tuple(text):
    return tuple(int(x) for x in text.split(","))


def find_trtexec(explicit=None):
    """定位 trtexec：显式参数 → TRTEXEC → PATH → 常见 TensorRT 安装位置。"""
    candidates = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("TRTEXEC"):
        candidates.append(os.environ["TRTEXEC"])
    which = shutil.which("trtexec")
    if which:
        candidates.append(which)
    exe = "trtexec.exe" if os.name == "nt" else "trtexec"
    for root in (os.environ.get("TENSORRT_ROOT"),
                 "/usr/src/tensorrt", "/usr/local/TensorRT", "/opt/tensorrt"):
        if root:
            candidates.append(os.path.join(root, "bin", exe))
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def gpu_info():
    """返回 (name, compute_capability_str)，取不到时返回 (None, None)。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True).strip()
        if not out:
            return None, None
        name, cap = out.splitlines()[0].split(",")
        return name.strip(), cap.strip()
    except Exception:
        return None, None


def check_gpu():
    name, cap = gpu_info()
    if name is None:
        print(">>> 未取到 GPU 信息（nvidia-smi 不可用），跳过 SM 校验")
        return
    print(f">>> GPU: {name}  compute capability {cap}")
    try:
        sm = tuple(int(x) for x in cap.split("."))
    except ValueError:
        return
    if sm != TARGET_SM:
        print(f"    提示：当前 SM {sm[0]}.{sm[1]} 与脚本默认目标 "
              f"{TARGET_SM[0]}.{TARGET_SM[1]}（Quadro RTX 4000 Turing）不同，"
              f"engine 只能在与构建机相同 SM 的显卡上使用")


# ---------------------------------------------------------------------------
# pth → ONNX：torch.onnx.export(model, dummy_input, ONNX_PATH, ...)
# ---------------------------------------------------------------------------
def load_model(args):
    """按训练时的方式加载 HartmannFFNet（CPU，eval）。"""
    import torch

    from models import build_model

    shape = shape_tuple(args.input_shape)
    net = build_model("hartmann", base_ch=args.base_ch, in_channels=shape[1])
    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    net.load_state_dict(sd)
    net.eval()
    print(f">>> 权重: {args.weights}")
    print(f"    参数量 {net.num_parameters()/1e6:.3f} M，输出维度 {net.out_dim}")
    return net


def export_onnx(net, args):
    """torch.onnx.export(model, dummy_input, ONNX_PATH, ...)。"""
    import torch

    shape = shape_tuple(args.input_shape)
    dummy_input = torch.rand(*shape)
    os.makedirs(os.path.dirname(os.path.abspath(args.onnx)), exist_ok=True)
    torch.onnx.export(
        net, dummy_input, args.onnx,
        input_names=["input"], output_names=["output"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    size_kb = os.path.getsize(args.onnx) / 1024
    print(f">>> 已导出 ONNX: {args.onnx}  ({size_kb:.0f} KB, opset {args.opset})")
    print(f"    input : {list(shape)}  output: [1, {net.out_dim}]")


def build(args, trtexec):
    # ONNX 由固定 dummy input 导出，是静态 shape 模型，
    # trtexec 对静态模型传 --shapes 会直接报 "Static model does not take explicit shapes"
    cmd = [trtexec,
           f"--onnx={args.onnx}",
           f"--saveEngine={args.out}",
           f"--memPoolSize=workspace:{args.workspace}"]
    if args.fp16:
        cmd.append("--fp16")
    if args.verbose:
        cmd.append("--verbose")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if os.path.exists(args.out):
        os.remove(args.out)

    print(f">>> trtexec: {trtexec}")
    print(">>> 构建 engine（首次构建通常需要 1-5 分钟）...")
    t0 = time.time()
    ret = subprocess.run(cmd)
    if ret.returncode != 0 or not os.path.isfile(args.out):
        raise SystemExit("!!! engine 构建失败（trtexec 返回码 "
                         f"{ret.returncode}）")

    size = os.path.getsize(args.out)
    print(f">>> 已保存: {args.out}  ({size/1e6:.2f} MB, {time.time()-t0:.1f}s)")
    print("\n>>> 等价的 trtexec 命令：")
    print("    " + " ".join(cmd))
    return args.out


# ---------------------------------------------------------------------------
# 校验：engine（trtexec）vs PyTorch
# ---------------------------------------------------------------------------
def parse_dump_output(text, tensor_name, count):
    """从 trtexec --dumpOutput 的输出里取出某个输出张量的前 count 个数值。

    输出格式随 TensorRT 版本略有差异，这里只接受「整行都是数字」的行，
    解析不出来时返回 None，由调用方提示手动检查。
    """
    lines = text.splitlines()
    collecting = False
    vals = []
    for line in lines:
        body = LOG_PREFIX.sub("", line).strip()
        if tensor_name in line:
            collecting = True
            vals = []
            continue
        if not collecting or not body:
            continue
        tokens = body.split()
        if all(FLOAT_TOKEN.match(t) for t in tokens):
            vals.extend(float(t) for t in tokens)
            if len(vals) >= count:
                break
        elif vals:
            break
    if len(vals) < count:
        return None
    return np.asarray(vals[:count], dtype=np.float32)


def verify(args, trtexec, net):
    import torch

    shape = shape_tuple(args.input_shape)
    rng = np.random.default_rng(0)
    # 模拟 8-bit 相机读数，再按部署端预处理缩放（x / NORMALIZE_DIVISOR，
    # 见 deploy/tensorrt_infer.cpp）；网络输入域是 [0,1]
    x = rng.random(shape).astype(np.float32) * 255.0
    x_in = (x / 255.0).astype(np.float32)

    with torch.no_grad():
        ref = net(torch.from_numpy(x_in)).numpy()

    with tempfile.TemporaryDirectory() as tmp:
        x_in.tofile(os.path.join(tmp, "input.bin"))
        # --loadInputs=<name>:<file> 按冒号切分，Windows 绝对路径里的盘符冒号
        # （C:\...）会让 trtexec 把 "input:C" 当成张量名，所以切到临时目录只传文件名
        cmd = [os.path.abspath(trtexec),
               f"--loadEngine={os.path.abspath(args.out)}",
               "--loadInputs=input:input.bin",
               "--dumpOutput",
               "--iterations=1", "--warmUp=0", "--duration=0", "--streams=1"]
        if args.verbose:
            cmd.append("--verbose")
        print(">>> 用 trtexec 跑一次 engine...")
        proc = subprocess.run(cmd, cwd=tmp, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True,
                              errors="replace")
    if proc.returncode != 0:
        print(proc.stdout[-4000:], file=sys.stderr)
        raise SystemExit("!!! trtexec 推理失败")

    got = parse_dump_output(proc.stdout, "output", int(ref.size))
    if got is None:
        print(">>> 未能从 trtexec --dumpOutput 输出中解析出 engine 结果，跳过数值比较")
        print("    可手动执行下面命令查看 engine 输出（在 input.bin 所在目录）：")
        print("    " + " ".join(cmd[:2]) + " --loadInputs=input:input.bin --dumpOutput")
        return

    got = got.reshape(ref.shape)
    err = float(np.abs(ref - got).max())
    rel = err / (float(np.abs(ref).max()) + 1e-12)
    print(f">>> 校验：PyTorch {ref.shape} vs engine {got.shape}")
    print(f"    最大绝对误差 {err:.3e}，相对 {rel:.3e}（相对容差 {args.tolerance:.1e}）")
    if rel > args.tolerance:
        print("    !!! 误差超出容差：若用了 FP16 可先试不加 --fp16 对比")
    else:
        print("    一致 ✓")


def main():
    args = parse_args()

    trtexec = find_trtexec(args.trtexec)
    if trtexec is None:
        raise SystemExit(
            "!!! 找不到 trtexec：请把 TensorRT 的 bin 目录加入 PATH，"
            "或用 --trtexec 指定路径，或设置环境变量 TRTEXEC / TENSORRT_ROOT")

    net = None
    if args.weights:
        if not os.path.exists(args.weights):
            raise SystemExit(f"!!! 找不到权重: {args.weights}")
        net = load_model(args)
        export_onnx(net, args)
    elif not os.path.exists(args.onnx):
        raise SystemExit(f"!!! 找不到 ONNX: {args.onnx}（用 --weights 从 .pth 导出，"
                         "或用 --onnx 指定已有 ONNX）")

    check_gpu()
    build(args, trtexec)
    if args.verify:
        if net is None:
            print(">>> 未提供 --weights，没有 PyTorch 参考值，跳过校验")
        else:
            verify(args, trtexec, net)


if __name__ == "__main__":
    main()
