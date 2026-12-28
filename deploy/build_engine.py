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
    # 从 .pth 出发（导出 ONNX + 构建 + 校验）—— 默认 --model auto 自动识别任务与结构
    python deploy/build_engine.py --weights weights/hartmann_best.pth \
        --out weights/hartmann.engine --fp16 --verify

    # Shack-Hartmann 子孔径阵列去噪补全模型（输入/输出均为 [1,1,256,256]）
    python deploy/build_engine.py --weights weights/shack_best.pth --model shack \
        --out weights/shack.engine --fp16 --verify

    # 已有 ONNX 时只构建（校验需要 --weights 提供 PyTorch 参考值）
    python deploy/build_engine.py --onnx weights/hartmann.onnx \
        --out weights/hartmann.engine --fp16

等价的 trtexec 命令（脚本运行后也会打印）：
    trtexec --onnx=weights/hartmann.onnx --saveEngine=weights/hartmann.engine \
            --fp16 --memPoolSize=workspace:1024

依赖：TensorRT 自带的 trtexec；--weights 另需 torch + numpy
"""
import argparse
import inspect
import json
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
    p.add_argument("--model", type=str, default="auto",
                   choices=["auto", "hartmann", "shack"],
                   help="模型类型（C++ 部署仅支持 hartmann 斜率与 shack 图像复原，不支持 zernike 系数回归）；"
                        "默认 auto 从 checkpoint 的 model_name / model_config / args 识别")
    p.add_argument("--onnx", type=str, default=None,
                   help="ONNX 路径：给出 --weights 时为导出目标（默认 <out 去扩展名>.onnx），"
                        "否则为已有 ONNX")
    p.add_argument("--out", type=str, default=None,
                   help="engine 输出路径（默认 weights/hartmann.engine 或 weights/shack.engine）")
    p.add_argument("--fp16", action="store_true", help="启用 FP16（Turing GPU 支持）")
    p.add_argument("--workspace", type=int, default=1024, help="workspace 上限（MB）")
    p.add_argument("--input_shape", type=str, default=None,
                   help="输入 shape，逗号分隔；不给时按模型/训练配置推断"
                        "（hartmann 1,2,256,256；shack 1,1,256,256）")
    p.add_argument("--base_ch", type=int, default=None,
                   help="卷积基础通道（不给时从 checkpoint 读取，hartmann 默认 24，shack 默认 32）")
    p.add_argument("--base_channels", type=int, default=None, help="仅历史兼容保留（zernike 不支持导出到 C++）")
    p.add_argument("--opset", type=int, default=17, help="ONNX opset 版本")
    p.add_argument("--trtexec", type=str, default=None,
                   help="trtexec 可执行文件路径（默认按 TRTEXEC / PATH / TENSORRT_ROOT 查找）")
    p.add_argument("--verbose", action="store_true", help="打印 trtexec 详细日志")
    p.add_argument("--verify", action="store_true",
                   help="用 trtexec 跑一次 engine，与 PyTorch 前向比较数值误差"
                        "（需要 --weights；误差超容差或解析失败以非 0 码退出）")
    p.add_argument("--export_only", action="store_true",
                   help="只导出 ONNX 与 <out 去扩展名>.config.json sidecar（需要 --weights），"
                        "不调用 trtexec（无 GPU / 无 TensorRT 机器也可执行）")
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
def _resolve_model_name(args, ck):
    if args.model and args.model != "auto":
        return args.model
    if isinstance(ck, dict):
        if ck.get("model_name"):
            return ck["model_name"]
        sa = ck.get("args") or {}
        t = sa.get("task")
        if t == "shack":
            return "shack"
        if t == "hartmann":
            return "hartmann"
        if t == "zernike" or sa.get("model", "").startswith("zernike"):
            return sa.get("model") or "zernike_unet"
        if sa.get("model"):
            return sa["model"]
    if args.onnx and "shack" in os.path.basename(args.onnx).lower():
        return "shack"
    return "hartmann"


def resolve_paths_and_shape(args):
    """根据 checkpoint 与 --model 补全默认 ONNX/engine 路径与输入 shape。"""
    ck = None
    if args.weights and os.path.exists(args.weights):
        import torch
        ck = torch.load(args.weights, map_location="cpu", weights_only=True)
    model_name = _resolve_model_name(args, ck)
    if str(model_name).startswith("zernike"):
        raise SystemExit(
            f"!!! C++ 部署封装不支持 zernike 系数回归模型（识别为 {model_name}）：其训练预处理含 log1p 且输出为 "
            "Zernike 系数而非子孔径斜率。C++ ModelKind 仅支持 hartmann（斜率）与 shack（图像复原）；"
            "如需部署 zernike 请在 Python 侧自行封装推理前处理。")
    if model_name not in ("hartmann", "shack"):
        raise SystemExit(f"!!! 无法识别的部署模型类型 {model_name}，仅支持 hartmann / shack")
    args._model_name = model_name
    default_stem = model_name
    if args.out is None:
        args.out = f"weights/{default_stem}.engine"
    if args.onnx is None:
        if args.weights:
            args.onnx = os.path.splitext(args.out)[0] + ".onnx"
        else:
            args.onnx = f"weights/{default_stem}.onnx"

    if args.input_shape is None:
        mcfg = (ck.get("model_config") or {}) if isinstance(ck, dict) else {}
        sa = (ck.get("args") or {}) if isinstance(ck, dict) else {}
        if ck is None and args.onnx and os.path.isfile(args.onnx):
            try:
                import onnx
                m = onnx.load(args.onnx)
                dims = [int(d.dim_value) for d in m.graph.input[0].type.tensor_type.shape.dim]
                odims = [int(d.dim_value) for d in m.graph.output[0].type.tensor_type.shape.dim]
                if len(dims) == 4 and all(d > 0 for d in dims):
                    args.input_shape = ",".join(str(d) for d in dims)
                if len(odims) >= 2 and all(d > 0 for d in odims):
                    args._out_shape = odims
            except Exception as e:
                print(f"    提示：未能从 ONNX 读取输入 shape（{e}），使用默认推断值")
        if args.input_shape is None:
            if model_name == "shack":
                hw = int(mcfg.get("image_size") or sa.get("image_size") or 256)
                args.input_shape = f"1,{int(mcfg.get('in_channels', 1))},{hw},{hw}"
            else:
                hw = int(sa.get("image_size") or 256)
                ic = mcfg.get("in_channels") or len(str(sa.get("prefixes", "IFimg,DFimg")).split(","))
                args.input_shape = f"1,{ic},{hw},{hw}"
    print(f">>> 模型: {model_name}  input_shape: {args.input_shape}  out: {args.out}")


def load_model(args):
    """按 checkpoint 的 model_config / args 加载对应任务模型（CPU，eval）。"""
    import torch

    from models import build_model

    shape = shape_tuple(args.input_shape)
    ck = torch.load(args.weights, map_location="cpu", weights_only=True)
    sa = (ck.get("args") or {}) if isinstance(ck, dict) else {}
    mcfg = dict((ck.get("model_config") or {})) if isinstance(ck, dict) else {}
    model_name = getattr(args, "_model_name", None) or _resolve_model_name(args, ck)

    if model_name == "shack":
        kw = dict(num_subap=int(mcfg.get("num_subap", sa.get("num_subap", 148))),
                  cell_px=int(mcfg.get("cell_px", sa.get("cell_px", 16))),
                  outer_radius=float(mcfg.get("outer_radius", sa.get("outer_radius", 0.90))),
                  image_size=int(shape[-1]),
                  in_channels=int(shape[1]),
                  base_ch=int(args.base_ch or mcfg.get("base_ch") or sa.get("base_ch") or 32),
                  dim=int(mcfg.get("dim", sa.get("dim", 128))),
                  depth=int(mcfg.get("depth", sa.get("depth", 6))),
                  heads=int(mcfg.get("heads", sa.get("heads", 4))),
                  use_cell_mask=bool(mcfg.get("use_cell_mask", not sa.get("no_cell_mask", False))))
    elif model_name == "hartmann":
        kw = dict(num_subap=int(mcfg.get("num_subap", sa.get("num_subap", 148))),
                  in_channels=int(shape[1]),
                  base_ch=int(args.base_ch or mcfg.get("base_ch") or sa.get("base_ch") or 24))
    else:
        raise ValueError(f"load_model 不支持模型类型 {model_name}（仅支持 hartmann / shack）")
    net = build_model(model_name, **kw)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    net.load_state_dict(sd, strict=True)
    net.eval()
    with torch.no_grad():
        out = net(torch.rand(*shape))
    args._out_shape = list(out.shape)
    args._model_kwargs = kw
    print(f">>> 权重: {args.weights}")
    print(f"    参数量 {sum(p.numel() for p in net.parameters())/1e6:.3f} M，"
          f"输入 {list(shape)} → 输出 {args._out_shape}")
    return net


def export_onnx(net, args):
    """torch.onnx.export(model, dummy_input, ONNX_PATH, ...)（兼容各版本 dynamo 参数）。"""
    import torch

    shape = shape_tuple(args.input_shape)
    dummy_input = torch.rand(*shape)
    os.makedirs(os.path.dirname(os.path.abspath(args.onnx)), exist_ok=True)
    kw = dict(input_names=["input"], output_names=["output"],
              opset_version=args.opset, do_constant_folding=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False      # 显式走 TorchScript 静态图导出（无需 onnxscript）
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning,
                                message=".*legacy TorchScript-based ONNX export.*")
        torch.onnx.export(net, dummy_input, args.onnx, **kw)
    size_kb = os.path.getsize(args.onnx) / 1024
    print(f">>> 已导出 ONNX: {args.onnx}  ({size_kb:.0f} KB, opset {args.opset})")
    print(f"    input : {list(shape)}  output: {getattr(args, '_out_shape', None)}")


def save_sidecar(args):
    """在 engine 旁写出预处理 / 形状约定 JSON，便于 C++ 与上位机核对参数。"""
    mkwargs = getattr(args, "_model_kwargs", {}) or {}
    is_shack = getattr(args, "_model_name", "hartmann") == "shack"
    sa, meta = {}, {}
    if args.weights and os.path.exists(args.weights):
        import torch
        ck = torch.load(args.weights, map_location="cpu", weights_only=True)
        if isinstance(ck, dict):
            if isinstance(ck.get("args"), dict):
                sa = ck["args"]
            if isinstance(ck.get("meta"), dict):
                meta = ck["meta"]

    if is_shack:
        preprocess = {
            "kind": "shack_image",
            "center": False,
            "note": "固定微透镜晶格，严禁整幅质心归中；x = raw / img_scale，裁剪到 [0,1]；C++ 自动读取 u8_scale/u16_scale",
            "u8_scale": 255.0,
            "u16_scale": 65535.0,
            "clip01": True,
        }
    else:
        from common import parse_img_scale
        iscale = meta.get("img_scale", sa.get("img_scale", 255.0))
        try:
            iscale_parsed = parse_img_scale(iscale, 255.0)
        except (TypeError, ValueError):
            iscale_parsed = 255.0
        divisor = float(iscale_parsed) if isinstance(iscale_parsed, (int, float)) else 255.0
        preprocess = {
            "kind": "slope_psf",
            "divisor": divisor,
            "img_scale_raw": iscale,
            "center": (False if sa.get("no_center", False) else True),
            "center_thr": float(meta.get("center_thr", sa.get("center_thr", 0.05))),
            "note": "C++ loadEngine 自动读取 divisor / center / center_thr（仅作用于 kSlopes 模型）",
        }
    sidecar = {
        "model_name": getattr(args, "_model_name", None),
        "engine": os.path.abspath(args.out),
        "onnx": os.path.abspath(args.onnx),
        "input_shape": shape_tuple(args.input_shape),
        "output_shape": getattr(args, "_out_shape", None),
        "bindings": {"input": "input", "output": "output"},
        "cpp_model_kind": 1 if is_shack else 0,
        "preprocess": preprocess,
        "geometry": {
            "num_subap": mkwargs.get("num_subap"),
            "cell_px": mkwargs.get("cell_px"),
            "outer_radius": mkwargs.get("outer_radius"),
            "image_size": (shape_tuple(args.input_shape)[2]
                           if len(shape_tuple(args.input_shape)) == 4 else None),
        },
    }
    path = os.path.splitext(args.out)[0] + ".config.json"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2, ensure_ascii=False)
    print(f">>> 预处理配置 sidecar: {path}")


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

    按单词边界匹配张量名（避免误匹配 input 中的子串或其他张量），只接受整行数字。
    """
    lines = text.splitlines()
    collecting = False
    vals = []
    pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(tensor_name) + r"(?![A-Za-z0-9_])")
    for line in lines:
        body = LOG_PREFIX.sub("", line).strip()
        if not collecting and pat.search(body):
            collecting = True
            vals = []
            # 同行冒号/等号后若直接跟数值也尝试解析
            tail = re.split(r"[:=]", body, maxsplit=1)
            if len(tail) == 2 and tail[1].strip():
                toks = tail[1].split()
                if all(FLOAT_TOKEN.match(t) for t in toks):
                    vals.extend(float(t) for t in toks)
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
    """用 trtexec 推理并对比 PyTorch 输出（校验网络图本身；C++ 端预处理不在 engine 内）。"""
    import torch

    shape = shape_tuple(args.input_shape)
    rng = np.random.default_rng(0)
    x_in = rng.random(shape).astype(np.float32)      # 网络输入域 [0, 1]

    with torch.no_grad():
        ref = net(torch.from_numpy(x_in)).numpy()

    keep_dir = None
    with tempfile.TemporaryDirectory() as tmp:
        x_in.tofile(os.path.join(tmp, "input.bin"))
        # --loadInputs=<name>:<file> 按冒号切分，Windows 路径盘符冒号会导致歧义，故切到临时目录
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
        got = parse_dump_output(proc.stdout, "output", int(ref.size))
        if proc.returncode != 0 or got is None:
            # 保留现场，避免提示用户在已删除的临时目录里执行命令
            import shutil as _shutil
            keep_dir = tempfile.mkdtemp(prefix="trtexec_verify_fail_")
            _shutil.copy2(os.path.join(tmp, "input.bin"), os.path.join(keep_dir, "input.bin"))

    if proc.returncode != 0:
        print(proc.stdout[-4000:], file=sys.stderr)
        raise SystemExit(f"!!! trtexec 推理失败（返回码 {proc.returncode}）；input.bin 保留在 {keep_dir}")
    if got is None:
        print(proc.stdout[-3000:], file=sys.stderr)
        print(f"!!! 未能从 --dumpOutput 解析出 output（共需 {ref.size} 个浮点数），校验失败", file=sys.stderr)
        print(f"    复现：cd {keep_dir} && " + " ".join(cmd[:2])
              + " --loadInputs=input:input.bin --dumpOutput", file=sys.stderr)
        raise SystemExit(3)

    got = got.reshape(ref.shape)
    err = float(np.abs(ref - got).max())
    rel = err / (float(np.abs(ref).max()) + 1e-12)
    print(f">>> 校验：PyTorch {ref.shape} vs engine {got.shape}")
    print(f"    最大绝对误差 {err:.3e}，相对 {rel:.3e}（相对容差 {args.tolerance:.1e}）")
    if rel > args.tolerance or not np.isfinite(rel):
        print("    !!! 误差超出容差：若用了 FP16 可先试不加 --fp16 对比")
        raise SystemExit(2)
    print("    一致 ✓")


def main():
    args = parse_args()
    resolve_paths_and_shape(args)

    if args.export_only:
        if not args.weights:
            raise SystemExit("!!! --export_only 需要同时指定 --weights (.pth)")
        if not os.path.exists(args.weights):
            raise SystemExit(f"!!! 找不到权重: {args.weights}")
        net = load_model(args)
        export_onnx(net, args)
        save_sidecar(args)
        print(">>> --export_only 完成（未构建 engine）")
        return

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
    save_sidecar(args)
    if args.verify:
        if net is None:
            print(">>> 未提供 --weights，没有 PyTorch 参考值，跳过校验")
        else:
            verify(args, trtexec, net)


if __name__ == "__main__":
    main()
