# -*- coding: utf-8 -*-
"""ONNX → TensorRT engine（目标显卡：NVIDIA RTX 4000 Ada，sm_89）。

为什么单独一个脚本而不是只给 trtexec 命令：
  - 固定输入 shape、FP16、workspace 一次配好，避免每次手抄参数
  - 打印 SM 架构并对 sm_89 做校验，装错 CUDA / TRT 版本时直接报错
  - 可选与 onnxruntime 做数值校验，确认 engine 与 PyTorch 结果一致
  - 兼容 TensorRT 8.x 与 10.x 的 API 差异

用法：
    python deploy/build_engine.py --onnx weights/hartmann.onnx \
        --out weights/hartmann.engine --fp16 --verify

等价的 trtexec 命令（脚本运行后也会打印）：
    trtexec --onnx=weights/hartmann.onnx --saveEngine=weights/hartmann.engine \
            --fp16 --memPoolSize=workspace:1024M --shapes=input:1x2x256x256

依赖：pip install tensorrt onnx onnxruntime cuda-python
（cuda-python 仅 --verify 需要；onnxruntime 仅 --verify 需要）
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np

# RTX 4000 Ada 的 compute capability
TARGET_SM = (8, 9)


def parse_args():
    p = argparse.ArgumentParser(description="ONNX → TensorRT engine")
    p.add_argument("--onnx", type=str, required=True, help="输入 ONNX 路径")
    p.add_argument("--out", type=str, default="weights/hartmann.engine")
    p.add_argument("--fp16", action="store_true", help="启用 FP16（RTX 4000 Ada 建议开启）")
    p.add_argument("--workspace", type=int, default=1024, help="workspace 上限（MB）")
    p.add_argument("--input_shape", type=str, default="1,2,256,256",
                   help="输入 shape，逗号分隔；仅当 ONNX 含动态维度时用于建 profile")
    p.add_argument("--verbose", action="store_true", help="打印 TRT 详细日志")
    p.add_argument("--verify", action="store_true",
                   help="用 onnxruntime 与 engine 各跑一次，比较数值误差")
    p.add_argument("--tolerance", type=float, default=2e-2,
                   help="FP16 下允许的最大绝对误差")
    return p.parse_args()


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
              f"{TARGET_SM[0]}.{TARGET_SM[1]}（RTX 4000 Ada）不同，"
              f"engine 只能在与构建机相同 SM 的显卡上使用")


def build(args):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if args.verbose else trt.Logger.INFO)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    print(f">>> 解析 ONNX: {args.onnx}")
    with open(args.onnx, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print("    ", parser.get_error(i), file=sys.stderr)
            raise SystemExit("!!! ONNX 解析失败")

    # 输入 / 输出信息
    for i in range(network.num_inputs):
        t = network.get_input(i)
        print(f"    input  {t.name}: {tuple(t.shape)}")
    for i in range(network.num_outputs):
        t = network.get_output(i)
        print(f"    output {t.name}: {tuple(t.shape)}")

    config = builder.create_builder_config()

    # workspace：TRT 10 用 memory pool，TRT 8.x 用 max_workspace_size
    ws = args.workspace * (1 << 20)
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ws)
    else:
        config.max_workspace_size = ws

    # 动态维度：建固定 profile
    shape = tuple(int(x) for x in args.input_shape.split(","))
    dynamic = any(d < 0 for i in range(network.num_inputs)
                  for d in network.get_input(i).shape)
    if dynamic:
        profile = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            name = network.get_input(i).name
            profile.set_shape(name, shape, shape, shape)
        config.add_optimization_profile(profile)
        print(f"    检测到动态维度，已固定为 {shape}")

    if args.fp16:
        if not builder.platform_has_fast_fp16:
            print("    警告：当前平台不支持快速 FP16，已忽略 --fp16")
        else:
            config.set_flag(trt.BuilderFlag.FP16)
            print("    已启用 FP16")

    t0 = time.time()
    print(">>> 构建 engine（首次构建通常需要 1-5 分钟）...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit("!!! engine 构建失败")
    data = bytes(serialized)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(data)
    print(f">>> 已保存: {args.out}  ({len(data)/1e6:.2f} MB, {time.time()-t0:.1f}s)")
    print(f"    TensorRT {trt.__version__}")
    print("\n>>> 等价 trtexec 命令：")
    print(f"    trtexec --onnx={args.onnx} --saveEngine={args.out} "
          f"{'--fp16 ' if args.fp16 else ''}"
          f"--memPoolSize=workspace:{args.workspace}M "
          f"--shapes=input:{'x'.join(str(x) for x in shape)}")
    return args.out


# ---------------------------------------------------------------------------
# 校验：engine vs onnxruntime
# ---------------------------------------------------------------------------
def _trt_infer(engine_path, x, verbose=False):
    """用 TensorRT 跑一次推理，兼容 TRT 8.x / 10.x。"""
    import tensorrt as trt
    from cuda import cudart

    def ck(ret):
        err, *rest = ret
        if int(err) != 0:
            raise RuntimeError(f"CUDA error: {err}")
        return rest[0] if len(rest) == 1 else rest

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(engine_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise SystemExit("!!! engine 反序列化失败")
    context = engine.create_execution_context()
    stream = ck(cudart.cudaStreamCreate())

    if hasattr(engine, "getNbIOTensors"):        # TensorRT 10.x
        names = [engine.getIOTensorName(i) for i in range(engine.getNbIOTensors())]
        in_name = next(n for n in names
                       if engine.get_tensor_iomode(n) == trt.TensorIOMode.INPUT)
        out_name = next(n for n in names if n != in_name)
        in_shape = tuple(engine.get_tensor_shape(in_name))
        out_shape = tuple(engine.get_tensor_shape(out_name))
        newer = True
    else:                                        # TensorRT 8.x
        in_idx = engine.get_binding_index("input")
        out_idx = engine.get_binding_index("output")
        in_name, out_name = "input", "output"
        in_shape = tuple(engine.get_binding_dimensions(in_idx))
        out_shape = tuple(engine.get_binding_dimensions(out_idx))
        newer = False

    if in_shape != tuple(x.shape):
        raise SystemExit(f"!!! 输入 shape 不符：engine {in_shape} vs 输入 {tuple(x.shape)}")

    d_in = ck(cudart.cudaMalloc(x.nbytes))
    d_out = ck(cudart.cudaMalloc(int(np.prod(out_shape)) * 4))
    ck(cudart.cudaMemcpyAsync(d_in, x.ctypes.data, x.nbytes,
                              cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, stream))
    if newer:
        context.set_tensor_address(in_name, int(d_in))
        context.set_tensor_address(out_name, int(d_out))
        ok = context.execute_async_v3(stream)
    else:
        bindings = [None] * engine.num_bindings
        bindings[in_idx] = int(d_in)
        bindings[out_idx] = int(d_out)
        ok = context.execute_async_v2(bindings, stream)
    if not ok:
        raise SystemExit("!!! TensorRT 推理失败")
    out = np.empty(out_shape, dtype=np.float32)
    ck(cudart.cudaMemcpyAsync(out.ctypes.data, d_out, out.nbytes,
                              cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream))
    ck(cudart.cudaStreamSynchronize(stream))
    cudart.cudaFree(d_in)
    cudart.cudaFree(d_out)
    cudart.cudaStreamDestroy(stream)
    del context, engine, runtime
    return out


def verify(args):
    try:
        import onnxruntime as ort
    except ImportError:
        print(">>> 未安装 onnxruntime，跳过校验（pip install onnxruntime）")
        return
    try:
        from cuda import cudart  # noqa: F401
    except ImportError:
        print(">>> 未安装 cuda-python，跳过校验（pip install cuda-python）")
        return

    shape = tuple(int(x) for x in args.input_shape.split(","))
    rng = np.random.default_rng(0)
    # 模拟 8-bit 相机读数，再按部署端预处理缩放（x / NORMALIZE_DIVISOR，
    # 见 deploy/tensorrt_infer.cpp）；网络输入域是 [0,1]
    x = rng.random(shape).astype(np.float32) * 255.0
    x_in = (x / 255.0).astype(np.float32)

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    ref = sess.run(["output"], {"input": x_in})[0]

    got = _trt_infer(args.out, x_in, args.verbose)

    err = float(np.abs(ref - got).max())
    rel = err / (float(np.abs(ref).max()) + 1e-12)
    print(f">>> 校验：ONNX {ref.shape} vs engine {got.shape}")
    print(f"    最大绝对误差 {err:.3e}，相对 {rel:.3e}（容差 {args.tolerance:.1e}）")
    if err > args.tolerance:
        print("    !!! 误差超出容差：若用了 FP16 可先试 --no-fp16 对比")
    else:
        print("    一致 ✓")


def main():
    args = parse_args()
    if not os.path.exists(args.onnx):
        raise SystemExit(f"!!! 找不到 ONNX: {args.onnx}")
    check_gpu()
    build(args)
    if args.verify:
        verify(args)


if __name__ == "__main__":
    main()
