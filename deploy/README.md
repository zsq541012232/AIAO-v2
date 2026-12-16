# deploy —— TensorRT 推理（C++ / DLL）

把 `HartmannFFNet` 的 ONNX 编译成 engine，用 C++ 做亚毫秒级推理。
代码移植自 `AO-model-inference-api`，按哈特曼任务调整了三处（见文末「与原推理端的差异」）。

## 完整链路

```
train.py            → weights/hartmann_best.pth
deploy/build_engine.py → weights/hartmann.onnx（binding: input / output）
                        → weights/hartmann.engine（sm_75 + FP16）
deploy/*.cpp        → model_infer.dll / libmodel_infer.so + api_tst
```

## 1. pth → ONNX → engine

目标环境 **NVIDIA Quadro RTX 4000（Turing，sm_75）**：CUDA 11.8、TensorRT **8.6.1**。本项目固定使用 TensorRT 8.6.1，不兼容 TensorRT 10.x API。

```bash
# 直接从 .pth 出发：torch.onnx.export 导出 ONNX → 构建 engine → 校验
python deploy/build_engine.py --weights weights/hartmann_best.pth \
    --out weights/hartmann.engine --fp16 --verify

# 已有 ONNX 时只构建（不导出）
python deploy/build_engine.py --onnx weights/hartmann.onnx \
    --out weights/hartmann.engine --fp16
```

脚本**不依赖** `onnxruntime`，也不依赖 `tensorrt` / `cuda-python` 这两个 Python 包
（离线环境常装不上），只调用 TensorRT 自带的 `trtexec`：打印 GPU 的 compute capability
并提示是否符合 7.5，固定输入 shape 为 `1x2x256x256`，设置 workspace 上限。
给出 `--weights` 时用 `torch.onnx.export(model, dummy_input, ONNX_PATH, ...)` 导出 ONNX；
加 `--verify` 时再用 `trtexec --loadInputs` 跑一次 engine，与 PyTorch 前向结果比较误差
（`--verify` 需要 `--weights`，依赖 `torch` + `numpy`）。

导出图保证：binding 名 `input` / `output`、无 `If`/`Shape` 动态算子、
网络内**无任何预处理算子**（`Log`/`Sqrt`/`Div` 都没有）。

`trtexec` 查找顺序：`--trtexec` 参数 → 环境变量 `TRTEXEC` → `PATH` → `TENSORRT_ROOT/bin`。

等价的 `trtexec` 命令（脚本运行后也会打印）：

```bash
trtexec --onnx=weights/hartmann.onnx --saveEngine=weights/hartmann.engine \
        --fp16 --memPoolSize=workspace:1024
```

> ONNX 是静态 shape 模型（dummy input 写死），**不要加 `--shapes`**：
> TensorRT 8.6 会报 `Static model does not take explicit shapes` 并直接构建失败。

> engine 与显卡架构、TensorRT 版本绑定，**必须在目标机上构建**。

## 2. 编译 C++ 推理库

```bash
cd deploy
cmake -B build -DTENSORRT_ROOT=D:/AIforAO/TensorRT-8.6.1.6 \
               -DCUDA_ROOT="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8"
cmake --build build --config Release
# 产物：build/bin/model_infer.dll, build/bin/api_tst.exe
```

- `TENSORRT_ROOT` / `CUDA_ROOT` 也可用环境变量指定；不指定时按常见安装位置探测。
- 目标 GPU 为 Quadro RTX 4000 Turing（SM 75）。本工程没有 `.cu` 文件，CMake 仅编译 C/C++ 并链接 CUDA Runtime，因此不需要设置 `CMAKE_CUDA_ARCHITECTURES`。
- Linux 下产物为 `libmodel_infer.so`，接口一致。

## 3. 运行示例

`api_tst` 是一个尽量短的验证程序：读真实数据 → 推理 → 打印斜率。

```bash
# <engine> <数据目录> [起始索引=1] [样本数=10]
build/bin/api_tst.exe D:/AIforAO/deploy/hartmann.engine D:/dataset/hartmann 1 50
```

数据目录（与 `datasets/hartmann.py` 的命名一致，索引从 `起始索引` 连续取 `样本数` 个）：

```
<data_dir>/
    IFimg{idx}.bmp    在焦 PSF
    DFimg{idx}.bmp    离焦 PSF
```

- 只支持 **8-bit 灰度、未压缩**的 BMP（调色板按恒等灰度处理），不依赖 OpenCV，
  也不使用 `std::filesystem`（老编译器没有）
- bottom-up（`biHeight > 0`）会自动翻转成 top-down，行按 4 字节对齐读取
- 尺寸不是 engine 输入尺寸（256×256）、不是 8 bit 或文件读不到时，打印 `[skip]` 后跳过
- 输出含 NaN/Inf 时在行尾标 `!!! NaN/Inf`

输出示例：

```
>>> input 256x256, output 296
idx 1  slope[0]=(-0.07249, -2.10458)  slope[last]=(-0.44470, -1.82657)
idx 2  slope[0]=(-0.23865, -2.17792)  slope[last]=(-0.22036, -1.61504)
```

## 接口约定

`model_api.h` 是纯 C 接口，方便被 C / C++ / Python / LabVIEW 等调用：

| 函数 | 说明 |
|---|---|
| `Model_Init(engine_path)` | 加载 engine，返回句柄；失败返回 `NULL` |
| `Model_GetInputInfo(handle, &C, &H, &W)` | 查询输入尺寸，返回输入元素总数 `C*H*W`（每幅图像 `H*W` 字节） |
| `Model_GetOutputSize(handle)` | 输出长度（哈特曼为 **296**） |
| `Model_Infer(handle, img_if, img_podf, out, max_len)` | 单次推理，返回实际写入长度 |
| `Model_Release(handle)` | 释放资源 |

输入要求：

- `img_if` / `img_podf`：两幅 PSF 的**原始读数**，row-major，各 `H*W` 个 `unsigned char`（8-bit）
- 尺寸必须是 engine 的输入尺寸（256×256）；相机输出其他尺寸时调用方先 resize
- **预处理：`x = raw / 255` + 光斑质心归中**（`NORMALIZE_CENTER`，两幅图各自独立归中），
  与训练侧 `datasets/hartmann.py` 的 `img_scale` / `center` / `center_thr` 一致。
  归中在 CPU 上完成（纯 STL，无 OpenCV），亚像素双线性重采样，与训练侧逐式对应；
  平移后被推出画面的源像素丢弃、腾出的区域填 0

输出：

- 296 个 `float`，顺序 `[x0, y0, x1, y1, ...]`，即 148 个子孔径各自的 `(gx, gy)`
- 子孔径顺序与 `models/hartmann_geometry.build_circular_subap_coords(148)` 一致

## 与原推理端的差异

| 项 | AO-model-inference-api | 本目录 |
|---|---|---|
| 输出长度 | 35（Zernike 系数） | **296**（148×2 斜率），由 engine 读出，代码不写死 |
| 预处理 | `/255` + `log1p` | **只 `/255` + 质心归中**，`log1p` 关闭（网络训练时不做压缩） |
| 预处理常量 | `NORMALIZE` / `USE_LOG_PREPROCESS` 两个 bool | `NORMALIZE_DIVISOR`（float，8-bit 输入固定 255）、`NORMALIZE_CENTER`（bool）、`CENTER_THR_RATIO`（float） |
| 显卡架构 | **75**（Quadro RTX 4000 Turing） | **75**（Quadro RTX 4000 Turing） |
| TensorRT | TensorRT 8.6.1 API（`getBindingIndex` / `enqueueV2`） | 固定 TensorRT 8.6.1，不支持 10.x API |
| 依赖路径 | 写死 `D:/AIforAO/...` | `-D` / 环境变量 / 自动探测 |
| OpenCV | include 路径 | 不需要（接口收 `unsigned char` 指针，不读图） |
| 资源释放 | `runtime` 未释放 | 析构里释放 `runtime`、显存、流 |
| `api_tst` | `system("pause")`、随机数 | 读 8-bit 灰度 BMP 真实数据 + 打印斜率（尽量短，无 OpenCV / `std::filesystem`） |

## 常见问题

**`deserialize failed`**：engine 与当前显卡 SM 75 或 TensorRT 8.6.1 版本不匹配，在目标机重新构建。

**binding name not found**：engine 的张量名不是 `input` / `output`，
说明 ONNX 不是用 `deploy/build_engine.py --weights` 导出的。

**预测值全错或量级离谱**：预处理不一致。确认 `NORMALIZE_DIVISOR`
等于训练时的 `--img_scale`（接口输入是 8-bit `unsigned char`，两者都是 255），
且 `NORMALIZE_CENTER` 与训练时的 `--no_center` 状态一致、`CENTER_THR_RATIO` 与 `--center_thr` 一致。
