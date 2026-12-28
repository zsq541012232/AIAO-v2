# deploy —— TensorRT 推理（C++ / DLL）

支持两类模型的 ONNX → TensorRT engine → C++ 推理（**不支持 zernike 系数回归模型**：其训练含 `log1p` 预处理且输出不是子孔径斜率，`build_engine.py` 会直接拒绝导出）：

| 模型类型 | 任务 | `Model_GetModelKind` | engine 输入 (`input`) | engine 输出 (`output`) |
|---|---|---|---|---|
| 斜率模型（`kSlopes`） | `--task hartmann` | `0` | `[1, 2, 256, 256]` float32 | `[1, 296]` float32 |
| 子孔径阵列图像模型（`kShackImage`） | `--task shack` | `1` | `[1, 1, 256, 256]` float32 | `[1, 1, 256, 256]` float32 |

> C++ 封装固定使用 **TensorRT 8.6.1** API（`getBindingIndex` / `getBindingDimensions` / `bindingIsInput` / `enqueueV2`），
> 目标显卡 **Quadro RTX 4000（Turing，SM 75）**，**不兼容 TensorRT 10.x API**。
> `loadEngine` 会按 `input`/`output` 张量名（要求存在、互不相同、方向正确）与形状自动识别模型类型；
> 只接受上述两种**固定静态 shape**（batch=1、通道匹配、shack 输入输出同尺寸），其余一律拒绝加载并打印原因。

## 完整链路

```
# 斜率模型（--task hartmann）
train_pretrain.py        → weights/hartmann_best.pth
deploy/build_engine.py   → weights/hartmann.onnx → weights/hartmann.engine + hartmann.config.json
deploy/*.cpp             → model_infer.dll / libmodel_infer.so + api_tst + shack_tst

# Shack 子孔径去噪补全模型（--task shack）
train_pretrain.py --task shack    → weights/shack_best.pth
deploy/build_engine.py   → weights/shack.onnx     → weights/shack.engine + shack.config.json
```

## 1. pth → ONNX → engine

### 构建命令

```bash
# 1) 斜率模型（HartmannFFNet）：[1,2,256,256] -> [1,296]
python deploy/build_engine.py --weights weights/hartmann_best.pth \
    --out weights/hartmann.engine --fp16 --verify

# 2) Shack 图像恢复模型（ShackRestoreNet）：[1,1,256,256] -> [1,1,256,256]
python deploy/build_engine.py --weights weights/shack_best.pth \
    --model shack --out weights/shack.engine --fp16 --verify
#   --model auto（默认）会从 checkpoint 的 model_name / model_config / args.task 自动识别任务；
#   不显式给 --model 也可以，默认输出路径与 input_shape 也会按识别出的模型自动选择。

# 3) 已有 ONNX 时只构建（--model auto 会从 ONNX 文件名中的 shack 或 --input_shape 推断类型）
python deploy/build_engine.py --onnx weights/shack.onnx \
    --out weights/shack.engine --fp16

# 4) 只导出 ONNX 和 sidecar（不调用 trtexec；无 GPU / 未装 TensorRT 的机器也能执行）
python deploy/build_engine.py --weights weights/shack_best.pth \
    --export_only --out weights/shack.engine
```

脚本特点：

- **不依赖** `onnxruntime`、`tensorrt`、`cuda-python` Python 包，只调用 TensorRT 自带的 `trtexec` 可执行文件；
  查找顺序：`--trtexec` 参数 → 环境变量 `TRTEXEC` → `PATH` → `TENSORRT_ROOT/bin`（及常见安装目录）。
- 用 `torch.onnx.export` 从 `.pth` 导出静态图：binding 名固定为 `input` / `output`，batch 固定 1。
  PyTorch 2.9+ 默认切换 dynamo 导出器且需要额外安装 `onnxscript`，脚本检测到 `torch.onnx.export` 支持 `dynamo`
  参数时会自动传 `dynamo=False` 走 TorchScript 静态图导出。
- 网络内不含 `Log` / `Sqrt` / `Div` 预处理算子，也不含 `If` / `Loop` / `Scan` 控制流。
  `shack` 图中存在 1 个来自 `F.interpolate` 的静态 `Shape` 节点，TensorRT 构建时会常量折叠。
- 打印 GPU compute capability 并提示是否符合 SM 7.5；`--fp16` 开启半精度加速，`--workspace` 默认 1024 MB。
- 结构参数（`model_config`）直接从 `.pth` 读取复原，`--fp16 --verify` 用 `trtexec --loadInputs` 跑一次 engine
  与 PyTorch 前向比较：误差超容差退出码 `2`，输出解析失败退出码 `3`，`trtexec` 执行失败非零退出；
  失败时 `input.bin` 会被复制到非临时目录保留并在错误信息中给出路径。

等价的 `trtexec` 命令（脚本运行后也会打印）：

```bash
trtexec --onnx=weights/shack.onnx --saveEngine=weights/shack.engine \
        --fp16 --memPoolSize=workspace:1024
```

> ONNX 是静态 shape 模型（dummy input 写死），**不要加 `--shapes`**：
> TensorRT 8.6 会报 `Static model does not take explicit shapes` 并直接构建失败。
>
> engine 与显卡架构（SM）、TensorRT 版本绑定，**必须在目标机上构建**。

### 预处理配置 sidecar：`<engine 去扩展名>.config.json`

每次构建（或 `--export_only`）都会在 engine 旁写出同名 `.config.json`，便于上位机核对：

```json
{
  "model_name": "shack",
  "input_shape": [1, 1, 256, 256],
  "output_shape": [1, 1, 256, 256],
  "bindings": {"input": "input", "output": "output"},
  "cpp_model_kind": 1,
  "preprocess": {
    "kind": "shack_image",
    "center": false,
    "u8_scale": 255.0,
    "u16_scale": 65535.0,
    "clip01": true
  },
  "geometry": {"num_subap": 148, "cell_px": 16, "image_size": 256}
}
```

- `cpp_model_kind` 与 C 接口 `Model_GetModelKind` 一致（`0` = 斜率，`1` = Shack 图像）。
- C++ 端 `Model_Init` / `loadEngine` **会自动读取同目录的 `<engine>.config.json`**（纯 STL 自包含解析，无需第三方 JSON 库）：
  - 斜率模型读取 `preprocess.divisor` / `center` / `center_thr`，训练改过 `--img_scale`、`--no_center`、`--center_thr` 时
    **无需再改 C++ 常量或重新编译**；临时覆盖可在 C 接口调 `Model_InferEx(..., img_scale)`（传 `>0` 的值）。
  - Shack 图像模型读取 `u8_scale` / `u16_scale`（`img_scale<=0` 时生效），始终不做质心归中。
  - 若 sidecar 文件缺失，回退到 `tensorrt_infer.cpp` 默认常量（`255 / true / 0.05`）。
  - 若 sidecar 的 `model_name` / `preprocess.kind` / `cpp_model_kind` 与 engine 张量形状类型冲突（例如误配了 zernike 的 sidecar），
    `loadEngine` 会拒绝加载并打印原因。

## 2. 编译 C++ 推理库

### Windows（MSVC，目标环境）

```bash
cd deploy
cmake -B build -DTENSORRT_ROOT=D:/AIforAO/TensorRT-8.6.1.6 \
               -DCUDA_ROOT="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8"
cmake --build build --config Release
# 产物在 build/bin/（Release 子目录视生成器而定）：model_infer.dll, api_tst.exe, shack_tst.exe
```

### Linux

```bash
cd deploy
cmake -B build -DTENSORRT_ROOT=/usr/src/tensorrt -DCUDA_ROOT=/usr/local/cuda
cmake --build build -j
# 产物：build/bin/libmodel_infer.so, api_tst, shack_tst
```

- `TENSORRT_ROOT` / `CUDA_ROOT` 支持 `-D` 参数或同名环境变量；`CUDA_ROOT` 未指定时默认 `/usr/local/cuda`。
- `cudart` 搜索 `${CUDA_ROOT}/lib/x64`、`${CUDA_ROOT}/lib64`、`${CUDA_ROOT}/targets/x86_64-linux/lib`；
  `nvinfer` 搜索 `${TENSORRT_ROOT}/lib`、`${TENSORRT_ROOT}/lib64`。
- MSVC 编译自动加 `/utf-8` 以正确编译 UTF-8 中文注释/字符串。
- 本工程没有 `.cu` 文件，只链接 CUDA Runtime（`cudart`），不需要设置 `CMAKE_CUDA_ARCHITECTURES`。
- 推理类 `TensorRTInfer` 内部用 `std::mutex` 保护共享的 `IExecutionContext`、CUDA stream 与 host/device buffer，
  **同一个模型句柄可被多个线程并发调用**（内部串行执行 GPU 推理）；不同句柄之间完全独立，可并行推理。
  句柄未加跨句柄锁，同一个句柄的 `Model_Release` 不要在其他线程仍在推理时调用。

## 3. 运行示例

### 3.1 斜率模型：`api_tst`

```bash
# <engine> <数据目录> [起始索引=1] [样本数=10]
build/bin/api_tst.exe weights/hartmann.engine D:/dataset/hartmann 1 50
```

- 读取 `<data_dir>/IFimg{idx}.bmp` 与 `DFimg{idx}.bmp`（8-bit 未压缩灰度 BMP，自动翻转 bottom-up、按 4 字节行对齐），
  推理后打印斜率首尾值；若 engine 是 Shack 图像模型，`Model_Infer` 返回 `-4`（模型类型不匹配）。

### 3.2 Shack 图像模型：`shack_tst`

```bash
# shack_tst <engine> <input_file(.bmp/.pgm/.raw)> [img_scale=0自动] [iters=20]
build/bin/shack_tst.exe weights/shack.engine D:/data/frame_0001.pgm 0 50
# 12-bit 有效数据放在 16-bit 容器里时，显式指定满量程 4095：
build/bin/shack_tst.exe weights/shack.engine D:/data/frame_0001.raw 4095 50
```

`shack_tst` 会先检查 `Model_GetModelKind == 1`（斜率 engine 直接报错退出码 `2`），检查输入输出尺寸均为 `H*W`，
预热 3 次后计时 `iters` 次（含 CPU 预处理、H2D/D2H 拷贝与同步），打印平均/最小/最大耗时和输出
`min / mean / max` 与 NaN/Inf 计数，并写出：

- `<input 去扩展名>_restored.pgm`：**16-bit 大端**二进制 PGM（`maxval=65535`，像素值为 `round(clamp(out,0,1)*65535)`）；
- `<input 去扩展名>_restored.f32`：原生小端 `float32` 数组（`H*W` 个 float，便于与 Python `.npy` / numpy 对拍）。

输入文件按文件头自动识别格式（纯 STL 解析，不依赖 OpenCV，也不使用 `std::filesystem`）：

| 格式 | 支持范围 |
|---|---|
| BMP | 8-bit 灰度、未压缩（支持 bottom-up 与 top-down `biHeight<0`，4 字节行对齐），尺寸须等于 engine 的 `H*W` |
| PGM（`P5`） | `maxval <= 255` 为 8-bit，`256 <= maxval <= 65535` 为 **16-bit 大端**；支持 `#` 注释行与 CRLF 头 |
| RAW（无头） | 文件大小 `== W*H` 判为 `uint8`；`== 2*W*H` 判为 **`uint16` 小端**（显式按字节拼装，跨平台安全） |

`img_scale` 参数：

- `img_scale > 0`：按 `x = raw / img_scale` 归一化并裁剪到 `[0, 1]`；
- `img_scale <= 0`（自动）：取 sidecar 的 `u8_scale` / `u16_scale`（缺省 `255.0` / `65535.0`）。
  若 PGM 的 `maxval` 与默认值不同（如 16-bit PGM `maxval=4095`），程序会打印提示，需自行决定是否显式传 `4095`。

退出码：`0` 正常；`1` 文件打不开 / 格式或尺寸不符；`2` engine 不是 Shack 图像模型或输入输出形状不符；
`3` 推理返回码异常；`4` 输出含 NaN/Inf 或结果文件写出失败。

## 4. C 接口约定（`model_api.h`）

所有函数均为 `extern "C"` 纯 C 接口，可被 C / C++ / Python `ctypes` / LabVIEW / C# 调用。

| 函数 | 说明 |
|---|---|
| `Model_Init(const char* engine_path)` | 加载 engine 并自动识别模型类型，返回句柄；失败返回 `NULL` |
| `Model_GetInputInfo(handle, &C, &H, &W)` | 返回输入元素总数 `C*H*W`（斜率 `C=2`，Shack `C=1`），失败 `-1` |
| `Model_GetOutputSize(handle)` | 返回输出 float 元素总数（斜率为 `L`（如 296），Shack 图像为 `H*W`），失败 `-1` |
| `Model_GetModelKind(handle)` | 返回模型类型：`0` = 斜率（`kSlopes`），`1` = Shack 图像（`kShackImage`），失败 `-1` |
| `Model_Infer(handle, img_if, img_podf, out, out_max_len)` | **仅斜率模型**：两幅 8-bit PSF → 斜率数组（用 sidecar 的 `divisor`），成功返回 `L` |
| `Model_InferEx(handle, img_if, img_podf, out, out_max_len, img_scale)` | **仅斜率模型**：同 `Model_Infer`，但 `img_scale > 0` 时运行时覆盖除数（`<=0` 仍用 sidecar） |
| `Model_InferShackU8(handle, img, out_img, out_max_len, img_scale)` | **仅 Shack 图像模型**：`H*W` 个 `uint8` → `H*W` 个 `float`，成功返回 `H*W` |
| `Model_InferShackU16(handle, img, out_img, out_max_len, img_scale)` | **仅 Shack 图像模型**：`H*W` 个 `uint16` → `H*W` 个 `float`，成功返回 `H*W` |
| `Model_Release(handle)` | 释放全部 CPU / GPU / TensorRT 资源（传 `NULL` 安全） |

统一返回码（所有返回 `int` 的推理函数）：

| 返回值 | 含义 |
|---|---|
| `> 0` | 成功，实际写入输出缓冲的 `float` 个数（斜率为 `L`，Shack 图像为 `H*W`） |
| `-1` | 非法参数（`handle` / 输入指针 / 输出指针为空） |
| `-3` | `out_max_len` 小于所需输出长度；**拒绝执行，不会截断或写入缓冲** |
| `-4` | 模型类型不匹配（对 Shack 句柄调 `Model_Infer`，或对斜率句柄调 `Model_InferShackU8/U16`） |
| `-5` | TensorRT `enqueueV2` 或 CUDA 拷贝/同步失败 |

### 预处理对比（最容易出错的地方）

| 项 | 斜率模型 `Model_Infer`（kind=0） | Shack 图像模型 `Model_InferShackU8/U16`（kind=1） |
|---|---|---|
| 输入指针 | 两个 `unsigned char*`（在焦 / 离焦，各 `H*W`） | 一个 `unsigned char*` 或 `unsigned short*`（`H*W`） |
| 缩放 | `raw / divisor`（默认自动读 sidecar `preprocess.divisor`，缺省 255） | `raw / img_scale`；`img_scale <= 0` 时用 sidecar `u8_scale`/`u16_scale`（缺省 255/65535） |
| 裁剪 `[0,1]` | 不归一化外裁剪（仅缩放） | C 接口默认裁剪到 `[0,1]`；C++ `TensorRTInfer::inferImage(16)` 可用 `clip01=false` 关闭 |
| 质心归中 | **两通道各自独立归中**（阈值 `0.05*max` 强度加权质心 → 双线性亚像素平移到图中心，越界填 0） | **绝不做质心归中！** 微透镜晶格位置固定，每个格子对应固定子孔径，整幅平移会造成子孔径错配 |
| 输出顺序 | `[x0, y0, x1, y1, ...]`，与 `build_circular_subap_coords(148)` 一致 | 与原图**逐像素对应**的 `H*W` 行优先 `float`（值域通常在 `[0,1]`），光瞳外及物理无效格在 `use_cell_mask=True` 的模型中严格为 `0` |

补充说明：

- 输入图像尺寸必须与 engine 输入的 `H*W` 完全一致（默认 `256×256`）；相机输出其他分辨率时由调用方先重采样，
  且需与训练分辨率一致。
- 对 12-bit 有效位深但存放在 16-bit 容器（`uint16`）中的相机，可显式传 `img_scale=4095.0`（或实测满阱标定值，
  与训练侧 `--img_scale` 保持一致）。
- C++ 侧若已有 `std::vector<float>` 预处理结果，也可直接调用 `TensorRTInfer` 的
  `infer()` / `inferImage()` / `inferImage16()` 方法。

## 5. 与原推理端 / 旧版的差异

| 项 | AO-model-inference-api / 旧版 | 本目录 |
|---|---|---|
| 支持任务 | 斜率 / Zernike 系数 | **斜率（kind=0）+ Shack 整幅图像去噪补全（kind=1）** |
| 输出长度 | 35（Zernike）/ 296（斜率） | 由 engine `output` 维度读出（296 或 `H*W`） |
| 预处理 | `/255` + `log1p` | 斜率：`/255` + 质心归中；Shack：`/img_scale`（**不归中**） |
| 缓冲保护 | 不足时截断拷贝并返回正数 | 不足时返回 `-3` 且不写入，杜绝调用方误判 |
| 线程安全 | 无锁 | 同一 `TensorRTInfer` 句柄内部 `std::mutex` 串行化 |
| 绑定数组 | 固定 `void* bindings[2]`（假设索引为 0、1） | 按 `getNbBindings()` 分配 `std::vector<void*>`，兼容非 0/1 索引顺序 |
| 资源释放 | `runtime` 未释放 | 析构与重复加载时按顺序释放 context / engine / runtime / 显存 / stream |
| 子测试程序 | 仅 `api_tst`（8-bit BMP 斜率） | `api_tst` + `shack_tst`（8/16-bit BMP / PGM / RAW 图像去噪补全） |

## 6. 常见问题

- **`deserialize failed`**：engine 与当前显卡 SM 或 TensorRT 版本不匹配，或不是 TensorRT 序列化文件，请在目标机重新构建。
- **`binding name not found` / `binding 方向错误`**：ONNX 不是用 `deploy/build_engine.py` 导出的（张量名不是 `input` / `output`），
  或把输出名导出成了别的名字。
- **`engine 形状与接口约定不符`**：导出了动态 shape（含 `-1` 维）、`batch != 1`、`input` 通道数不是 2（斜率）或 1（Shack），
  或 Shack 输出 H/W 与输入不一致。请用 `build_engine.py` 重新静态导出，并检查 `--input_shape`。
- **返回 `-4`**：模型类型与接口不匹配。先调 `Model_GetModelKind`（或查看 `.config.json` 的 `cpp_model_kind`）确认是斜率还是图像 engine。
- **返回 `-3`**：输出缓冲开小了。先用 `Model_GetOutputSize` 查询长度再分配 `float` 数组。
- **预测值全错或量级离谱**：优先检查预处理是否一致——斜率模型核对 `NORMALIZE_*` 与训练 `--img_scale/--no_center/--center_thr`；
  Shack 模型核对 `img_scale` 是否按相机位深（8-bit→255、16-bit→65535、12-bit→4095）传入，并确认训练 `--img_scale` 与之相同。
  另外确认训练与部署都没有对 Shack 图像做整幅归中。
- **`--verify` 在 `--fp16` 下超容差**：默认相对容差 `2e-2`（`--tolerance` 可调），FP16 下若个别大梯度值触发，可加测不带 `--fp16` 的 FP32 engine 对比定位。
