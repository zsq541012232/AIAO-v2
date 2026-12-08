# AIAO：从 PSF 图像反演波前

**作者**：SiqiZhou

两条任务线共用一套训练 / 测试 / 导出 / 部署入口，通过 `--task` 切换：

| 任务 | 输入 | 输出 | 模型 |
|---|---|---|---|
| `zernike` | PSF 对 `[B,C,H,W]` | 35 阶 Zernike 系数 `[B,35]` | `ZernikeUNet` / `ZernikeNet`(ResNet34+CBAM) |
| `hartmann` | PSF 对 `[B,2,256,256]` | 148 子孔径斜率 `[B,296]` | `HartmannFFNet` |

- **Zernike 任务**：从在焦（`imgIF`）+ 正离焦（`imgPoDF`）两张 PSF 直接回归 Zernike 系数。
- **哈特曼任务**：从同一对 PSF 直接回归 Shack-Hartmann 波前传感器的 148 个子孔径斜率，
  一次前向完成，不经过 Zernike、无迭代、无后处理，面向亚毫秒级 TensorRT 部署。

---

## 目录结构

```
AIAO/
├── models/                     模型定义
│   ├── __init__.py             build_model 工厂 + 统一导出
│   ├── blocks.py               CBAM / ConvBNAct / ResBlock / DoubleConv / Down / Up
│   ├── zernike.py              ZernikeNet(ResNet34+CBAM) / ZernikeUNet
│   ├── hartmann.py             HartmannFFNet（PSF → 148×2 斜率）
│   ├── hartmann_geometry.py    148 点井字网格裁圆几何
│   └── losses.py               5 个 Zernike 损失 + SlopeLoss
├── datasets/                   数据
│   ├── __init__.py             build_dataloaders 工厂
│   ├── zernike.py              ZernikeDataset / ZernikeDatasetFixed3Channel
│   ├── hartmann.py             HartmannDataset（实测）/ HartmannSimDataset
│   └── simulate.py             湍流相位屏 → PSF → 斜率标签仿真
├── metrics/                    评估
│   └── wavefront.py            ZernikeSlopeBasis / wavefront_rms / mode_breakdown
├── deploy/                     TensorRT 部署（C++ / DLL）
│   ├── model_api.h             纯 C 接口
│   ├── tensorrt_infer.h/.cpp   TensorRT 推理封装（兼容 TRT 8.x / 10.x）
│   ├── model_dll.cpp           DLL / SO 导出实现
│   ├── api_tst.cpp             示例 + 延迟统计
│   ├── build_engine.py         ONNX → engine（sm_89 / FP16 / 数值校验）
│   ├── CMakeLists.txt          构建脚本（RTX 4000 Ada）
│   └── README.md               部署说明
├── train.py                    统一训练入口（--task）
├── test.py                     统一测试入口（--task）
├── export_onnx.py              PyTorch → ONNX
├── model.py                    向后兼容转发层（旧脚本 import 用）
├── data_utils.py               向后兼容转发层
└── ao_control_patch.py         ao_control.py 的模型加载修正
```

**已删除的模型**：`ZernikeViT`、`ZernikeEffNet`、`ZernikeSiamese*`、`ZernikeMamba*`、
`ZernikeDualCrossNet`（仓库中无实现或不再维护）。
`model.py` 保留同名导入并在访问时抛出带指引的 `ImportError`，
因此 `train_adapter.py` / `train_learn_merge.py` / `train_continual.py` / `generative_model.py`
**无需修改即可继续运行**。

---

## 环境

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy pandas matplotlib pillow tqdm scikit-learn
# 导出与部署
pip install onnx onnxruntime            # ONNX 导出与校验
pip install tensorrt cuda-python        # 构建 engine（cuda-python 仅校验用）
```

部署端另需：CUDA ≥ 11.8、TensorRT ≥ 8.6.1、CMake ≥ 3.20（RTX 4000 Ada）。

---

## 快速开始

```bash
# 哈特曼 · 仿真数据
python train.py --task hartmann --data sim --n_train 1000 --epochs 20

# 哈特曼 · 实测数据
python train.py --task hartmann --data real --data_dir ../dataset/hartmann --epochs 50

# Zernike（原有任务）
python train.py --task zernike --data_dir ../dataset/def-onf-if/imgData-rr-z48

# 测试
python test.py --task hartmann --data sim --weights weights/hartmann_hartmann_best.pth

# 导出 ONNX
python export_onnx.py --weights weights/hartmann_hartmann_best.pth \
    --out weights/hartmann.onnx --verify

# ONNX → TensorRT engine（sm_89 + FP16）
python deploy/build_engine.py --onnx weights/hartmann.onnx \
    --out weights/hartmann.engine --fp16 --verify

# 编译 C++ 推理库
cd deploy && cmake -B build -DTENSORRT_ROOT=<TensorRT 目录> && cmake --build build --config Release
```

冒烟测试（几十秒跑完全流程）：`python train.py --task hartmann --data sim --quick`

---

## HartmannFFNet

```
PSF 对 [B,2,256,256]
  → stem  (7×7 s2 → MaxPool → ResBlock)        [B,24,64,64]
  → Down1 / Down2 / Down3                      [B,48,32,32] / [B,96,16,16] / [B,192,8,8]
  → bridge (2× ResBlock)                       [B,192,8,8]
  → Up2 / Up1 / Up0（U-Net skip）              [B,96,16,16] / [B,48,32,32] / [B,24,64,64]
  → 三尺度 2 通道梯度场 h0 + up(h1) + up(h2)   [B,2,64,64]
  → × 圆形光瞳掩膜
  → grid_sample（148 个固定坐标，双线性）       [B,2,148,1]
  → reshape                                    [B,296]
```

- 参数量 **2.69 M**
- **网络内无任何预处理**：输入即张量，缩放由数据集 / 部署端统一完成（见下）
- **一次前向**：无循环、无迭代展开、无优化器、无后处理，不经过 Zernike
- 输出展平顺序 `[x0, y0, x1, y1, ...]`，`forward_subap()` 可取回 `[B,148,2]`
- `grid_sample` 的 148 个坐标是 `register_buffer`，**零参数**；每个子孔径只读中心一点
  （相邻间距约 4.25 px），不做区域平均
- 三个梯度场头最后一层零初始化，训练初期输出为 0，梯度平稳

### 148 点几何

真实 Shack-Hartmann 微透镜阵列是**正方形（井字）网格**，每个格子一个子孔径，
只保留落在圆形光瞳内的格子。坐标取 `(i+0.5, j+0.5)`（无中心遮挡点，D4 对称），
截断半径取使点数恰好 148 的 `r² = 48.5`（对应 14×14 裁圆），再缩放到最外圈半径 0.90。
**不是同心圆环。** 标签生成与网络采样共用 `models/hartmann_geometry.py`。

---

## 数据格式

### Zernike 任务

```
<data_dir>/
    imgIF{idx}.jpg      在焦 PSF
    imgPoDF{idx}.jpg    正离焦 PSF
    Zernike{idx}.csv    35 个 Zernike 系数（ANSI/OSA 排序），每行一个
```

默认预处理：`log1p` + resize 到 224×224（`--no_log` 可关闭）。

### 哈特曼实测数据

```
<data_dir>/
    imgIF{idx}.jpg      在焦 PSF
    imgPoDF{idx}.jpg    离焦 PSF
    Slope{idx}.csv      斜率标签，三种布局自动识别：
                        148 行 × 2 列 / 2 行 × 148 列 / 296 个值展平
```

标签顺序必须与 `build_circular_subap_coords(148)` 一致。

### 输入量级约定（重要）

哈特曼网络内部不做预处理，因此**训练与部署的缩放必须一致**：

| 环节 | 参数 | 默认 |
|---|---|---|
| 训练 / 测试 | `--img_scale`（`x = raw / img_scale`） | `255` |
| 部署 | `deploy/tensorrt_infer.cpp` 的 `NORMALIZE_DIVISOR` | `255` |

8-bit 相机读数两者都填 255（值域落到 `[0,1]`）；16-bit 相机两者都填 65535。
仿真数据峰值归一化到 1.0，值域同在 `[0,1]`，因此仿真与实测可以混用训练。
**不做 log1p / sqrt 等压缩变换**（那是 Zernike 任务的预处理）。

---

## 部署（TensorRT）

完整说明见 [`deploy/README.md`](deploy/README.md)。链路：

```
train.py               → weights/hartmann_hartmann_best.pth
export_onnx.py         → weights/hartmann.onnx
deploy/build_engine.py → weights/hartmann.engine   （sm_89 + FP16）
deploy/*.cpp           → model_infer.dll / libmodel_infer.so
```

engine 约定（`tensorrt_infer.cpp` 与 `build_engine.py` 共用）：

| 项 | 约定 |
|---|---|
| binding 名 | 必须 `input` / `output` |
| input | NCHW `[1, 2, 256, 256]` float32 |
| output | `[1, 296]` float32，展平顺序 `[x0,y0,x1,y1,...]` |
| batch | 固定 1 |
| 预处理 | `x = raw / 255`，仅此一步 |
| 目标显卡 | RTX 4000 Ada（sm_89），CUDA ≥ 11.8、TensorRT ≥ 8.6.1 |

导出图已验证：binding 名正确、**无 `If` / `Shape` 等动态算子**、
无 `Log`/`Sqrt`/`Div` 等预处理算子，仅 15 种算子。

---

## 评估口径

`metrics/wavefront.py` 中 Zernike **只作为打分尺**：把预测的 148×2 斜率
用最小二乘重建成波前，与真值系数相减得残差 RMS（λ）。网络前向不经过 Zernike。

分解口径：`tilt (n=1)` / `低阶 (n=2,3)` / `中阶 (n=4,5)` / `高阶 (n=6,7)`。
`wavefront_rms` 的总残差是**样本平均**，与 `mode_breakdown` 的 `total`
（逐模态 RMS 平方和）口径不同，后者仅用于观察误差分布。

---

## 已知局限

光斑位置随机时，**tilt 不可观测**——tilt 由光斑位置体现，而机械平移与 tilt
引起的光斑位移在单次观测中不可分离。若实测设备的光斑偏移是**固定偏置**，
应先标定一次得到固定偏移量再归中，可同时保留 tilt 与位置鲁棒性。
当前版本**未集成质心归中**（网络内无预处理，部署端也没有）。

engine 与显卡 SM、TensorRT 版本绑定，必须在目标机上构建。
