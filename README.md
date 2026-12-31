# AIAO：从 PSF 图像反演波前

**作者**：SiqiZhou

两条任务线共用一套训练 / 测试 / 导出 / 部署入口，通过 `--task` 切换：

| 任务 | 输入 | 输出 | 模型 |
|---|---|---|---|
| `zernike` | PSF 对 `[B,C,H,W]` | 35 阶 Zernike 系数 `[B,35]` | `ZernikeUNet` / `ZernikeNet`(ResNet34+CBAM) |
| `hartmann` | PSF 对 `[B,2,256,256]` | 148 子孔径斜率 `[B,296]` | `HartmannFFNet` |
| `shack` | 哈特曼子孔径阵列整幅图 `[B,1,256,256]` | 去噪补全后的完整干净整幅图 `[B,1,256,256]` | `ShackRestoreNet` |

- **Zernike 任务**：从在焦（`IFimg`）+ 离焦（`DFimg`）两张 PSF 直接回归 Zernike 系数。
- **哈特曼任务**：从同一对 PSF 直接回归 Shack-Hartmann 波前传感器的 148 个子孔径斜率，
  一次前向完成，不经过 Zernike、无迭代、无后处理，面向亚毫秒级 TensorRT 部署。
- **哈特曼整幅图恢复任务（`shack`）**：强闪烁下对整幅哈特曼图做「子孔径阵列 → 子孔径阵列」
  的去噪与缺失子孔径补全，输出仅相位、完整、光通量理想的图，详见文末章节。

---

## 目录结构

重构后按 **预训练 / 迁移微调 / 标准测试 / 实验分析** 四条职责拆分，根目录只保留 4 个薄 CLI 入口，
核心逻辑分别收拢在 `training/` 与 `analysis/` 包中，公共工具统一放在 `common/`：

```
AIAO-v2/
├── train_pretrain.py            预训练入口（--task hartmann / zernike / shack / ao）
├── train_transfer.py            迁移微调入口（--task hartmann 走 AO 抗遗忘迁移；shack/zernike/--plain 走通用微调）
├── test.py                      标准测试集评估 + 批量延迟基准入口（薄封装）
├── analyze.py                   实验分析统一入口（子命令 hartmann / shack / transfer，替代原 3 个 analyze_*.py）
├── common/                      通用工程工具（不依赖训练/分析上层模块）
│   ├── runtime.py               参数解析（--sim_set / key=value / img_scale）、batch 解包、批量推理、严格 JSON
│   └── checkpoint.py            checkpoint 读写与统一的「按 model_config 精确重建模型」（合并原先 3 份重复实现）
├── training/                    训练核心包
│   ├── engine.py                有监督评估循环、CheckpointTracker（history CSV / best 选优 / 恢复最优）、训练曲线
│   ├── pretrain.py              常规监督预训练 + AO 闭环仿真预训练（run_ao_pretrain）
│   ├── transfer.py              AO 抗遗忘迁移微调（回放+L2-SP+基线对照）与通用有监督微调（支持 L2-SP）
│   └── transfer_eval.py         迁移共享评估与报告（load_real_datasets / evaluate_slope_model / evaluate_and_report）
├── analysis/                    测试与分析核心包（不再反向 import 训练脚本）
│   ├── test_eval.py             标准测试集切分复现、延迟统计、报告/CSV/JSON/npz 与测试图件
│   ├── hartmann.py              PSF→斜率任务独立分析与展示图（analyze.py hartmann）
│   ├── shack.py                 Shack 图像去噪补全独立分析与展示图（analyze.py shack）
│   └── transfer.py              AO 迁移模型重评与重出图（analyze.py transfer）
├── models/                      模型定义（build_model 工厂、losses、ao_safety 安全保护，不依赖外层脚本）
├── datasets/                    数据（sim/cache/real 切分、AO 闭环仿真器、BPM 强闪烁仿真、ZerCof 标签换算）
├── metrics/                     评估指标与唯一绘图实现（viz.py、transfer_viz.py、shack.py、wavefront.py）
└── deploy/                      TensorRT 部署（C++ / DLL，TensorRT 8.6.1）
```

模型与数据统一从 `models` / `datasets` 包导入。训练/测试/迁移的所有命令见下文。

---

## 环境

```bash
# 先按目标机 CUDA 版本安装 PyTorch / torchvision（也可直接 pip install -r requirements.txt）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt        # numpy / scipy / scikit-learn / pandas / matplotlib / pillow / tqdm / onnx
```

### 单元测试与代码静态检查

```bash
python -m unittest discover -s tests -v
# 可选：pyflakes 静态检查（patent/ 目录不在代码检查范围内）
# pip install pyflakes && pyflakes $(git ls-files '*.py' ':!:patent') tests/*.py
```

`tests/` 覆盖子孔径几何一致性、tilt 标签剔除、损失跨设备计算、安全检查保护、`weights_only` 权重加载与参数覆盖、
回放消融步数一致性、合成替身元数据恢复，以及 C++ TensorRT sidecar 预处理与 Python 对拍（用最小桩引擎离线编译测试，无需真实 TensorRT）。

部署端另需：CUDA 11.8、TensorRT 8.6.1（不支持 TensorRT 10.x API）、CMake ≥ 3.20（Quadro RTX 4000 Turing，SM 75）。
构建 engine **不需要** `tensorrt` / `cuda-python` / `onnxruntime` 这几个 Python 包，
`deploy/build_engine.py` 用 `torch.onnx.export` 导出 ONNX，并只调用 TensorRT 自带的 `trtexec` 可执行文件。

---

## 快速开始

> **入口重构说明（新旧命令对照）**：原 `train.py`、`train_transfer.py --stage pretrain/finetune/all` 与
> 3 个 `analyze_*.py` 已拆分收拢，旧文件不再保留。对应关系如下：

| 旧用法（已移除） | 新用法 |
|---|---|
| `python train.py --task hartmann/zernike/shack ...` | `python train_pretrain.py --task hartmann/zernike/shack ...` |
| `python train_transfer.py --stage pretrain ... --pre_epochs 20 --pre_n_train 2400` | `python train_pretrain.py --task ao ... --epochs 20 --n_train 2400` |
| `python train_transfer.py --stage finetune ... --ft_epochs 12 --ft_lr 3e-4` | `python train_transfer.py --task hartmann --pretrain_weights <预训练.pth> ... --epochs 12 --lr 3e-4` |
| `python train.py --task shack --init_weights w.pth`（实测微调） | `python train_transfer.py --task shack --pretrain_weights w.pth ...` |
| `python analyze_hartmann.py --weights w.pth` | `python analyze.py hartmann --weights w.pth` |
| `python analyze_shack.py --shack_weights w.pth` | `python analyze.py shack --weights w.pth` |
| `python analyze_transfer.py --report ...` | `python analyze.py transfer --report ...` |

```bash
# 哈特曼 · 仿真数据（默认 free：自由任意相位函数空间分层均匀，不假设大气或变形镜先验）
python train_pretrain.py --task hartmann --data sim --n_train 1000 --epochs 20

# 仅大气湍流相位（与历史纯湍流版本一致）
python train_pretrain.py --task hartmann --data sim --phase_mode turbulence --n_train 1000 --epochs 20

# 哈特曼 · 实测数据
python train_pretrain.py --task hartmann --data real --data_dir ../dataset/hartmann --epochs 50

# Zernike（原有任务）
python train_pretrain.py --task zernike --data_dir ../dataset/def-onf-if/imgData-rr-z48

# 测试
python test.py --task hartmann --data sim --weights weights/hartmann_best.pth

# Shack-Hartmann 子孔径阵列去噪补全：在线仿真训练 / 测试
python train_pretrain.py --task shack --data sim --n_train 4000 --n_val 400 --n_test 400 --epochs 50
python test.py --task shack --data sim --weights weights/shack_best.pth

# 无标签真实帧推理（8/16-bit PNG/TIFF/BMP 自动按位深缩放，不做整幅归中）
python test.py --task shack --data real --data_dir path/to/raw_frames \
    --weights weights/shack_best.pth

# pth → ONNX → TensorRT engine（sm_75 + FP16）
python deploy/build_engine.py --weights weights/hartmann_best.pth \
    --out weights/hartmann.engine --fp16 --verify
python deploy/build_engine.py --weights weights/shack_best.pth \
    --model shack --out weights/shack.engine --fp16 --verify

# 编译 C++ 推理库（含 api_tst 与 shack_tst）
cd deploy && cmake -B build -DTENSORRT_ROOT=<TensorRT 目录> -DCUDA_ROOT=<CUDA 目录> && cmake --build build --config Release
```

冒烟测试（几分钟内跑完全流程）：`python train_pretrain.py --task hartmann --data sim --quick` 或
`python train_pretrain.py --task shack --data sim --quick --num_workers 0`。

完整的 `shack` 数据准备、缓存生成、成对实测微调、标定与部署流程见文末
[「哈特曼整幅图恢复（`--task shack`）」](#哈特曼整幅图恢复--task-shack)。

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

### 自由相位仿真与函数空间均匀覆盖（`--data sim` 默认开启）

只仿真 Kolmogorov 大气湍流时，相位分布局限在窄带幂律谱内，模型容易把「PSF 对 → 斜率」学成
湍流先验下的条件均值；一旦光路中出现变形镜面形、装调残余或其他任意非湍流相位就会失配。
为此 `datasets/simulate.py` 提供 `HartmannSimConfig` + `GeneralPhaseSimulator`，默认
`phase_mode="free"`：**既不假设大气湍流模型，也不假设任何变形镜（DM）器件模型**（没有执行器、
影响函数、可控模态阶数、行程限幅、DAC 量化或 DM/大气配比等先验），而是把相位直接当作光瞳上的
**任意二维函数 φ(x, y)**，在函数空间本身做分层均匀采样。对每一个采样到的相位 φ，严格派生一对数据：
- 在焦 / 离焦 PSF 图像对（衍射计算 + 相机域随机化 + 质心归中）；
- 该**同一个最终净相位**在子孔径内的平均梯度斜率分布。

因为模型直接从「任意净相位 ↔ 对应 PSF 对 ↔ 对应斜率分布」的样本中学衍射映射本身，大气湍流
（Kolmogorov 谱对应 `spectral`/`isotropic_field` 谱指数区间里的普通一点 `alpha≈11/6`）和任意
变形镜面形都只是这个函数空间里的普通子集，自然被覆盖而不被约束。

五个纯数学形态层（默认层间等权，全部是函数空间的数学形态，不对应任何具体器件）：

| 形态层 | 采样的相位函数形态 |
|---|---|
| `spectral` | 连续随机波矢平面波叠加：传播方向 θ 在 `[0, 2π)` 连续均匀、波数与初相分层采样，振幅谱指数 `alpha∈[-0.8, 3.0]` 从偏蓝谱到陡峭红谱连续变化（Kolmogorov 的 `alpha≈1.83` 只是其中普通一点），每帧波数 4~48 覆盖少波干涉到多波叠加——无固定正交基方向偏好 |
| `isotropic_field` | 各向同性核滤波随机场：径向核 `(1+(2πf·ell)^2)^{-p}`，相关长度 `ell∈[0.07, 0.8]`（光瞳半径单位）对数均匀、指数 `p` 分层采样，覆盖从细尺度粗糙相位到全光瞳平滑起伏 |
| `localized_bumps` | 局部凸起/凹陷叠加：1~24 个中心在光瞳内按面积均匀分布的椭圆凸/凹（基础宽度 `0.04~0.35` 光瞳半径对数采样、随机各向异性与朝向、高斯/紧支撑轮廓混合、随机正负非高斯幅值），半数叠加平滑随机场背景——覆盖非平稳、局部化任意相位 |
| `piecewise` | 随机分块相位：2~32 个随机 Voronoi 种子，softmax 分配温度 `tau∈[0.003, 0.2]` 对数均匀（从极锐利相位台阶连续插值到平滑过渡），高度分布混合截断高斯/均匀/`±1` 二值台阶，半数叠加平滑背景——覆盖分段台阶与陡峭局部梯度 |
| `free_mix` | 上述四类单位斜率归一化相位的自由凸组合：组合权重在 4 维单纯形上分层采样（稀疏度指数连续变化）——打破单一形态边界，覆盖交叉混合相位 |

「尽可能均匀」在高维相位函数空间的可执行口径（不做有限阶 Zernike 相位近似）：

1. **层间精确配额 + 层内拉丁超立方（LHS）分层**：按最大余数法把样本数精确分配到 5 个形态层并
   随机打散；每层的全部超参数（64 列 `u_s`）与原语参数（波矢/频率/初相、凸起位置/宽度/朝向/幅值、
   种子位置等 432 列 `u_m`）都在**非重叠列切片**上独立 LHS 分层，保证每个参数维度的一维边际在
   分箱上严格均匀，避免纯随机抽样 clustering。
2. **幅值跨尺度对数均匀分层**：目标矢量斜率 RMS `sqrt(mean(sx²+sy²))` 默认在 `slope_rms_range=(0.4, 30.0)`
   内**对数均匀** LHS 分层（`amp_log_uniform=True`，跨近两个数量级：从近衍射极限微弱相位到强像差
   散斑相位；`amp_log_uniform=False` 可切换为线性均匀），同时覆盖旧湍流典型值（~6.5~10）。
3. **可观测性与安全边界（非器件约束）**：精确扣除公共 tilt 与 piston（质心归中后公共 tilt 本就不在
   图像中）；仅设物理可观测性安全上限 `max_sub_slope=100.0`（单个最大子孔径矢量斜率上限，防止局部
   极窄尖峰把能量打出探测器视场）与 `max_phase_rms_waves=4.0`（光瞳平均相位 RMS 上限），实测全部形态层
   99% 样本至少有 94% 光能落在中心半径 110 px 内。频率与相关长度下限同样避免子孔径内多周期抵消导致的不可辨识噪声。
4. **严格标签同源**：先得到最终 `float32` 净相位 φ（同时送入衍射 FFT 计算 PSF），再由 φ 的中心差分
   梯度在子孔径掩膜内精确平均得到 `slopes`（与独立复核 `slopes_from_phase` 完全一致），保留全部非
   Zernike 局部/高频信息。返回的 `coefs` 仅为该斜率在 `n<=7` Zernike 梯度基上的最小二乘投影，供既有
   `wavefront_rms` 指标与绘图使用，**绝不反过来用投影重构标签**。
5. **逐样本确定性**：相位合成与成像的随机流均由该行计划参数 `(u_s, u_m)` 哈希独立派生，因此同一样本
   在单帧索引、批量取数、任意 `chunk_size` 或多进程 shuffle 下产生的图像与斜率完全一致。

训练与相机域随机化：

- **训练集逐 epoch 在线重分层**：`OnlineHartmannSimDataset` 只保存 MB 级参数计划，配合
  `training/pretrain.py` 每轮 `set_epoch(ep)` 重新生成 LHS 计划，样本不跨 epoch 重复，也不占用全量
  图像内存；`persistent_workers=False` 下 `num_workers>0` 多进程同样生效。
- **验证/测试集固定**：分别用 `seed+77` / `seed+99` 预生成一次，保证跨 epoch 选优指标可比；
  验证/测试与训练使用同一 `HartmannSimConfig`。checkpoint 的 `meta["sim_config"]` 保存完整
  配置，`test.py` 与 `analyze.py hartmann` 默认精确复现训练时的仿真分布。
- **分层指标**：训练日志与 `evaluate_loader` 额外输出 `val_rel_<形态层>` / `val_cos_<形态层>` 与
  `worst_src_rel`（跨形态层最差相对误差）；`test.py` 报告按形态层列出 relRMSE/cos 与跨层最差值。
- **相机与预处理域随机化**：离焦量抖动（`defocus_jitter`）、通道独立模糊/曝光/背景梯度、读出
  噪声 + 泊松散粒噪声、在焦/离焦独立机械漂移、质心归中（与 `center_psf` 同公式）及亚像素归中
  残差（`center_residual_px`）。网络结构与部署端 `center_psf` 契约完全不变。

常用配置示例（`--sim_set` 可重复传入，字段名见 `HartmannSimConfig`）：

```bash
# 默认自由任意相位（5 层等权 + 在线逐 epoch 新样本，推荐预训练）
python train_pretrain.py --task hartmann --data sim --epochs 50 --n_train 1000
# 显式指定等价写法
python train_pretrain.py --task hartmann --data sim --phase_mode free --epochs 50 --n_train 1000

# 自定义形态层配比（完整配比，未列出的层权重为 0）与斜率幅值范围；固定训练集（关闭在线重采样）
python train_pretrain.py --task hartmann --data sim \
    --sim_set 'source_weights={"spectral":2,"isotropic_field":1,"localized_bumps":1,"piecewise":1,"free_mix":2}' \
    --sim_set 'slope_rms_range=[0.5,40.0]' --sim_set 'online_train=false'

# 旧版纯大气湍流路径：始终与历史 make_simulated_dataset 逐位一致（强制固定训练集）；
# 训练与测试保存/沿用同一配置（旧 checkpoint 用 test.py / analyze.py 评估时自动回到旧湍流测试池）
python train_pretrain.py --task hartmann --data sim --phase_mode turbulence
python test.py --task hartmann --data sim --weights <ckpt.pth>
python analyze.py hartmann --weights <ckpt.pth>            # 可另加 --phase_mode turbulence 做跨分布压力测试
```

Python 侧接口：`make_simulated_dataset(n, sim_config=..., source_weights=...)`（离线固定集）、
`GeneralPhaseSimulator(cfg).simulate_phases(source, n)` / `slopes_from_phase(phi_full)`、
`OnlineHartmannSimDataset(n, cfg=...)`（在线数据集），均从 `datasets` 包导出。
`phase_mode="turbulence"` 表示纯湍流分布（始终走旧版固定集生成函数，只读取其原生参数）。`--sim_set`
与旧 CLI 参数（`--extent/--noise/--defocus/--wavefront/--center_thr/--no_shift/--no_center`）同时
给出时，显式传入的旧 CLI 参数优先。

---

## 数据格式

### Zernike 任务

```
<data_dir>/
    IFimg{idx}.jpg      在焦 PSF
    DFimg{idx}.jpg      离焦 PSF
    ZerCof{idx}.txt     35 个 Zernike 系数（ANSI/OSA 排序），每行一个
```

默认预处理：`log1p` + resize 到 224×224（`--no_log` 可关闭）。

### 哈特曼实测数据

```
<data_dir>/
    IFimg{idx}.jpg      在焦 PSF
    DFimg{idx}.jpg      离焦 PSF
    HSSlop{idx}.txt     斜率标签，每行一个数，共 148×2 行，
                        顺序 [x0, y0, x1, y1, ...]
```

标签顺序必须与 `build_circular_subap_coords(148)` 一致。

### 输入量级约定（重要）

哈特曼网络内部不做预处理，因此**训练与部署的缩放必须一致**：

| 环节 | 参数 | 默认 |
|---|---|---|
| 训练 / 测试 | `--img_scale`（`x = raw / img_scale`） | `255` |
| 部署 | `<engine>.config.json` 的 `preprocess.divisor`（C++ 自动读取，缺省 255） | `255` |

8-bit 相机读数两者都填 255（值域落到 `[0,1]`）；16-bit 相机两者都填 65535。
仿真数据峰值归一化到 1.0，值域同在 `[0,1]`，因此仿真与实测可以混用训练。
**不做 log1p / sqrt 等压缩变换**（那是 Zernike 任务的预处理）。

### 光斑质心归中（实测数据默认开启）

实测数据的光斑位置每天都在变，而输出头是**位置锚定**的（固定圆形光瞳掩膜 +
`grid_sample` 固定 148 点，子孔径间距在输入图上约 17 px），几十像素的漂移属于
采样点与真实子孔径错配，靠数据增强学不出不变性。因此实测数据在送入网络前
**先把光斑移到图像中心**：

| 环节 | 参数 | 默认 |
|---|---|---|
| 训练 / 测试 | `--no_center` / `--center_thr` | 开启 / `0.05` |
| 部署 | `<engine>.config.json` 的 `center` / `center_thr`（C++ 自动读取） | `true` / `0.05` |

流程：阈值化强度加权质心（阈值 `= center_thr × max`）→ 整幅图亚像素双线性平移到
`((W-1)/2, (H-1)/2)`（与 `grid_sample(align_corners=True)` 的坐标 0 同一像素）→
越界抽头按 0 处理，即被推出画面的源像素丢弃、腾出的区域填 0。在焦 / 离焦各自独立归中。
实现见 `datasets/hartmann.py` 的 `centroid_xy` / `center_psf` 与
`deploy/tensorrt_infer.cpp` 的 `preprocess()`，**两端逐式对应，不要单方面改一侧**。
部署端为纯 CPU、纯 STL（无 OpenCV），重采样与 `/255` 融合在同一个循环里。
仿真数据（`--data sim`）同样在加噪后做归中（`center=True, center_thr=0.05`）：旧纯湍流路径
直接调用同一个 `center_psf`，`free` 自由相位路径使用同阈值质心公式与双线性抽头补零规则的批量实现
`_center_psf_batch`，并额外模拟 `center_residual_px` 的亚像素归中残差，顺序与实测一致
（先加噪、后归中）；训练 / 测试脚本的 `--no_center` / `--center_thr` 对 sim 与 real 同时生效。
仿真波前默认**不含公共 tilt**：旧湍流路径在 Kolmogorov 权重归一化后把 n=1 置零，`free`
路径在最终相位上精确减去公共倾斜平面与活塞常数（`exclude_tilt=True`），输入 PSF 与斜率标签
都不含倾斜，随机平移只模拟机械漂移——这样无论归中与否，输入与标签的口径都一致。

---

## 部署（TensorRT）

完整说明见 [`deploy/README.md`](deploy/README.md)。链路：

```
train_pretrain.py      → weights/hartmann_best.pth
deploy/build_engine.py → weights/hartmann.onnx → weights/hartmann.engine   （sm_75 + FP16）
deploy/*.cpp           → model_infer.dll / libmodel_infer.so
```

engine 约定（`tensorrt_infer.cpp` 与 `build_engine.py` 共用，详见 [`deploy/README.md`](deploy/README.md)）：

| 项 | 斜率 engine（`kind=0`） | Shack 图像 engine（`kind=1`） |
|---|---|---|
| binding 名 | `input` / `output` | `input` / `output` |
| input | NCHW `[1, 2, 256, 256]` float32 | `[1, 1, 256, 256]` float32 |
| output | `[1, 296]` float32，展平顺序 `[x0,y0,x1,y1,...]` | `[1, 1, 256, 256]` float32 |
| batch | 固定 1（拒绝动态 shape） | 固定 1（拒绝动态 shape） |
| C++ 预处理 | `x = raw / divisor`（自动读 sidecar）+ 两通道各自质心归中 | `x = raw / img_scale` + `[0,1]` 裁剪，**不做质心归中** |
| 目标显卡 | Quadro RTX 4000 Turing（sm_75），CUDA 11.8、TensorRT 8.6.1 | 同左 |

导出图已验证：binding 名正确、**无 `If` / `Loop` / `Scan` 控制流算子**，
网络内无 `Log`/`Sqrt`/`Div` 预处理算子（`shack` 中 `F.interpolate` 含 1 个静态 `Shape` 节点，TRT 构建时常量折叠）。
`build_engine.py` 会自动传 `dynamo=False` 使用 TorchScript 静态导出以兼容无 `onnxscript` 的环境，并在 engine 旁生成
`<stem>.config.json` 记录预处理约定。C++ `Model_Init` 会自动读取该 sidecar 的预处理参数（无需改常量重编译）。
C++ 部署仅支持 `hartmann`（斜率）与 `shack`（图像复原）两类模型，`zernike` 系数回归模型会被 `build_engine.py` 明确拒绝。

---

## 评估口径

`metrics/wavefront.py` 中的 `ZernikeSlopeBasis` 是**公共打分尺**：把斜率按最小二乘投影成 Zernike 系数并合成波前。
各任务独立调用它并与**本任务自身的参考真值**比较（`hartmann` 相对相位真值系数；`shack` 主口径相对干净目标图 COG 斜率拟合的系数），
不做跨任务链路对比，网络前向也不经过 Zernike。

分解口径：`tilt (n=1)` / `低阶 (n=2,3)` / `中阶 (n=4,5)` / `高阶 (n=6,7)`。
`wavefront_rms` 的总残差是**样本平均**，与 `mode_breakdown` 的 `total`
（逐模态 RMS 平方和）口径不同，后者仅用于观察误差分布。

---

## AO 真实设备迁移：闭环仿真预训练 → 真实数据微调（`hartmann` PSF→斜率专属）

### 1. 为什么必须做「闭环过程预训练 + 防遗忘微调」

如果只用真实静态采集的「畸变图像对 + Zernike 系数（`ZerCof`）」训练模型，模型见过的输入只覆盖**开环/静态畸变**。
一旦把它放进真实 AO 闭环驱动变形镜（DM），它会在迭代过程中看到训练集里从未出现过的观测：

- **部分校正收敛态**：残余像差逐渐变小，PSF 趋近衍射极限，斜率幅值随之变小；
- **过校正 / 振荡态**：回路积分增益偏大或 DM 标定偏差使部分模态**相位被加过头、斜率符号反转**；
- **发散与行程饱和态**：增益过大、极性反接或延迟失配导致残余波前不断放大，DM 相位撞上**行程限幅削顶**（并伴随积分 windup）；
- **突发跳变态**：执行器毛刺或大气瞬变使原本已接近校正的波前突然冒出局部大斜率。

在这些观测下，静态数据训练出的模型可能输出方向错误的斜率，DM 据此继续加码就会把镜面相位越推越偏。
本模块让模型**先在闭环仿真环境里预训练（把上述状态全部看遍），再在真实数据上微调迁移**；同时微调阶段
默认加入**闭环仿真回放（sim replay）+ 相对 L2-SP 权重锚定**，避免纯真实微调把刚学到的闭环危险状态「灾难性遗忘」掉。

### 2. 模块组成

| 文件 | 作用 |
|---|---|
| `datasets/ao_loop.py` | `AOClosedLoopConfig` + `AOLoopSimulator`：连续 AR(1) 大气演化 + DM 实际补偿相位 `a_dm`（含模态增益不均、模态串扰、可选单模态极性反接、单模态与总 RMS 行程限幅、防 windup 范数约束）+ NCPA 静态像差。残余波前系数 `r = a_atm - a_dm + a_ncpa`（单位 waves），PSF 对由 `φ_res = 2π Σ r_k Z_k` 衍射生成，**斜率标签取真实残余波前的子孔径平均相位梯度** `r @ G.T`（与 `compute_slope_labels` 等价，误差 ~2e-6）。内置 6 类状态配比（`static / converging / overshoot / diverging / saturated / transient`）与相机成像域随机化（离焦量抖动、通道独立高斯模糊、曝光增益、背景杂光与梯度、读出噪声 + 散粒噪声、归中残差偏移）。另提供 `export_synthetic_real_zernike_dataset` 生成「只有静态畸变 + ZerCof」的磁盘替身数据用于无硬件验证。 |
| `datasets/hartmann.py`（扩展） | 新增 `ZernikeLabeledSlopeDataset`：同时支持 `HSSlop*.txt` 斜率标签与 `ZerCof*.txt` 泽尼克系数标签；支持 35 个非 piston 或 36 个含 piston 文件（`--z_piston auto/with/without`），单位 `wave` 或 `rad`（`--z_unit`）以及额外乘数 `--z_scale`，默认剔除 tip/tilt（与 `center_psf` 归中消除倾斜可观测性一致）后通过 `basis.slopes_from_coefs` 精确换算成 296 维斜率。同时修复原 `_read_gray_float` 先 `convert("L")` 导致 16-bit 图像亮部被截断到 255 的问题（现复用保留原始位深的 `read_gray_scaled`）。 |
| `metrics/wavefront.py`（扩展） | `ZernikeSlopeBasis` 新增 `slopes_from_coefs`（系数→斜率正向矩阵乘法，加速标签换算）与 `modal_reconstructor`（只对 DM 可控模态求最小二乘重构矩阵，避免把不可控高阶模态噪声反馈进 DM）；`G` 的构造优化为全模态一次梯度求值（数值结果不变，提速数十倍）。 |
| `models/ao_safety.py` | `RelativeL2SP`（无量纲相对参数漂移正则 `sum||θ-θ0||²/sum||θ0||²`）；`ClosedLoopSafetyGuard`（主机侧指令限幅保护器：单模态增量上限、总增量范数上限、非有限输出拒绝并保持原指令，纯 numpy，不进 ONNX）；`run_closed_loop_rollout`（把网络真正放入闭环回路，逐迭代渲染 PSF → 网络预测斜率 → 可控模态重构 → DM 指令更新，统计残余波前收敛率、发散率、DM 行程饱和率与步均方向 cos）。 |
| `train_pretrain.py --task ao`（`training/pretrain.py: run_ao_pretrain`） | AO 闭环仿真预训练入口，输出 `weights/hartmann_transfer_pretrain_best.pth`（含 `meta.ao_config`），供后续真实迁移微调直接加载。 |
| `train_transfer.py --task hartmann`（`training/transfer.py`） | AO 抗遗忘迁移微调入口：加载 `--pretrain_weights`（微调起点），自动沿用预训练 ckpt 中的 `ao_config` 构建回放仿真（可用 `--ao_set` 显式覆盖）。内置公平对照组 `real_only_ft`（同一预训练起点，`sim_replay_ratio=0, l2sp=0`），输出微调权重、CSV 历史、`transfer_report.json/md` 与 4 张实验图。核心评估逻辑位于 `training/transfer_eval.py: evaluate_and_report`，供训练与重评估共用。 |
| `analyze.py transfer`（`analysis/transfer.py`） | 对已训练好的权重**重新评估、重新出图（无需重训）**：读取 `transfer_report.json` 里的权重路径、真实数据口径与 AO 配置，用与训练完全相同的固定种子重建真实留出测试集、闭环压力测试集与在环 rollout，重新生成 4 张图 + 报告。支持 `--out_root / --data_dir / --rollout_gains / --n_stress / --models / --skip_rollout` 等覆盖项。 |
| `metrics/transfer_viz.py` | 4 张迁移专属图：`transfer_overview.png`（分状态斜率精度、相对预训练误差倍数热力图、真实集波前抑制、分状态方向余弦）、`transfer_closed_loop.png`（在环残余收敛曲线含 P10–P90 带 + 收敛/发散/DM 饱和率）、`transfer_training_curves.png`（预训练收敛 + 微调真实精度 vs 闭环状态保持曲线）、`transfer_hard_showcase.png`（危险状态下 PSF 与蓝真值/红预测矢量叠加）。 |

### 3. 真实采集数据的标签与单位约定（上真实设备前务必核对）

假设你的目录是：

```
real_capture/
├── IFimg0.png ...      在焦 PSF（也支持 jpg/tif/bmp 等，前缀可用 --prefixes 改）
├── DFimg0.png ...      离焦 PSF
└── ZerCof0.txt ...     每行一个 Zernike 系数（35 个非 piston 或 36 个含 piston）
```

1. **系数顺序**：默认与仓库 `_zernike_modes` 的 ANSI 索引顺序一致（索引 0 为 `(0,0)` piston，索引 1/2 为 `(1,∓1)` tilt，索引 3/4/5 为 `n=2` …）。
   - 若文件是 36 行（含 piston）→ `--z_piston with`（或 `auto` 自动识别）；
   - 若文件是 35 行（去掉 piston）→ `--z_piston without`（`auto` 在 `n_max=7`、K=36 时也会自动识别为不含 piston 并从索引 1 对齐）；
   - 若你的文件只有前 M 个低阶模态或截断了高阶模态，也可直接用 `--z_piston` 指定起点，只要 `起点 + M ≤ K = (n_max+1)(n_max+2)/2`，必要时用 `--n_max` 调大基矩阵阶数。
2. **系数单位**：仓库内部斜率标签定义为子孔径内平均相位梯度（rad / 归一化单位长度），对应相位 `φ = 2π Σ a_k Z_k` 中 `a_k` 的单位是**波长倍数 waves**。
   - 若你的 `ZerCof` 单位是 **波长 λ** → `--z_unit wave`（默认）；
   - 若单位是 **弧度 rad**（相位）→ `--z_unit rad`（内部自动除以 `2π`）；
   - 若单位是 **微米 μm** → `--z_unit wave --z_scale <1/工作波长μm>`（先转成 waves，或由 `z_scale` 一次乘到位）。
3. **Tip/Tilt 与归中**：输入默认开启与部署端 C++ 完全一致的 `center_psf` 质心归中（`--img_scale` 8-bit 为 255、16-bit 为 65535，必须与部署 sidecar 的 `divisor` 相同，C++ 会自动读取）。归中会抹掉整体 tilt，因此标签默认也**剔除 tip/tilt**（`exclude_tilt=True`）；若你的系统没有归中且单独闭环了 tilt，可配合 `--no_center --include_tilt`（须与部署端预处理严格一致）。
4. **域随机化要匹配真实设备特性**：预训练仿真的 `defocus`（离焦相位项幅值，rad）、`wavefront_rms_waves`（入射湍流强度 λ）、`stroke_total_rms` / `stroke_per_mode`（DM 行程限幅，λ）、`dm_gain_min/max`、`dm_crosstalk` 等可通过 `--ao_set key=value` 覆盖。如果你的 DM 可控模态不是 `n=2..6`，用 `--ao_set dm_n_min=... --ao_set dm_n_max=...` 改成实际可控阶数。

### 4. 使用方法与命令

```bash
# 方式 A：分两步（推荐：先闭环仿真预训练，再用预训练权重做真实迁移微调）
# Step 1：闭环仿真预训练（可选 --init_weights 从已有的静态 PSF 权重暖启动；不加则随机初始化）
python train_pretrain.py --task ao \
    --n_train 2400 --n_val 360 --epochs 20 \
    --out_root ./transfer_out

# Step 2：真实数据微调（默认同跑 real_only_ft 基线与回放+L2-SP 迁移组，自动产出全部对比图与报告）
python train_transfer.py --task hartmann \
    --pretrain_weights ./transfer_out/weights/hartmann_transfer_pretrain_best.pth \
    --data_dir /path/to/real_capture \
    --z_unit wave --z_piston auto \
    --epochs 12 --lr 3e-4 --sim_replay_ratio 0.4 --l2sp 5.0 \
    --out_root ./transfer_out

# 方式 B：一条命令顺序跑完闭环预训练 → 抗遗忘迁移微调与在环评估
python train_pretrain.py --task ao --out_root ./transfer_demo \
    --n_train 2400 --epochs 20 && \
python train_transfer.py --task hartmann \
    --pretrain_weights ./transfer_demo/weights/hartmann_transfer_pretrain_best.pth \
    --data_dir /path/to/real_capture \
    --out_root ./transfer_demo

# 无真实数据时自动用合成替身演示；加 --quick 做完整冒烟测试（约 1 分钟 CPU）：
python train_pretrain.py --task ao --quick --out_root /tmp/pre_smoke && \
python train_transfer.py --task hartmann \
    --pretrain_weights /tmp/pre_smoke/weights/hartmann_transfer_pretrain_best.pth \
    --quick --out_root /tmp/pre_smoke

# 可选：给微调传 --static_baseline_weights /path/to/static_psf_model.pth，
# 报告与图件会额外纳入 static_init（未做闭环预训练的纯静态模型）对照组。
```

**输出产物**（均位于 `<out_root>` 下）：
- `weights/hartmann_transfer_pretrain_best.pth`：闭环仿真预训练最优权重（默认按 `active_rel` 选优，即收敛/过校正/发散三个闭环活跃态的平均 relRMSE；避免默认 `worst_rel` 被幅值极大的行程饱和态噪声独占而总在早期轮次误选）；
- `weights/hartmann_transfer_ft_best.pth`：回放 + L2-SP 迁移微调最优权重（默认按 `真实val rel + 仿真最差状态 rel` 的 `score` 选优）；
- `weights/hartmann_real_only_ft_best.pth`：纯真实微调基线权重（用于对照）；
- `transfer_report.md` / `transfer_report.json`：三组模型（若给了 `--init_weights` 还会额外纳入起点纯静态模型 `static_init` 作「未闭环预训练」对照）的真实测试指标、6 类闭环状态斜率精度与方向余弦、在环闭环 rollout 收敛/发散/DM 饱和率（含开启 `ClosedLoopSafetyGuard` 后的对照），全部测试池/随机种子固定，互不重叠；
- `figures/` 下 4 张图。

**重新评估 / 重出图（不重训）**：拿到报告和权重后，可用 `analyze.py transfer` 按同一套固定测试池复现全部指标与图件；也适合改了增益区间、压力测试规模或图件排版后快速重出：

```bash
# 完整复评（真实留出集 + 6 状态压力测试 + 4 组在环 rollout + 出图 + 报告），结果与训练时逐位一致
python analyze.py transfer --report ./transfer_out/transfer_report.json

# 换增益/换压力测试规模重评，输出到新目录（不动原结果）
python analyze.py transfer --report ./transfer_out/transfer_report.json --out_root /tmp/reeval \
    --rollout_gains 0.3,0.6,1.0 --rollout_episodes 48 --rollout_steps 16 --n_stress 960

# 快速重出图：只评估部分模型并复用报告里已保存的 rollout 结果
python analyze.py transfer --report ./transfer_out/transfer_report.json --models pretrain,transfer_ft \
    --skip_rollout --out_root /tmp/reeval_fast
```

### 5. 上真实 DM 闭环前的安全建议

1. **在环增益覆盖检查**：用 `--rollout_gains 0.3,0.5,0.8,1.2` 覆盖你控制器实际使用的积分增益区间（考虑帧延迟、等效增益偏大等保守余量），确认模型方向 cos 在常用增益下显著为正且 `diverged_rate` 低。
2. **首次闭环先小增益、开启主机限幅**：报告里单独给出了迁移模型开启 `ClosedLoopSafetyGuard` 后的在环表现。首次上镜建议先用保守积分增益 + 单步/总增量限幅运行若干拍，确认残余波前确实向 0 收敛后再放开步长。
3. **部署侧网络本身不变**：`HartmannFFNet` 结构与输入输出契约没有改动，迁移微调产出的 `.pth` 可直接用原有 `deploy/build_engine.py` 导出 ONNX / TensorRT engine；`ClosedLoopSafetyGuard` 属于网络之外的主机控制逻辑（纯 numpy，十几行逻辑可直接翻译进 C++ 回路）。

---

## 已知局限

质心归中会抹掉全局位移，因此**光斑位置携带的 tilt 不可观测**——tilt 由光斑位置体现，
而机械平移与 tilt 引起的光斑位移在单次观测中不可分离。标签中的 tilt 已闭环时归中不损失
任何信息；若需要保留 tilt，则应先标定一次得到固定偏移量再归中（只归中固定偏置），
或把归中量 `(dx, dy)` 作为额外输出保留。

当前 `split_dataset` 是在**单个数据目录内**随机切分 train / val / test，
跨天（跨目录）泛化能力无法从现有指标看出来。

engine 与显卡 SM、TensorRT 版本绑定，必须在目标机上构建。

---

## 哈特曼整幅图恢复（`--task shack`）

强闪烁大气湍流下，哈特曼传感器各子孔径光斑受光强起伏和暗区影响，部分光斑极弱甚至缺失，
叠加串扰、泊松噪声和读出噪声后，传统重心法（COG）在弱光/缺失子孔径上严重失效。
`shack` 任务训练一个「子孔径阵列 → 子孔径阵列」的端到端恢复网络，输出**干净、完整、仅相位、光通量均匀**的哈特曼图：

- 输入：含振幅闪烁、散射串扰、散粒/读出噪声、随机死格与背景的真实/仿真原始帧 `[B, 1, H, W]`（值域 `[0,1]`）；
- 目标：与输入**同一波前相位**（保留相位斜率引起的正确光斑位移），但振幅均匀、无噪声、无串扰、
  每个有效子孔径格内光通量严格相等的参考帧 `[B, 1, H, W]`。

> **物理意义**：网络学习的是「抹平振幅闪烁、补全缺失光斑、抑制串扰与噪声，同时保留正确的相位位移」，
> 而不是把光斑全部拉回几何中心。因此下游直接对恢复图做常规格内 COG 就能得到接近真实相位梯度的斜率，
> 且各子孔径光通量均匀，弱光格的 COG 方差大幅降低。

整条链路已经完整打通：**仿真与缓存、损失函数、训练（按验证集指标选最优）、测试评估（自动加载最优权重）、
真实无标签推理、真实噪声标定、成对实测微调、ONNX 导出、TensorRT engine 构建校验与 C++（纯 C API）图像推理**。

---

### 1. 仿真数据与 v2 重要修复（务必阅读）

`datasets/shack_sim.py` 用分步光传播（BPM）生成成对数据，不做「贴图式」造假：

| 步骤 | 做法 |
|---|---|
| 湍流 | Kolmogorov / von Karman 相位屏（FFT 法，`von Karman` 外尺度 `outer_scale_px`），分 `n_slab=3` 层 |
| 闪烁 | 每层「加相位屏 → 自由空间传播 Δz」，接收场 `E = A·exp(iφ)` 同时给出振幅起伏 `A` 与相位 `φ` |
| 成像 | 每个 `cell_px×cell_px` 子孔径的复振幅子场嵌入 `M×M` FFT 网格做 FFT → 焦平面强度（`M = round(cell_px·spot_fwhm_px)`，1 个频谱 bin = 1 个探测器像素，1 bin 频率宽 = `1/M` 周/瞳像素），再取中心 `cell_px×cell_px` 放回整幅图；散射光落进相邻格形成自然串扰 |
| 探测器 | 泊松散粒噪声 + 高斯读出噪声（`read_noise_e`）+ 背景（`background_e`）+ 满阱截断（`full_well_e`）+ 高斯残差模糊（`sigma_blur_px`）+ 整幅曝光抖动 `flux_jitter`（输入与目标同乘） |
| 缺失标签 `missing` | 格内光通量比 `< missing_thresh`（默认 `0.08`）、峰值信噪比 `< missing_snr`（默认 `5.0`）或随机死格 `dropout_prob`（默认 `0.02`）命中即为缺失 |
| 目标图 `target` | 同一相位 `φ`（在**未 dropout 的子场**上计算，保证死格处相位梯度标签依然正确）、均匀振幅、无噪声、逐格能量归一到相同标称光通量后放置 |

**几何与标定关系**：默认 256×256 图、16×16 px/格、14×14 居中井字网格（四周各留 1 格边距）内按 `outer_radius=0.90` 裁出
**148 个有效子孔径**，顺序与 `hartmann` 任务的 `build_circular_subap_coords(148)` 完全一致。
其余标定关系：`d/λ = 150`（`lambda_px = cell_px/(d/λ)`）、衍射光斑尺度参数 `spot_fwhm_px = 3.0`（对应 `M = 48`、零倾斜半高像素宽约 4 px）、
Rytov 方差 `σ_R² = 0.6287·(r_F/r0)^{5/3}`、默认 `d/r0 ∈ [0.5, 1.2]`、`r_F ∈ [20, 45] px`。

**参数约束**：`cell_px` 需为 8 的倍数（网络 3 次下采样 / 上采样对齐），`M = round(cell_px*spot_fwhm_px)` 需为整数、
`M >= cell_px` 且 `(M - cell_px)` 为偶数（`ShackSimConfig.__post_init__` 会校验并给出中文报错）。

**典型量级与统计**（默认配置实测抽样）：

- `σ_I²`（闪烁指数）均值约 `1.15`（典型范围 `0.9–1.3`），子孔径光通量比标准差约 `0.5–0.66`；
- 每帧缺失子孔径数**典型 p05–p95 区间约 `1–12` 个 / 148**，全样本范围会更宽（实测 `1040` 帧范围约 `0–16` 个，均值约 `5.1` 个）。
  如需更极端的缺失比例，调大 `dropout_prob` / `missing_thresh` 或加强 `d_over_r0`（见下方「参数调整」）。
- 平面波标定质心增益 `disp_per_grad ≈ 7.26 px / (rad/瞳像素)`；COG 位移换算斜率的系数
  `slope_per_px = pupil_radius_px / disp_per_grad ≈ 16.3`（单位：`rad / 归一化光瞳半径`，与 `ZernikeSlopeBasis` 一致）。

#### v2 相对早期草稿修复的关键问题（旧数据/权重不兼容）

1. **零倾斜光斑零点偏移（`half_bin` 符号反了）**：FFT 半格移位相位因子符号原写为 `+1j`，导致无像差光斑的格内质心
   系统性偏移约 `(+0.95, +0.95) px`。已改为 `-1j`，零倾斜质心严格为 `(0.000, 0.000) px`，均匀光斑峰值对称落在相邻两像素。
2. **随机死格把目标相位也清零了**：旧版在模拟 dropout 之后才计算目标斜率，导致死格子孔径的目标光斑回到原点（把真实相位梯度抹成 0），
   与补全目标自相矛盾。已拆分为 `patches_all`（算目标相位与目标斜率）和 `patches_in`（仅输入做 dropout）。
3. **缓存切分重叠 / 随机泄漏**：现在 train / val / test 下标从**同一个随机排列连续切片**，严格零重叠；
   并把 `split_indices` 同时存入 checkpoint 的 `meta` 与 `logs/shack_split.json`，`test.py` 默认自动复现同一测试集。
4. **16-bit 读取假支持**：旧版 PIL `convert("L")` 会把 16-bit 图直接截断到 8-bit。现在 `read_gray_scaled` 按原生 mode/dtype
   判定位深：8-bit 除以 `255`，16-bit（`I` / `I;16` / `uint16`）除以 `65535`；`img_scale="auto"` 自动选择，`img_scale=0` 不缩放。
5. **测试用最后一轮权重**：`train.py` 旧版训练完直接拿最后一轮权重测试。现在测试前强制加载验证选出的 `best` checkpoint 的 `state_dict`。
6. **质心位移超上限崩溃**：高阶湍流偶尔连续多次重采样仍超 `max_disp_px` 时抛异常，现在达到 `max_tries` 后返回位移最小的一帧并在
   `stats['disp_relaxed'] = True` 中记录，不中断数据生成。

> **兼容性警告**：缓存格式版本已升级为 `CACHE_VERSION = 2`（新增 `slope`、修复目标相位与零点偏移、写入 `cog_gain`）。
> 旧版 v1 缓存读取时会发出 `UserWarning` 提示，**请重新生成缓存并重新训练权重**；旧权重也不要用 `--init_weights` 混用。

---

### 2. 网络结构 `ShackRestoreNet`

`models/shack.py`（默认 `base_ch=32, dim=128, depth=6, heads=4` 时参数量 **2.352 M**；轻量配置 `base_ch=16, dim=64, depth=3` 为 **0.505 M**）：

```
输入 [B,1,256,256] × 固定格掩膜 mask（可选 cell_mask）
  → 像素编码    conv / ResBlock / DownRes ×3           [B,C,256,256] → [B,4C,32,32]
  → 子孔径化    每个 16×16 格子压成 1 个 token         [B, dim, 16, 16]
  → 全局注意力  Transformer × depth（默认 6）：全部子孔径两两注意力，
                二维相对位置偏置 + 光瞳外/边距无效格屏蔽
  → 像素解码    ConvTranspose + U-Net skip ×3 → 1×1 卷积（末层零初始化）
  → 残差重建    F.relu(x * mask + delta) * mask       [B,1,256,256]
```

- **为什么用子孔径全局注意力**：光斑位移场是相位梯度场（无旋、空间连续），缺失子孔径的位移必须借助周围子孔径的
  相位连续性推断，需要跨子孔径的非局部信息；而在 `16×16 = 256` 个格 token（有效 148 个）上做自注意力代价很小。
- **固定格掩膜与残差跳连（`use_cell_mask=True` 默认开启）**：
  - 输入先乘 `mask`（只保留 148 个物理有效格的像素），避免边距与光瞳外噪声干扰；
  - 网络预测残差 `delta`，输出 `F.relu(x*mask + delta) * mask`，保证物理无效格输出**严格为 0**（便于直接做格内积分/质心）；
  - 末层 `1×1` 卷积权重零初始化，训练第一步输出就等于掩膜输入，梯度平稳、收敛快；
  - 所有掩膜用非持久 `buffer` 保存（不写入 `state_dict`），可用 `--no_cell_mask` 关闭。
- **部署友好**：全图静态 shape；注意力用显式 matmul + softmax（不依赖 SDPA 融合算子）；GELU 采用 `approximate="tanh"`，
  ONNX 图中无 `Div` 算子；网络内部不做缩放/归一化，输入输出均为 `[0,1]` 归一化量级。

---

### 3. 损失函数 `ShackRestoreLoss`

`models/losses.py` 中实现三项损失（总损失为三项加权和，默认 `w_pixel=1.0, w_half=0.5, w_flux=0.5, w_centroid=0.2`）：

**缺失格权重**：对第 `i` 个样本的第 `j` 个有效子孔径，若 `missing[i,j]=1`（输入中该格缺失），权重
`w_{ij} = 1 + missing_boost * missing_{ij}`（默认 `missing_boost=1.0`，即缺失格权重是普通格的 `2` 倍），
并在样本内归一化使 `mean_j(w_{ij}) = 1`。下文记按 `w` 加权并归一化的均值为 `wmean(·)`。

| 分项 | 公式 | 默认系数与超参 |
|---|---|---|
| 像素 Charbonnier（全分辨率 + 半分辨率） | `L_pixel = w_pixel * wmean_j( (1/c²)Σ_{p∈cell j} ρ_charb(Î_p - T_p) + w_half * (1/(c/2)²)Σ_{q∈cell j} ρ_charb(avg2x2(Î)_q - avg2x2(T)_q) )`，其中 `ρ_charb(d) = sqrt(d² + ε²) - ε` | `w_pixel=1.0`，`w_half=0.5`，`charb_eps=1e-3`（半分辨率项平滑约束暗缺失格的大尺度能量分布） |
| 子孔径光通量相对 L1 | `L_flux = w_flux * wmean_j( |F^p_j - F^t_j| / (F^t_j + flux_eps) )`，`F_j = Σ_{p∈cell j} I_p` | `w_flux=0.5`，`flux_eps=0.05`（促使恢复后各格光通量均匀回到目标水平） |
| 可微子孔径质心损失 | `L_centroid = w_centroid * wmean_j( sqrt((cx^p_j - cx^t_j)² + (cy^p_j - cy^t_j)² + β²) - β )`，其中 `cx_j = Σ x_rel I / (F_j + flux_eps)`（相对格中心） | `w_centroid=0.2`，`centroid_beta=0.2 px`，`centroid_flux_eps=0.05`（单位像素，直接约束下游 COG 精度） |

每次 `forward` 后，`criterion.last_components` 保存未再乘外部系数的日志分项（`pixel` / `flux` / `centroid` 三项**已含**各自 `w_*` 权重），
训练日志 `logs/shack_history.csv` 会记录 `train_loss_pixel / train_loss_flux / train_loss_centroid` 以及验证集全量指标。
CLI 可用 `--w_pixel / --w_half / --w_flux / --w_centroid / --missing_boost` 调整权重。

---

### 4. 数据来源、目录格式与切分规则

`shack` 支持三种 `--data`：

| `--data` | 训练 | 测试 | 说明 |
|---|---|---|---|
| `sim`（默认） | ✅ | ✅（有真值完整报告） | 在线仿真，按索引定种子；train / val / test 种子分别为 `seed`、`seed+77`、`seed+99`，互不重叠 |
| `cache` | ✅ | ✅（有真值完整报告） | 读取 `python -m datasets.shack` 落盘的 memmap 缓存（`input.npy` uint16 按 `/65535` 还原、`target.npy` float16，不占内存） |
| `real` 无 `target_dir` | ❌（有监督任务拒绝无标签训练） | ✅（无真值统计报告 + 恢复图落盘） | 真实原始帧推理；读取支持 `.bmp/.png/.tif/.tiff/.jpg/.jpeg` |
| `real` 有 `target_dir` | ✅（成对实测微调） | ✅（有真值完整报告） | 按**文件名主干（不含扩展名）**配对 `data_dir` 与 `target_dir` 中的同名文件；辅助标签 `flux/missing/centroid/cog_input/slope` 实时计算 |

**切分规则（`build_dataloaders("shack", ...)`）**：

- `sim`：由 `--n_train / --n_val / --n_test` 直接指定样本数（`--quick` 自动改为 `16 / 8 / 8`）。
- `cache` 与成对 `real`：样本总数由磁盘文件数决定。
  - **未显式传** `--n_train / --n_val / --n_test`：从同一个随机排列（由 `--seed` 决定）按 **80% / 10% / 10%** 切分（向上/四舍五入保证 val/test 各至少 1 个）。
  - **显式传了 `--n_train`**：取 `n_train` 个训练样本，未显式给的 `--n_val` / `--n_test` 默认各取全集的 10%（三者互不重叠；剩余未分配的样本不使用）。
  - **外部独立目录**：可同时给 `--val_dir`（及 `--val_target_dir`）和/或 `--test_dir`（及 `--test_target_dir`）。
    两个都给时三者完全独立；只给 `test_dir` 时从 `data_dir` 留出 10% 做验证集；只给 `val_dir` 时从 `data_dir` 留出 10% 做测试集。
    使用外部独立目录时 `meta['split_indices']` 为 `None`，测试时由 `test.py` 从 checkpoint 的 `args` 自动沿用这些目录。
  - 自动切分（或 `saved_sp` 复现）时，`split_indices` 存入 `checkpoint['meta']['split_indices']` 与 `<out_root>/logs/shack_split.json`。
    `test.py` 默认直接复用该 `split_indices` 在 `data_dir` 上重建完全相同的测试集（除非显式传入不同的 `--seed` 或 `--test_dir` 覆盖）。

**真实帧的 `img_scale`（输入缩放）**：

- 默认 `--img_scale auto`：按图像原生位深自动除以 `255`（8-bit）或 `65535`（16-bit），并裁剪到 `[0,1]`；
- 也可显式传 `--img_scale 4095`（例如 12-bit 相机满阱 4095）或 `--img_scale 65535` 固定值；传 `0` 表示不缩放（调试用）。
- 目标参考图缩放 `target_scale` 默认也是 `auto`（在 Python API `ShackPairedRealDataset` 中可调；命令行默认与输入同样自动按位深处理）。
- **shack 从不做整幅光斑质心归中**（`--no_center` 只影响 `hartmann` 任务），从而完整保留波前倾斜信息。

---

### 5. 训练

#### 5.1 在线仿真训练 / 测试

```bash
# 冒烟测试（16/8/8 样本、2 epoch，验证全链路）
python train_pretrain.py --task shack --data sim --quick --num_workers 0

# 正式训练（默认结构 base_ch=32, dim=128, depth=6, heads=4）
python train_pretrain.py --task shack --data sim \
    --n_train 20000 --n_val 1000 --n_test 1000 \
    --batch_size 16 --epochs 50 --lr 1e-3 --num_workers 4

# 测试（默认自动复用 ckpt 内保存的模型结构与仿真参数）
python test.py --task shack --data sim --weights weights/shack_best.pth
```

#### 5.2 先生成落盘缓存再训练（多 epoch 推荐）

在线仿真单样本约零点几秒（CPU 与 `pad=2.5` 传播网格有关），训练几十个 epoch 时先落盘缓存更省时省 CPU。
缓存 `input` 存为 `uint16`（`/65535` 还原）、`target` 存为 `float16`，并附带 `aux.npz`（`flux/missing/centroid/cog_input/slope`）、
`meta.json`（含逐样本湍流/缺失统计与 `cog_gain` 标定值）。

```bash
# 生成 20000 帧缓存（约 5.2 GB 磁盘：input uint16 2.62 GB + target float16 2.62 GB，memmap 读取不占内存）
python -m datasets.shack --cache_dir data/shack_20k --n 20000 --seed 0

# 自定义仿真参数（--set key=value 可重复，值为 JSON，如元组/数组写 '[0.8,1.6]'）
python -m datasets.shack --cache_dir data/shack_hard --n 20000 --seed 1 \
    --set d_over_r0='[0.8,1.6]' --set dropout_prob=0.05

# 训练 / 测试（不指定 --n_train 时自动 80/10/10 切分；也可 --n_train 16000）
python train_pretrain.py --task shack --data cache --data_dir data/shack_20k \
    --batch_size 16 --epochs 50 --lr 1e-3

python test.py --task shack --data cache --data_dir data/shack_20k \
    --weights weights/shack_best.pth
```

> `train_pretrain.py` 也支持 `--sim_set key=value`（可重复）直接覆盖在线仿真的 `ShackSimConfig` 字段，例如
> `--sim_set d_over_r0='[0.8,1.6]' --sim_set flux_jitter='[0.8,1.0]'`。
> 当 `data=cache` 时模型几何与标定增益自动读取缓存 `meta.json` 中的仿真配置，与缓存严格一致。

#### 5.3 真实数据微调（`--data real --target_dir --init_weights`）

当你有一批**成对的真实含噪图和参考图**（参考图可由多帧长时间平均、自适应光学闭环后的参考曝光或高信噪比重构获得，
文件名主干与原始图一致）时，可在仿真预训练权重上微调：

```bash
python train_transfer.py --task shack --data real \
    --data_dir data/real_raw --target_dir data/real_clean_ref \
    --pretrain_weights weights/shack_best.pth \
    --lr 2e-4 --epochs 20 --batch_size 8 --l2sp 1.0 --out_root runs/shack_finetune

python test.py --task shack --weights runs/shack_finetune/weights/shack_ft_best.pth
```

- `--pretrain_weights`（也可写 `--init_weights`）会自动继承预训练 checkpoint 的网络结构与默认数据参数，
  无需手动重复 `--dim/--depth` 等；通用微调支持 `--l2sp`（默认 0 关闭）相对预训练权重做参数锚定。
  输出权重名为 `weights/<model_name>_ft_best.pth`，训练曲线与测试摘要带 `_ft` 后缀，避免覆盖同目录预训练权重。
  （若希望微调后仍输出标准 `weights/shack_best.pth` 文件名，也可使用 `train_pretrain.py --init_weights ...` 走预训练入口。）
- 默认选优指标是验证集**质心 RMSE**（`--select_metric cent_rmse`，单位 px，越小越好）；也可设为 `loss` 或 `psnr`（psnr 会自动转为越大越优）。
  其余任务默认选优指标仍为 `loss`（用 `--select_metric` 可覆盖）。
- 训练产物（默认 `--out_root .`，即当前目录；`weights`/`logs`/`results` 在其下）：
  - `weights/shack_best.pth`：验证最优权重，包含 `state_dict`、`model_name`、`model_config`、`select_metric`、`best_value`、`args`、`meta`；
  - `logs/shack_history.csv`：逐 epoch 训练/验证损失与指标曲线数据；`logs/shack_split.json`：自动切分下标（若有）；
  - `results/shack_curves.png`、`results/shack_test_metrics.json`（训练结束自动用最优权重在测试集评估的结果）。

---

### 6. 评估口径与输出文件

`python test.py --task shack --weights weights/shack_best.pth`（数据参数缺省自动沿用 checkpoint 中保存的 `data`、`data_dir`、`target_dir`、
`sim_set`、几何参数与 `split_indices`；命令行显式参数优先）。

推理预热后统计延迟：对每个 batch 的前向计算计时（CUDA 下前后均调用 `torch.cuda.synchronize()`）再除以 batch size 均摊到单样本（`--batch_size` 默认沿用训练配置），不含 CPU 数据读取与写盘时间。
恢复图会乘掩膜确保光瞳外为 0。

#### 有真值时输出的指标（`results/shack_test_summary.txt`、`shack_metrics.json`、`shack_samples.csv`）

| 指标 | 口径 |
|---|---|
| PSNR / 子孔径内 PSNR（dB） | 满量程 `1.0`（`MSE`  capped 使 PSNR 上限 120 dB），全图（含背景）/ 仅 148 个有效格内部像素；同时列出输入原图与恢复图 |
| SSIM | 经典逐帧二维结构相似度（7×7 均值窗口，`C1=(0.01·L)², C2=(0.03·L)²`，`L=1.0`）在全图范围内求均值（实现见 `metrics/shack.py` 的 `ssim_2d`） |
| 光斑质心 RMSE（px） | 恢复图与参考目标图各自做格内强度质心（COG）的二维欧氏距离 RMSE，分**全部有效 / 缺失 / 未缺失**子孔径统计；同时列出**输入图直接 COG**（扣背景后）的 RMSE 基线及降幅。缺失子集为空时报告显示 `N/A(0格)`，JSON 中为 `null` |
| 格间光通量 CV / 光通量相对误差 | 各有效格总光通量的 `std/mean`（目标图严格相等，CV≈0）与 `mean_j(|F_j - F_ref|/F_ref)` 类相对误差；对比输入与恢复结果 |
| 波前残差 RMS（λ）——主口径 | 把格内 COG 位移乘以 `slope_per_px` 换成斜率（单位 `rad / 归一化光瞳半径`），用 `ZernikeSlopeBasis` 最小二乘投影重建波前（Noll 前若干阶，**剔除 piston `mode_n==0`**），比较「恢复图 COG 斜率 vs 目标参考图 COG 斜率」的非 piston 残差 RMS（单位 λ）。列出 `wave_zero`（不校正/零波前基线）、`wave_cog_in`（输入图直接 COG 基线）、`wave_res`（网络恢复）及相对两者的降低百分比 |
| 波前残差 RMS（λ）——物理真值附项（`wave_phys_*`） | 相对仿真记录的真实相位梯度标签 `slope` 的同一 Zernike 最小二乘重建残差。它比主口径略大，是因为 16×16 离散目标图在有限窗口内截断了衍射/散射光斑尾部，使目标参考 COG 斜率本身相对物理相位梯度带有约 `0.02 λ` 量级的系统底噪。因此**主口径衡量「恢复到干净参考图的程度」，`wave_phys_*` 衡量「距离物理相位真值的绝对差距」**，两者均给出 |

> **为什么要同时给 `wave_res` 和 `wave_phys_res`**：目标参考图本身也是物理衍射成像生成的离散图（不是理想 δ 函数光斑），
> 它的格内 COG 与无限窗口相位导数之间存在固有的窗口截断偏差。用目标图 COG 作基准时，若网络完美输出 `target`，
> 主口径 `wave_res` 严格为 `0`，不存在「完美输出仍有残差」的假象；而 `wave_phys_res` 则直观展示该窗口效应带来的物理底噪。

其他输出文件：

- `results/shack_scatter.png`：恢复 COG 位移 `dx`/`dy` 相对目标 COG 位移的散点图（区分缺失格与未缺失格）；
- `results/shack_rmse_per_subap.png`：按子孔径索引统计的 RMSE 分布；
- `results/shack_wavefront_rms.png`：不校正 / 输入直接 COG / 网络恢复三种波前残差对比柱状图；
- 另同步输出与 6.4 节共用的统计分析图：`shack_metric_distributions.png`、`shack_residual_maps.png`、`shack_slope_scatter_error.png`、`shack_slope_quiver.png`、`shack_wavefront_maps.png`、`shack_zernike_modes.png`；
- `results/shack_samples_plots/sample_{i}.png`：前 `--num_visualize`（默认 10）帧的 2×3 图
  （输入 / 目标 / 恢复 / 残差热力图 / 目标与恢复位移矢量 quiver 对比（圈出缺失格）/ 逐格光通量拉平曲线）；
- `results/shack_pred.npz`（压缩格式）：逐像素 `pred` / `true` / `input` 及 `missing / cog_input / centroid / slope`。
  默认 `--save_preds auto` 只在测试样本数 ≤256 时保存；大测试集可加 `--save_preds always` 强制保存或 `--save_preds never` 跳过。
  可用 `--sim_set key=value`（在 `test.py` 中叠加于训练时的 `--sim_set` 之上）测试更强湍流、更强噪声下的泛化能力。

#### 真实无标签数据（`--data real` 且无 `target_dir`）

```bash
python test.py --task shack --data real --data_dir path/to/raw \
    --weights weights/shack_best.pth --img_scale auto --out_root results_real
```

无真值时不计算 RMSE，改为输出无监督一致性指标与恢复图：

- 输出到终端并写入 `results/shack_real_summary.txt`：输入/输出格间光通量 CV（衡量光强闪烁是否被拉平）、
  低光通量格占比（`<0.25 × 全图中位格通量`，兼顾串扰抬底）及其**补全成功率**（输出恢复到输出中位格通量一半以上）、
  光斑位移 RMS（输入/输出）、输入背景 MAD σ、光瞳外无效格输出最大值（`use_cell_mask=True` 时为 0）与推理延迟；
- `results/shack_real_stats.csv`：逐帧无监督统计与单帧延迟；
- `results/shack_restored/<原文件名主干>_restored.npy`：`float32` 恢复图（`[H, W]`，`[0,1]` 量级，可直接用于自定义 COG 流程）和
  `<原文件名主干>_restored_u16.png`：16-bit PNG 可视化图；
- `results/shack_samples_plots/real_sample_{i}.png`：输入 / 恢复 / 差值三联图（前 `--num_visualize` 帧）；
  另由公共模块生成汇总两列大图 `results/shack_real_overview.png`。

#### 6.4 两个独立任务的分析脚本与公共可视化模块

**任务边界说明（重要）**：`hartmann` 与 `shack` 是两个物理定义不同的任务，分析和评估**相互独立、不做跨任务链路对比**：

| 任务 | 训练/测试 `--task` | 输入 | 网络与输出 | 标签 / 参考真值 |
|---|---|---|---|---|
| **PSF → 哈特曼子孔径斜率反演** | `hartmann` | 在焦 + 离焦 PSF 图像对（无强闪烁导致的子孔径光斑缺失） | `HartmannFFNet` → `2N` 个子孔径 `(sx, sy)` 斜率（展平 `[x0,y0,...]`） | 无噪声、无强闪烁的理想相位梯度斜率（仿真相位梯度 / 实测 `HSSlop*.txt`），以及仿真真值 Zernike 系数 `coefs` |
| **含噪/强闪烁哈特曼图像复原** | `shack` | 含噪声、强闪烁、部分子孔径暗格/缺失的哈特曼整幅图 | `ShackRestoreNet` → 复原后的干净完整哈特曼整幅图 | 干净完整目标图（`target`），COG 斜率与波前指标均相对目标参考图 COG 计算 |

因此不提供跨任务联合对比（原历史 `analyze_shack.py --psf_weights` 已废弃），两个任务各有独立的分析子命令，同时共享底层代码与图件库：

| 模块 / 脚本 | 定位与共享内容 |
|---|---|
| `common/`（`checkpoint.py` / `runtime.py`，公共模块） | 训练与分析共用的工程辅助：统一 `load_checkpoint` / `load_model_from_checkpoint`（读权重并按 `model_config` 精确重建模型，合并原先 3 处重复实现）、`infer_batches`（批量推理）、`parse_kv_overrides` / `parse_img_scale` / `parse_shack_sim_overrides`、`pick_representatives`、`save_json`（严格 JSON，NaN→null） |
| `models/hartmann_geometry.py`、`metrics/wavefront.py` | **公共几何与打分尺**：子孔径井字坐标 `build_circular_subap_coords` / 像素布局；`ZernikeSlopeBasis`（`coefs_from_slopes` / `wavefront_map`）、`slope_metrics`、`per_subaperture_slope_error`、`wavefront_errors_from_slopes`（只把**同一任务内部**的一组候选斜率投影到同一 Zernike 尺并与本任务参考比较） |
| `metrics/shack.py` | **Shack 复原任务专属指标**：`ShackGeometry`（格内 COG 与 `slope_per_px` 标定增益）、PSNR/SSIM/质心 RMSE/光通量 CV/`shack_unlabeled_stats` |
| `metrics/viz.py`（全部绘图唯一实现） | 分四层组织：① 公共基础原语（字体自适应、英寸绝对排版、散点、柱状、`plot_metric_boxstrip_grid` 箱线+散点分布图）；② 公共斜率/Zernike 分析图件（`plot_slope_scatter_error` 五联误差图、`plot_slope_quiver_panels`、`plot_wavefront_phase_and_residual`、`plot_zernike_modal_analysis`）；③ **Shack 专属图件**（`plot_shack_full_comparison`、`plot_shack_local_zoom`、`plot_shack_residual_maps`、`shack_statistical_figures`）；④ **PSF→斜率专属图件**（`plot_hartmann_psf_showcase`、`hartmann_statistical_figures`）。自动检测中文字体（无中文环境自动回退英文），复杂多面板采用英寸绝对定位与自动防溢出标题，避免重叠/裁切 |
| `test.py` | 测试集批量指标评估入口，调用上述 `plot_*_test_suite`；**与两个分析子命令产出同一套统计分析图**（同时保留原有兼容文件名），不再手写绘图代码 |
| `analyze.py shack`（`analysis/shack.py`） | **只分析 Shack 图像去噪补全任务**：全幅三列/两列展示大图、缺失局部放大图，以及本任务内部的指标分布、误差抑制热力图、COG 斜率五联分析、Zernike 波前拟合与模态误差图。支持真实无标签帧与成对真实帧（`--target_dir`） |
| `analyze.py hartmann`（`analysis/hartmann.py`） | **只分析 PSF→斜率任务**：不 import Shack 模型/仿真/`ShackGeometry`，输出 PSF 对+斜率矢量展示大图、斜率五联误差图、斜率矢量叠加图、由预测斜率拟合的 2D 波前相位与残差、Zernike 模态误差与测试指标分布图 |

##### A. Shack 去噪补全独立分析（`analyze.py shack`）

```bash
# 1) 仿真有真值：全幅对比 + 局部放大 + 整套统计分析图
python analyze.py shack --weights weights/shack_best.pth --out_dir analysis_shack_out

# 2) 真实无标签帧（自动识别 8/16-bit 位深缩放，自动切「补全前 / 补全后」两列）
python analyze.py shack --weights weights/shack_best.pth \
    --data real --data_dir path/to/raw_frames --img_scale auto --out_dir analysis_shack_real

# 3) 成对真实数据（按文件名排序一一对应；--weights 与 --shack_weights 等价）
python analyze.py shack --weights weights/shack_best.pth \
    --data real --data_dir raw_dir --target_dir clean_dir --out_dir analysis_shack_paired

# 4) 测试更强湍流/缺失泛化：--sim_set 覆盖 ShackSimConfig 参数
python analyze.py shack --weights weights/shack_best.pth \
    --sim_set dropout_prob=0.08 --num_pool 60 --out_dir analysis_shack_hard
```

输出文件（均在 `--out_dir` 下）：

- **有真值（sim / 带 `--target_dir` 的 real）**：
  - `shack_overview.png`：代表帧（按典型缺失 / 高缺失 / 质心改善最大自动挑选互不重复样本）全幅三列对比大图；
  - `shack_local_zoom_0..k.png`：缺失区域局部放大 + 光强剖面曲线 + 特写 + 子孔径光通量柱状图；
  - `shack_metric_distributions.png`：补全前后 PSNR、SSIM、全体/缺失格质心 RMSE、光通量 CV、本任务 COG 波前残差共 6 组箱线+散点分布；
  - `shack_residual_maps.png`：代表帧原图/复原/目标与补全前后残差五列对比（残差共享同一色标）；
  - `shack_slope_scatter_error.png`：复原图 COG 斜率相对目标 COG 斜率的五联误差分析（sx/sy 散点、残差高斯拟合、光瞳格误差热力图、误差-半径关系、误差 CDF，红点标原缺失格）；
  - `shack_slope_quiver.png`：代表帧目标 COG / 输入直接 COG / 复原后 COG 斜率矢量场（橙圈标原缺失格位置）；
  - `shack_wavefront_maps.png`、`shack_zernike_modes.png`：**本任务内部** COG 斜率的 Zernike 波前拟合与模态误差（参考为干净目标图 COG 拟合系数，不含 PSF 模型）；
  - `shack_analysis_summary.json`：汇总指标与代表帧信息。
- **真实无标签（`--data real` 且无 `--target_dir`）**：输出两列 `shack_overview.png`、无标签版 `shack_local_zoom_*.png`、无监督指标分布 `shack_metric_distributions.png`（光通量 CV、位移 RMS、低光通量格占比与补全成功率）、原始/复原 COG 矢量对比 `shack_slope_quiver.png` 与汇总 JSON；不计算 RMSE。

##### B. PSF→斜率独立分析（`analyze.py hartmann`）

```bash
# 1) 仿真独立测试样本（自动按 ckpt model_config 恢复网络结构，默认 seed=2026 与训练错开）
python analyze.py hartmann --weights weights/hartmann_best.pth --out_dir analysis_hartmann_out

# 2) 实测 PSF 目录（IFimg* / DFimg* / HSSlop*.txt）
python analyze.py hartmann --weights weights/hartmann_best.pth \
    --data real --data_dir path/to/psf_data --img_scale 255 --out_dir analysis_hartmann_real

# 3) 更强入射湍流或更大 PSF 噪声下的鲁棒性图件（无需重训）
python analyze.py hartmann --weights weights/hartmann_best.pth \
    --wavefront 0.8 --noise 0.01 --num_pool 80 --out_dir analysis_hartmann_strong
```

输出文件（均在 `--out_dir` 下）：

- `hartmann_psf_showcase.png`：自动挑选典型 / 最好 / 最难代表帧，每行展示「在焦 PSF | 离焦 PSF（γ=0.65 拉伸凸显衍射结构）| 真值（蓝）vs 预测（红）矢量叠加 | 残差矢量（独立放大）」，行顶横幅标注 relRMSE、cos 与本任务 Zernike 波前残差；
- `hartmann_slope_scatter_error.png`：预测斜率相对标签斜率的五联误差分析（sx/sy 散点、残差高斯拟合、光瞳各格误差热力图、误差随半径 r 分布、误差 CDF）；
- `hartmann_slope_quiver.png`：代表帧标签真值 / 预测 / 叠加对照的斜率矢量场；
- `hartmann_wavefront_maps.png`：由预测斜率经 `ZernikeSlopeBasis` 拟合的 2D 波前相位与相对本任务真值的残差（仿真用 `coefs` 真值系数；实测无 `coefs` 时用标签斜率拟合系数作参考并在 JSON 中注明）；
- `hartmann_zernike_modes.png`：非 piston 逐模态 RMSE（不校正零斜率基线 vs 网络预测）与径向阶（tilt/低/中/高/总）分解；
- `hartmann_metric_distributions.png`：逐样本 relRMSE、cos 相似度分布与不校正/预测波前残差 RMS 分布（箱线 + 散点 + P50/P90 标注）；
- `hartmann_analysis_summary.json`：全局与逐样本汇总指标、测试配置与图件清单。

> `test.py --task hartmann` 与 `test.py --task shack` 在跑完测试集指标后，也会把上述对应的统计分析图一并写入 `results/`（并保留原有 `hartmann_scatter.png`、`shack_scatter.png`、`*_samples_plots/sample_{i}.png` 等兼容文件名）。`test.py` 仍保留用于标准测试集切分复现、批量延迟测试与 CSV 落盘；展示级代表帧挑选与美观大图用上述两个分析脚本即可。

---

### 7. 真实数据对接：标定 → 仿真匹配 → 微调 / 推理

当只有真实原始帧、没有成对干净参考图时，推荐流程是**「先标定噪声参数 → 生成贴近实测的仿真缓存训练 → 真实帧推理验证 → 若域差偏大再做少量成对微调」**。

#### 7.1 真实数据噪声与尺度标定

```bash
python -m datasets.shack --calibrate_dir path/to/raw_frames \
    --full_well 65535 --cell_px 16 --num_subap 148 \
    --calibrate_out results/shack_calib.json
```

`calibrate_real_shack` 从最多前 200 帧（`max_frames` 可在 Python API 调整）估计：

| 输出字段 | 含义 |
|---|---|
| `native_scale_median` / `assumed_full_well` | 按文件位深推断的原生满量程（255 或 65535）/ 标定采用的满阱读数（`--full_well` 可覆盖，如 12-bit 相机设 `4095`） |
| `suggested_img_scale` | 建议的训练/推理 `img_scale`（等于 `assumed_full_well`） |
| `background_mean_raw` / `background_mad_sigma_raw` | 光瞳外边缘区域（`r > 1.08·R_pupil`）的中位背景与 `1.4826·MAD` 空间噪声（原始读数单位） |
| `temporal_read_sigma_raw` | 相邻帧差分在光瞳外的方差/2 开根号得到的时域噪声（要求帧间光斑基本不动；与空间噪声接近说明帧间漂移小） |
| `saturated_frac_mean` | 达到 `0.995·full_well` 的像素比例（评估满阱饱和） |
| `spot_fwhm_px_est` | 亮格内主瓣半高全宽中位数（像素） |
| `suggested_shack_sim_config` | 可直接传给 `ShackSimConfig(**...)` 的建议参数 dict：`background_e`、`read_noise_e`（换算到 `full_well_e=65535` 等效光电子尺度）、`peak_e`、`full_well_e=65535` 及反解出的合法 `spot_fwhm_px` |

注意：

- 仿真中的 `background_e` / `read_noise_e` / `peak_e` 单位是「光电子数」，其数值对应 `input_norm = electrons / full_well_e`。
  标定函数把实测归一化背景/噪声乘以 `65535` 写入建议配置（令 `full_well_e=65535.0`），因此在相同归一化下背景与噪声量级与实测一致；
  若你的相机增益明确（每电子对应多少 ADU），可在 Python 中自行换算后修改 `peak_e` / `full_well_e`。
- `suggested["spot_fwhm_px"]` 是**焦平面 FFT 采样倍率参数**而非直接的像素 FWHM：标定函数会枚举满足奇偶约束的合法 `M`，
  用与实测完全相同的 `_estimate_spot_fwhm` 口径仿真测宽，选出仿真宽度最接近 `spot_fwhm_px_est` 的合法 `spot_fwhm_px`，
  保证结果一定能通过 `ShackSimConfig` 校验。
- 串扰会把低光通量格的底部抬高，所以低光通量判定不能只看绝对亮度阈值，`spot_fwhm_px_est` 与 `saturated_frac_mean` 需结合直方图人工核对。

#### 7.2 把标定参数用于仿真训练

把 `shack_calib.json` 中 `suggested_shack_sim_config` 的键值通过 `--set` 传给缓存生成器（或在线仿真 `--sim_set`）：

```bash
python -m datasets.shack --cache_dir data/shack_calib_sim --n 20000 --seed 0 \
    --set background_e=<建议值> --set read_noise_e='[下限,上限]' --set spot_fwhm_px=<建议值>

python train_pretrain.py --task shack --data cache --data_dir data/shack_calib_sim --epochs 50

# 无标签真实帧测试域差
python test.py --task shack --data real --data_dir path/to/raw_frames \
    --weights weights/shack_best.pth --img_scale auto
```

如果有少量成对数据，再用 5.3 节的 `--data real --target_dir --init_weights` 做域适应微调，通常效果最好。

> **真实成对微调中 `slope` 标签的说明**：`ShackPairedRealDataset` 的 `slope` 由目标图格内 COG 乘以 `slope_per_px` 近似得到
> （单位同为 `rad / 归一化光瞳半径`），主评估指标 `wave_res` 也是直接与目标图 COG 斜率比较，因此不依赖物理相位屏；
> 损失函数本身只使用像素图 `input`、`target` 和 `missing`（`missing` 按格内光通量比 `< missing_thresh` 判定），真实成对微调链路完全闭合。

---

### 8. 部署（ONNX / TensorRT / C++）

详细参数与排错见 [`deploy/README.md`](deploy/README.md)。

```bash
# 1) 导出 ONNX + 构建 TensorRT engine + 数值校验（在目标 Quadro RTX 4000 / TensorRT 8.6.1 机器上运行）
python deploy/build_engine.py --weights weights/shack_best.pth \
    --model shack --out weights/shack.engine --fp16 --verify
#    输出：weights/shack.onnx、weights/shack.engine、weights/shack.config.json（预处理 sidecar）

# 2) 编译 C++ 动态库与测试程序
cd deploy
cmake -B build -DTENSORRT_ROOT=<TensorRT 8.6.1 目录> -DCUDA_ROOT=<CUDA 目录>
cmake --build build --config Release

# 3) 运行 C++ 验证（支持 8-bit BMP、8/16-bit PGM P5、uint8/uint16 .raw）
build/bin/shack_tst weights/shack.engine sample.pgm 0 50     # 第 3 个参数 0=自动缩放（u8/255、u16/65535），第 4 个参数为计时迭代次数
```

嵌入自有 C++ / C# / LabVIEW / Python `ctypes` 程序时调用纯 C 接口（`model_api.h`）：

```c
void* h = Model_Init("weights/shack.engine");          // 自动识别为 kind=1 图像模型
if (Model_GetModelKind(h) != 1) { /* 类型不对 */ }
int C, H, W;
Model_GetInputInfo(h, &C, &H, &W);                     // C=1
int n = Model_GetOutputSize(h);                        // H*W
std::vector<float> out(n);
// 8-bit 输入：最后一个参数传 0 自动用 255（或显式 255.0f）；16-bit 输入用 Model_InferShackU16（默认 65535）
int ret = Model_InferShackU8(h, img_u8_ptr, out.data(), n, 0.0f);
// ret == n 成功；ret == -3 缓冲不足（未写入）；ret == -4 模型类型不符；ret == -5 推理失败
Model_Release(h);
```

- 原有斜率接口 `Model_Init / Model_GetInputInfo / Model_GetOutputSize / Model_Infer / Model_Release` 签名完全不变；
  唯一行为收紧是 `out_max_len` 不足时 `Model_Infer` 现在返回 `-3` 而不静默截断，并新增类型保护（斜率句柄才能调 `Model_Infer`）。
- **C++ 端 Shack 图像绝不做质心归中**（`centroid_shift` 只在 `kSlopes` 分支使用），只做 `raw / img_scale` 与 `[0,1]` 裁剪。
- 同一模型句柄内部有 `std::mutex` 保护，可多线程并发调用 `Model_InferShackU8/U16`；`enqueueV2` 的 bindings 数组按
  `getNbBindings()` 分配，兼容非 `0/1` 顺序的 binding 索引。

---

### 9. 进度与已验证结果

| 模块 | 状态 |
|---|---|
| 子孔径像素晶格几何与 `subap_cell_slices` 索引对齐 | ✅ 已完成 |
| 强闪烁仿真（BPM + 噪声 + 缺失 + 相位真值斜率；修复 `half_bin` 零点偏移与死格相位 bug） | ✅ 已完成 |
| 数据集封装（在线仿真 / v2 memmap 缓存 / 8/16-bit 真实帧 / 成对真实微调 / 噪声标定） | ✅ 已完成 |
| 网络 `ShackRestoreNet`（固定格掩膜、残差跳连、TensorRT 友好算子） | ✅ 已完成 |
| 损失 `ShackRestoreLoss`（全/半分辨率像素 Charbonnier + 光通量 + 可微质心 + 缺失加权） | ✅ 已完成 |
| 训练 `train_pretrain.py --task shack` / 微调 `train_transfer.py --task shack`（选优 `cent_rmse`、best ckpt 测试、结构保存、`split_indices` 复现、断点微调） | ✅ 已完成 |
| 评估 `metrics/shack.py` + `test.py`（含无标签推理统计与全套图表） | ✅ 已完成 |
| TensorRT 部署（`build_engine.py --model shack`、C 图像 API、`shack_tst`、CMake、sidecar） | ✅ 已完成（代码与桩测试验证） |
| 真实数据对接（8/16-bit 无标签推理已跑通；噪声标定接口已实现；成对微调链路已冒烟验证） | ✅ 代码已完成（真实相机效果待实测数据验证） |
| 收敛训练验证 | ✅ 已完成 CPU 20 epoch 收敛验证（0.505 M 模型，测试质心 RMSE 0.261 px、缺失格 0.531 px、波前残差 0.0514 λ）；更大规模正式训练与 TensorRT `trtexec` / GPU 实测需在目标 GPU 机器执行 |

#### 已完成的 CPU 收敛训练验证（小规模模型 + 落盘仿真缓存）

沙箱无 GPU（5 核 CPU），为了验证整条训练/选优/测试链路确实能收敛且显著优于基线，用轻量配置
`base_ch=16, dim=64, depth=3, heads=4`（**0.505 M** 参数）在 `1040` 帧落盘缓存上训练了 **20 epoch**：

- 数据切分：训练 `800` / 验证 `120` / 测试 `120`（同一随机排列切片、**零重叠**，下标存于 `logs/shack_split.json` 与 ckpt `meta`）；
- 超参：`--batch_size 16 --lr 1e-3 --epochs 20`，默认损失权重，`--select_metric cent_rmse`（默认）；
- 收敛曲线：验证集质心 RMSE 第 1 epoch `0.4290 px` → 第 20 epoch **最优 `0.2629 px`**；验证 PSNR 达 **38.31 dB**，SSIM 达 **0.9688**；
  训练结束后自动加载 best ckpt（而非最后一轮）在 120 帧测试集上评估；
- **120 帧独立测试集实测结果**（`test.py` 自动复现训练时的测试切分）：

| 指标 | 输入原图 / 直接 COG | 网络恢复后 | 变化 |
|---|---:|---:|---|
| PSNR（满量程 1.0，全图） | 29.37 dB | **38.27 dB** | **+8.90 dB** |
| PSNR（子孔径内） | 27.13 dB | **35.89 dB** | +8.76 dB |
| SSIM | 0.7387 | **0.9687** | +0.230 |
| 全部子孔径质心 RMSE（px） | 0.6587 | **0.2610** | **降低 60.4%** |
| 缺失子孔径质心 RMSE（px） | 3.4696 | **0.5311** | **降低 84.7%** |
| 未缺失子孔径质心 RMSE（px） | 0.3057 | **0.2439** | 降低 20.2%（未受损格也未退化） |
| 格间光通量 CV（std/mean） | 0.5306 | **0.0118** | 闪烁/缺失基本拉平 |
| 光通量相对误差 | 0.4413 | **0.0245** | 降低 94.4% |
| 波前残差 RMS（相对目标 COG 斜率，λ） | 不校正 `0.2726` / 输入 COG `0.1243` | **0.0514 λ** | 较输入 COG **降低 58.6%**，较不校正降低 **81.1%** |
| 波前残差 RMS（相对物理相位斜率真值，λ） | 不校正 `0.2795` / 输入 COG `0.1298` | **0.0627 λ** | 接近目标参考图自身的 COG 截断底噪量级 |

> 说明：上述数字是在 **0.505 M 轻量模型、20 epoch、1040 帧默认湍流分布**下取得的代码级收敛验证结果。
> 正式使用建议在目标 GPU 上用默认大模型（2.352 M，`dim=128, depth=6`）、更大缓存（如 20k 帧）训练 50–100 epoch，
> 并用第 7 节的标定参数让仿真噪声/光斑宽度匹配实际相机。

#### 代码级验证记录（CPU 沙箱无 GPU / TensorRT 环境下已完成）

- **端到端 Python 冒烟**：`shack` 在线仿真训练/测试、memmap 缓存训练测试、成对真实数据（8-bit 输入 + 16-bit 目标混合）微调
  （`--init_weights` 结构继承）、成对数据外部 `val_dir/test_dir`（全给 / 只给 `test_dir` / 只给 `val_dir`）与 `test.py` 自动复现、
  8-bit 与 16-bit 真实 PNG 无标签推理、原有 `hartmann` quick 训练测试无回归、`test.py` 严格 JSON 与 0 缺失格 `N/A` 显示。
- **切分与序列化断言**：多组参数下 train/val/test 索引零重叠、非空；`split_indices` 跨 `train_pretrain.py` → `test.py` 复现一致；
  生成的 `.config.json` sidecar 与 checkpoint `model_config` 可完全复原模型。
- **ONNX 与 `build_engine.py`**：PyTorch 2.15 下传 `dynamo=False` 成功导出 `shack`（`[1,1,256,256]→[1,1,256,256]`）和
  `hartmann` ONNX，`onnx.checker` 通过，无 `Div/Log/Sqrt/If/Loop`；用模拟 `trtexec` 脚本对完整 `main()` 流程验证：
  正常构建 + `--verify` 通过（rc=0）、误差超限（rc=2）、输出解析失败（rc=3）且保留 `input.bin` 到有效目录、执行失败（非零退出），
  以及仅有 ONNX 时自动读取 shape 并构建 sidecar 均正确。
- **C++（用最小 TensorRT 8.6 / CUDA Runtime 桩库模拟 `enqueueV2` 数据通路）**：用项目真实 `deploy/CMakeLists.txt` 完整编译
  `libmodel_infer.so`、`api_tst`、`shack_tst`；通过 36,916 项 C++ 断言（含 8 线程 × 200 次并发压测无串扰、非 0/1 绑定索引顺序、
  U8 `/255`、U16 `/65535` 与 `*257` 等效换算、自定义 `4095` 缩放、`clip01`、**非居中验证**（边角亮斑位置不变）、
  `Model_Infer` 斜率居中逻辑与质心验证、`-1/-3/-4` 错误码及失败不污染输出缓冲、5 种非法 engine shape 拒绝加载），
  以及 `shack_tst` 对 8 种文件输入（bottom-up/top-down 非 4 倍数宽 BMP、带注释 PGM8、16-bit 大端 PGM65535、CRLF 头 PGM4095、
  RAW u8、RAW u16 LE、自定义缩放）的输出 `.f32` 与 16-bit `.pgm` 逐字节对拍。
  **尚未在真实 Quadro RTX 4000 + TensorRT 8.6.1 上执行 `trtexec` 构建与 GPU `enqueueV2`**，需在目标机上运行 `build_engine.py --fp16 --verify` 与 `shack_tst` 做最终实机确认。

---

### 10. 参数调整与原「待确认」项的处理说明

原方案中的 4 个待确认问题，代码均设计为**可配置且已给出默认值**，可按实际相机参数直接调整，不阻塞使用：

1. **真实传感器布局**（默认 148 子孔径、16 px/格、256² 图）：
   - 通过 `--num_subap / --cell_px / --image_size / --outer_radius` 配置（网络输入输出分辨率与格尺寸随之适配，
     `cell_px` 须为 8 的倍数）；训练与测试的格几何、掩膜、损失格索引、评估 `ShackGeometry` 全部由同一 `meta`/配置生成。
   - 若真实相机布局是倾斜的（非标准井字对齐）或像素格心与图像格心有偏移，**首先需在相机端把原始帧平移到标准晶格对齐**
     （注意这是对整帧坐标系的固定标定平移，不是逐帧质心归中！逐帧归中会抹掉波前整体 tilt），否则固定格注意力与 COG 口径会错位。
   - 位深 8/16-bit 已原生支持，12-bit 放 16-bit 容器时用 `--img_scale 4095`（C++ 传 `img_scale=4095.0`）。
2. **缺失比例**：默认每帧平均约 5 个、全样本约 0–16 / 148。可通过 `--sim_set dropout_prob=...`、
   `--sim_set missing_thresh=...`、`--sim_set d_over_r0='[...]'` 覆盖；`--missing_boost` 控制损失对缺失格的加权倍数（默认 1.0，即缺失格 2 倍权重）。
3. **目标图曝光抖动 `flux_jitter`**：默认 `(0.6, 1.0)`，**输入与目标同乘同一个曝光系数**，模拟相机曝光/光源整体起伏。
   因此光通量损失用的是「目标图自身的光通量」作分母，网络只需恢复相对均匀性，不会因全局曝光浮动被罚。
   若希望训练目标固定为标称亮度 `1.0`（便于下游直接按固定阈值判读像素），生成缓存/训练时加
   `--set flux_jitter='[1.0,1.0]'`（或 `--sim_set flux_jitter='[1.0,1.0]'`）即可；推理时网络输出会自动适配输入整体曝光水平。
4. **落盘规模**：2 万帧 `256×256` 缓存约 **5.24 GB**（`uint16` 输入 2.62 GB + `float16` 目标 2.62 GB，`aux.npz` 与 `meta.json` 仅数十 MB），
   读取使用 numpy `mmap_mode='r'`，**不会把 5 GB 一次性加载进内存**；磁盘紧张时可减小 `--n` 分多个目录生成（用 `--data_dir` / `--val_dir` 指定），
   或调小 `--image_size`（如 `128`、配合 `cell_px=8`，需同步调 `--num_subap` 与 `--outer_radius`）。
