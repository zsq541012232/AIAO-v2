#include "tensorrt_infer.h"
#include "sidecar_config.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>

// ===========================================================================
// 预处理约定 —— 必须与训练侧 datasets/hartmann.py 保持一致（仅 kSlopes 模型）
//
//   训练侧：x = raw / img_scale            （默认 img_scale = 255）
//   部署侧：x = raw / NORMALIZE_DIVISOR    （默认 255）
//
//   质心归中（NORMALIZE_CENTER，两通道独立）只适用于光斑位置不固定的 PSF 斜率模型。
//   Shack-Hartmann 子孔径阵列（kShackImage）晶格位置固定，推理时严禁质心归中！
// ===========================================================================
const float NORMALIZE_DIVISOR = 255.0f;   // 0 表示不缩放
const bool  NORMALIZE_CENTER  = true;     // false 表示不做质心归中
const float CENTER_THR_RATIO  = 0.05f;    // 归中阈值比例
// ===========================================================================

TensorRTInfer::TensorRTInfer() {}

TensorRTInfer::~TensorRTInfer() {
    // 先释放 TRT 对象，再释放 CUDA 显存与流
    if (context_) context_->destroy();
    if (engine_) engine_->destroy();
    if (runtime_) runtime_->destroy();
    if (d_input_) cudaFree(d_input_);
    if (d_output_) cudaFree(d_output_);
    if (stream_) cudaStreamDestroy(stream_);
}

namespace {
// 各维乘积（batch 固定为 1，含进来也不影响）
long long volume(const nvinfer1::Dims& d) {
    long long v = 1;
    for (int i = 0; i < d.nbDims; ++i) v *= d.d[i];
    return v;
}

// 阈值化强度加权质心 → 把光斑移到中心所需的位移 (dx, dy)。
// 与训练侧 datasets/hartmann.py 的 centroid_xy 逐式对应（仅 kSlopes 使用）。
void centroid_shift(const unsigned char* img, int h, int w, float thr_ratio,
                    float* dx, float* dy) {
    unsigned char vmax = 0;
    for (int i = 0; i < h * w; ++i) vmax = std::max(vmax, img[i]);
    const float thr = vmax * thr_ratio;
    double s = 0.0, sx = 0.0, sy = 0.0;
    for (int y = 0; y < h; ++y) {
        const unsigned char* row = img + y * w;
        double rs = 0.0, rx = 0.0;
        for (int x = 0; x < w; ++x) {
            const float v = row[x] - thr;
            if (v > 0.0f) { rs += v; rx += static_cast<double>(v) * x; }
        }
        s += rs;
        sx += rx;
        sy += rs * y;
    }
    // 全图低于阈值时视为已居中（与训练侧一致）
    const float cx = s > 1e-12 ? static_cast<float>(sx / s) : (w - 1) * 0.5f;
    const float cy = s > 1e-12 ? static_cast<float>(sy / s) : (h - 1) * 0.5f;
    *dx = (w - 1) * 0.5f - cx;
    *dy = (h - 1) * 0.5f - cy;
}
}  // namespace

bool TensorRTInfer::loadEngine(const std::string& engine_path) {
    std::lock_guard<std::mutex> lock(mtx_);

    // 若重复调用，先释放上次资源
    if (context_) { context_->destroy(); context_ = nullptr; }
    if (engine_) { engine_->destroy(); engine_ = nullptr; }
    if (runtime_) { runtime_->destroy(); runtime_ = nullptr; }
    if (d_input_) { cudaFree(d_input_); d_input_ = nullptr; }
    if (d_output_) { cudaFree(d_output_); d_output_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }

    // 1. 读 engine 文件
    std::ifstream file(engine_path, std::ios::binary);
    if (!file.is_open()) {
        printf("[TensorRT] cannot open engine: %s\n", engine_path.c_str());
        return false;
    }
    file.seekg(0, std::ios::end);
    const size_t size = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios::beg);
    if (size == 0) {
        printf("[TensorRT] empty engine file: %s\n", engine_path.c_str());
        return false;
    }
    std::vector<char> engine_data(size);
    file.read(engine_data.data(), static_cast<std::streamsize>(size));
    if (!file) {
        printf("[TensorRT] failed reading engine file: %s\n", engine_path.c_str());
        return false;
    }
    file.close();

    // 2. 反序列化
    runtime_ = nvinfer1::createInferRuntime(logger_);
    if (!runtime_) return false;
    engine_ = runtime_->deserializeCudaEngine(engine_data.data(), size);
    if (!engine_) {
        printf("[TensorRT] deserialize failed (engine 与当前 GPU / TRT 版本不匹配？)\n");
        return false;
    }
    context_ = engine_->createExecutionContext();
    if (!context_) return false;

    // 3. 定位 input / output 两个 binding
    nb_bindings_ = engine_->getNbBindings();
    input_idx_ = engine_->getBindingIndex("input");
    output_idx_ = engine_->getBindingIndex("output");
    if (input_idx_ < 0 || output_idx_ < 0 || input_idx_ >= nb_bindings_ ||
        output_idx_ >= nb_bindings_ || input_idx_ == output_idx_) {
        printf("[TensorRT] binding name not found! engine 需含 input / output 两个不同张量\n");
        return false;
    }
    if (!engine_->bindingIsInput(input_idx_) || engine_->bindingIsInput(output_idx_)) {
        printf("[TensorRT] binding 方向错误：input 必须为输入、output 必须为输出\n");
        return false;
    }
    input_name_ = "input";
    output_name_ = "output";
    const nvinfer1::Dims input_dims = engine_->getBindingDimensions(input_idx_);
    const nvinfer1::Dims output_dims = engine_->getBindingDimensions(output_idx_);

    // 重置预处理参数为默认（重复 loadEngine 时不残留上一次配置），随后读取 sidecar 覆盖
    slope_divisor_ = NORMALIZE_DIVISOR;
    slope_center_ = NORMALIZE_CENTER;
    slope_center_thr_ = CENTER_THR_RATIO;
    shack_u8_scale_ = 255.0f;
    shack_u16_scale_ = 65535.0f;

    // 4. 按形状识别模型类型并严格校验（拒绝动态 shape 的 -1 维、batch!=1、通道不符等）
    bool is_slopes = false, is_shack = false;
    if (input_dims.nbDims == 4 && output_dims.nbDims == 2) {
        is_slopes = (input_dims.d[0] == 1 && input_dims.d[1] == 2 &&
                     input_dims.d[2] > 0 && input_dims.d[3] > 0 &&
                     output_dims.d[0] == 1 && output_dims.d[1] > 0);
    } else if (input_dims.nbDims == 4 && output_dims.nbDims == 4) {
        is_shack = (input_dims.d[0] == 1 && input_dims.d[1] == 1 &&
                    input_dims.d[2] > 0 && input_dims.d[3] > 0 &&
                    output_dims.d[0] == 1 && output_dims.d[1] == 1 &&
                    output_dims.d[2] == input_dims.d[2] &&
                    output_dims.d[3] == input_dims.d[3]);
    }

    // 4b. 读取 sidecar 预处理参数并校验与 engine 形状是否匹配（拒绝 zernike 或错配 sidecar）
    aiao_sidecar::PreprocessSidecar sc;
    aiao_sidecar::loadPreprocessSidecar(engine_path, sc);
    if (sc.present) {
        const bool sc_shack = (sc.kind == "shack_image") || (sc.model_name == "shack");
        if (sc.model_name.rfind("zernike", 0) == 0 || sc.kind == "zernike_coef" ||
            (!sc.kind.empty() && sc.kind != "slope_psf" && sc.kind != "shack_image")) {
            printf("[TensorRT] sidecar 标识了 C++ 不支持的模型/预处理类型：model_name=%s kind=%s\n",
                   sc.model_name.c_str(), sc.kind.c_str());
            printf("           C++ 仅支持 hartmann 斜率模型与 shack 图像复原模型\n");
            return false;
        }
        if (!sc.kind.empty() && sc_shack != is_shack) {
            printf("[TensorRT] sidecar preprocess.kind=%s 与 engine 形状类型（%s）不一致，拒绝加载\n",
                   sc.kind.c_str(), is_shack ? "kShackImage" : "kSlopes");
            return false;
        }
        if (sc.has_cpp_model_kind && sc.cpp_model_kind != (is_shack ? 1 : 0)) {
            printf("[TensorRT] sidecar cpp_model_kind=%d 与 engine 形状类型不一致，拒绝加载\n",
                   sc.cpp_model_kind);
            return false;
        }
        if (is_slopes) {
            slope_divisor_ = static_cast<float>(sc.divisor);
            slope_center_ = sc.center;
            slope_center_thr_ = static_cast<float>(sc.center_thr);
        } else if (is_shack) {
            shack_u8_scale_ = static_cast<float>(sc.u8_scale > 0.0 ? sc.u8_scale : 255.0);
            shack_u16_scale_ = static_cast<float>(sc.u16_scale > 0.0 ? sc.u16_scale : 65535.0);
        }
    }

    if (is_slopes) {
        kind_ = ModelKind::kSlopes;
        printf("[TensorRT] slope preprocess: divisor=%.6g center=%s center_thr=%.4g (%s)\n",
               static_cast<double>(slope_divisor_), slope_center_ ? "true" : "false",
               static_cast<double>(slope_center_thr_),
               sc.present ? sc.path_used.c_str() : "default/no-sidecar");
        printf("[TensorRT] kind=kSlopes  input dims: [%lld, %lld, %lld, %lld], output dims: [%lld, %lld]\n",
               static_cast<long long>(input_dims.d[0]), static_cast<long long>(input_dims.d[1]),
               static_cast<long long>(input_dims.d[2]), static_cast<long long>(input_dims.d[3]),
               static_cast<long long>(output_dims.d[0]), static_cast<long long>(output_dims.d[1]));
    } else if (is_shack) {
        kind_ = ModelKind::kShackImage;
        printf("[TensorRT] kind=kShackImage  input dims: [%lld, %lld, %lld, %lld], output dims: [%lld, %lld, %lld, %lld]\n",
               static_cast<long long>(input_dims.d[0]), static_cast<long long>(input_dims.d[1]),
               static_cast<long long>(input_dims.d[2]), static_cast<long long>(input_dims.d[3]),
               static_cast<long long>(output_dims.d[0]), static_cast<long long>(output_dims.d[1]),
               static_cast<long long>(output_dims.d[2]), static_cast<long long>(output_dims.d[3]));
    } else {
        printf("[TensorRT] engine 形状与接口约定不符：实际 input %dD [%lld,%lld,%lld,%lld] / output %dD\n",
               input_dims.nbDims,
               input_dims.nbDims > 0 ? static_cast<long long>(input_dims.d[0]) : -1LL,
               input_dims.nbDims > 1 ? static_cast<long long>(input_dims.d[1]) : -1LL,
               input_dims.nbDims > 2 ? static_cast<long long>(input_dims.d[2]) : -1LL,
               input_dims.nbDims > 3 ? static_cast<long long>(input_dims.d[3]) : -1LL,
               output_dims.nbDims);
        printf("          支持两种固定 shape：kSlopes input=[1,2,H,W] output=[1,L]；"
               "kShackImage input=[1,1,H,W] output=[1,1,H,W]\n");
        return false;
    }

    // 5. NCHW 尺寸与显存上限保护
    const long long in_vol = volume(input_dims);
    const long long out_vol = volume(output_dims);
    if (in_vol <= 0 || out_vol <= 0 ||
        in_vol > std::numeric_limits<int>::max() ||
        out_vol > std::numeric_limits<int>::max()) {
        printf("[TensorRT] tensor volume overflow\n");
        return false;
    }
    input_channels_ = input_dims.d[1];
    input_h_ = input_dims.d[2];
    input_w_ = input_dims.d[3];
    input_size_ = static_cast<int>(in_vol);
    output_size_ = static_cast<int>(out_vol);
    input_host_.resize(input_size_);

    // 6. 分配显存与流
    if (cudaMalloc(&d_input_, static_cast<size_t>(input_size_) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_output_, static_cast<size_t>(output_size_) * sizeof(float)) != cudaSuccess) {
        printf("[TensorRT] cudaMalloc failed\n");
        return false;
    }
    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        printf("[TensorRT] cudaStreamCreate failed\n");
        return false;
    }

    return true;
}

void TensorRTInfer::preprocess(const unsigned char* img_if,
                               const unsigned char* img_podf,
                               float* input_buffer,
                               float img_scale_override) {
    const int h = input_h_, w = input_w_, plane_sz = h * w;
    const unsigned char* src[2] = {img_if, img_podf};
    const float div = (img_scale_override > 0.0f) ? img_scale_override : slope_divisor_;
    const float inv = div > 0.0f ? 1.0f / div : 1.0f;

    if (!slope_center_) {
        for (int c = 0; c < 2; ++c) {
            float* dst = input_buffer + c * plane_sz;
            const unsigned char* s = src[c];
            for (int i = 0; i < plane_sz; ++i) dst[i] = s[i] * inv;
        }
        return;
    }

    // 列方向的源坐标与插值权重只与 x 有关，先算好，内层循环只查表
    std::vector<int> x0(w);
    std::vector<float> ax(w);
    for (int c = 0; c < 2; ++c) {
        float dx, dy;
        centroid_shift(src[c], h, w, slope_center_thr_, &dx, &dy);
        for (int x = 0; x < w; ++x) {
            const float sx = x - dx;
            x0[x] = static_cast<int>(std::floor(sx));
            ax[x] = sx - x0[x];
        }
        float* dst = input_buffer + c * plane_sz;
        for (int y = 0; y < h; ++y) {
            const float sy = y - dy;
            const int y0 = static_cast<int>(std::floor(sy));
            const float ay = sy - y0;
            const bool y0ok = y0 >= 0 && y0 < h;
            const bool y1ok = y0 + 1 >= 0 && y0 + 1 < h;
            const unsigned char* r0 = src[c] + (y0ok ? y0 : 0) * w;
            const unsigned char* r1 = src[c] + (y1ok ? y0 + 1 : 0) * w;
            for (int x = 0; x < w; ++x) {
                const int xi = x0[x];
                const bool x0ok = xi >= 0 && xi < w;
                const bool x1ok = xi + 1 >= 0 && xi + 1 < w;
                float acc = 0.0f;                       // 越界抽头贡献 0
                if (y0ok) {
                    if (x0ok) acc += (1.0f - ax[x]) * (1.0f - ay) * r0[xi];
                    if (x1ok) acc += ax[x] * (1.0f - ay) * r0[xi + 1];
                }
                if (y1ok) {
                    if (x0ok) acc += (1.0f - ax[x]) * ay * r1[xi];
                    if (x1ok) acc += ax[x] * ay * r1[xi + 1];
                }
                dst[y * w + x] = acc * inv;             // 重采样与归一化融合
            }
        }
    }
}

template <typename T>
void TensorRTInfer::scale_image_to_float(const T* src, float scale, bool clip01,
                                         float* dst) const {
    const int n = input_h_ * input_w_;
    // 显式不做质心归中：微透镜阵列每个格子对应固定子孔径
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 1.0f;
    for (int i = 0; i < n; ++i) {
        float v = static_cast<float>(src[i]) * inv;
        if (clip01) {
            if (v < 0.0f) v = 0.0f;
            else if (v > 1.0f) v = 1.0f;
        }
        dst[i] = v;
    }
}

bool TensorRTInfer::runPipeline(std::vector<float>& out) {
    if (!context_ || !d_input_ || !d_output_ || stream_ == nullptr)
        return false;

    // 1. CPU -> GPU
    if (cudaMemcpyAsync(d_input_, input_host_.data(),
                        static_cast<size_t>(input_size_) * sizeof(float),
                        cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return false;

    // 2. 推理（按 engine binding 数量分配指针数组，兼容非 0/1 索引顺序）
    std::vector<void*> bindings(static_cast<size_t>(nb_bindings_), nullptr);
    bindings[static_cast<size_t>(input_idx_)] = d_input_;
    bindings[static_cast<size_t>(output_idx_)] = d_output_;
    if (!context_->enqueueV2(bindings.data(), stream_, nullptr)) return false;

    // 3. GPU -> CPU + 同步
    out.resize(output_size_);
    if (cudaMemcpyAsync(out.data(), d_output_,
                        static_cast<size_t>(output_size_) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
        return false;

    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    return true;
}

bool TensorRTInfer::infer(const unsigned char* img_if,
                          const unsigned char* img_podf,
                          std::vector<float>& slopes,
                          float img_scale) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!img_if || !img_podf) return false;
    if (kind_ != ModelKind::kSlopes) {
        printf("[TensorRT] infer() 仅支持 kSlopes 模型；当前 engine 是 Shack 图像模型，请用 inferImage/inferImage16\n");
        return false;
    }
    if (!context_) return false;

    preprocess(img_if, img_podf, input_host_.data(), img_scale);
    return runPipeline(slopes);
}

bool TensorRTInfer::inferImage(const unsigned char* img,
                               std::vector<float>& out_img,
                               float img_scale, bool clip01) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!img) return false;
    if (kind_ != ModelKind::kShackImage) {
        printf("[TensorRT] inferImage() 仅支持 kShackImage 模型；当前 engine 是斜率模型，请用 infer()\n");
        return false;
    }
    if (!context_) return false;

    const float scale = (img_scale > 0.0f) ? img_scale : shack_u8_scale_;
    scale_image_to_float(img, scale, clip01, input_host_.data());
    return runPipeline(out_img);
}

bool TensorRTInfer::inferImage16(const unsigned short* img,
                                 std::vector<float>& out_img,
                                 float img_scale, bool clip01) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!img) return false;
    if (kind_ != ModelKind::kShackImage) {
        printf("[TensorRT] inferImage16() 仅支持 kShackImage 模型；当前 engine 是斜率模型，请用 infer()\n");
        return false;
    }
    if (!context_) return false;

    const float scale = (img_scale > 0.0f) ? img_scale : shack_u16_scale_;
    scale_image_to_float(img, scale, clip01, input_host_.data());
    return runPipeline(out_img);
}
