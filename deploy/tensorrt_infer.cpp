#include "tensorrt_infer.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>

// ===========================================================================
// 预处理约定 —— 必须与训练侧 datasets/hartmann.py 保持一致
//
//   训练侧：x = raw / img_scale            （默认 img_scale = 255）
//   部署侧：x = raw / NORMALIZE_DIVISOR    （默认 255）
//
// 哈特曼网络内部不做任何预处理（见 models/hartmann.py），所以这两处必须相同，
// 否则训练与部署的输入量级不一致，预测会完全失效。
// 接口输入固定为 8-bit（unsigned char），所以这里固定 255。
//
// 质心归中（训练侧 datasets/hartmann.py 的 center_psf）：
//   1. 阈值化强度加权质心，阈值 = CENTER_THR_RATIO * max
//   2. 整幅图亚像素平移到图像中心 ((W-1)/2, (H-1)/2)，双线性重采样，
//      越界抽头贡献 0（被推出画面的源像素丢弃，腾出的区域填 0）
//   3. 在焦 / 离焦两个通道各自独立归中
// 两端逐式对应，不要单方面修改其中一侧。
// ===========================================================================
const float NORMALIZE_DIVISOR = 255.0f;   // 0 表示不缩放
const bool  NORMALIZE_CENTER  = true;     // false 表示不做质心归中
const float CENTER_THR_RATIO  = 0.05f;    // 归中阈值比例
// ===========================================================================

TensorRTInfer::TensorRTInfer() {}

TensorRTInfer::~TensorRTInfer() {
    if (stream_) cudaStreamDestroy(stream_);
    if (d_input_) cudaFree(d_input_);
    if (d_output_) cudaFree(d_output_);
    if (context_) context_->destroy();
    if (engine_) engine_->destroy();
    if (runtime_) runtime_->destroy();
}

namespace {
// 各维乘积（batch 固定为 1，含进来也不影响）
long long volume(const nvinfer1::Dims& d) {
    long long v = 1;
    for (int i = 0; i < d.nbDims; ++i) v *= d.d[i];
    return v;
}

// 阈值化强度加权质心 → 把光斑移到中心所需的位移 (dx, dy)。
// 与训练侧 datasets/hartmann.py 的 centroid_xy 逐式对应。
void centroid_shift(const unsigned char* img, int h, int w,
                    float* dx, float* dy) {
    unsigned char vmax = 0;
    for (int i = 0; i < h * w; ++i) vmax = std::max(vmax, img[i]);
    const float thr = vmax * CENTER_THR_RATIO;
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
    // 1. 读 engine 文件
    std::ifstream file(engine_path, std::ios::binary);
    if (!file.is_open()) {
        printf("[TensorRT] cannot open engine: %s\n", engine_path.c_str());
        return false;
    }
    file.seekg(0, std::ios::end);
    const size_t size = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios::beg);
    std::vector<char> engine_data(size);
    file.read(engine_data.data(), static_cast<std::streamsize>(size));
    file.close();

    // 2. 反序列化
    runtime_ = nvinfer1::createInferRuntime(logger_);
    if (!runtime_) return false;
    engine_ = runtime_->deserializeCudaEngine(engine_data.data(), size);
    if (!engine_) {
        printf("[TensorRT] deserialize failed（engine 与当前 GPU / TRT 版本不匹配？）\n");
        return false;
    }
    context_ = engine_->createExecutionContext();
    if (!context_) return false;

    // 3. 定位 input / output 两个 binding
    input_idx_ = engine_->getBindingIndex("input");
    output_idx_ = engine_->getBindingIndex("output");
    if (input_idx_ < 0 || output_idx_ < 0) {
        printf("[TensorRT] binding name not found! engine 需含 input / output 两个张量\\n");
        return false;
    }
    input_name_ = "input";
    output_name_ = "output";
    const nvinfer1::Dims input_dims = engine_->getBindingDimensions(input_idx_);
    const nvinfer1::Dims output_dims = engine_->getBindingDimensions(output_idx_);

    if (input_dims.nbDims != 4 || output_dims.nbDims != 2) {
        printf("[TensorRT] 维度不符：期望 input 4D / output 2D，实际 %dD / %dD\n",
               input_dims.nbDims, output_dims.nbDims);
        return false;
    }
    printf("[TensorRT] input dims: [%d, %d, %d, %d], output dims: [%d, %d]\n",
           input_dims.d[0], input_dims.d[1], input_dims.d[2], input_dims.d[3],
           output_dims.d[0], output_dims.d[1]);

    // 4. 校验与 C 接口的约定：单样本、2 通道（在焦 + 离焦）输入，单样本输出，固定 shape。
    //    preprocess 只填 2 个通道平面、infer 只取 1 个样本，形状不符必须拒绝：
    //    C=1 会写越界，batch>1 会静默算错。
    if (input_dims.d[0] != 1 || input_dims.d[1] != 2 ||
        input_dims.d[2] <= 0 || input_dims.d[3] <= 0 ||
        output_dims.d[0] != 1 || output_dims.d[1] <= 0) {
        printf("[TensorRT] engine 形状与接口约定不符："
               "需 input=[1,2,H,W]、output=[1,L]（固定 shape）\n");
        return false;
    }

    // 5. NCHW
    input_channels_ = input_dims.d[1];
    input_h_ = input_dims.d[2];
    input_w_ = input_dims.d[3];
    input_size_ = static_cast<int>(volume(input_dims));
    output_size_ = static_cast<int>(volume(output_dims));
    input_host_.resize(input_size_);

    // 6. 分配显存与流
    if (cudaMalloc(&d_input_, input_size_ * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_output_, output_size_ * sizeof(float)) != cudaSuccess) {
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
                               float* input_buffer) {
    const int h = input_h_, w = input_w_, plane_sz = h * w;
    const unsigned char* src[2] = {img_if, img_podf};
    const float inv = NORMALIZE_DIVISOR > 0.0f ? 1.0f / NORMALIZE_DIVISOR : 1.0f;

    if (!NORMALIZE_CENTER) {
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
        centroid_shift(src[c], h, w, &dx, &dy);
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

bool TensorRTInfer::infer(const unsigned char* img_if,
                          const unsigned char* img_podf,
                          std::vector<float>& slopes) {
    if (!context_) return false;

    // 1. 预处理（纯 CPU）
    preprocess(img_if, img_podf, input_host_.data());

    // 2. CPU -> GPU
    if (cudaMemcpyAsync(d_input_, input_host_.data(),
                        input_size_ * sizeof(float),
                        cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return false;

    // 3. 推理
    void* bindings[2] = {nullptr, nullptr};
    bindings[input_idx_] = d_input_;
    bindings[output_idx_] = d_output_;
    if (!context_->enqueueV2(bindings, stream_, nullptr)) return false;

    // 4. GPU -> CPU
    slopes.resize(output_size_);
    if (cudaMemcpyAsync(slopes.data(), d_output_,
                        output_size_ * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
        return false;

    // 5. 同步
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    return true;
}
