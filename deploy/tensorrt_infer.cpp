#include "tensorrt_infer.h"

#include <cmath>
#include <fstream>
#include <iostream>

// ===========================================================================
// 预处理约定 —— 必须与训练侧 datasets/hartmann.py 的 img_scale 一致
//
//   训练侧：x = raw / img_scale            （默认 img_scale = 255）
//   部署侧：x = raw / NORMALIZE_DIVISOR    （默认 255）
//
// 哈特曼网络内部不做任何预处理（见 models/hartmann.py），所以这两处必须相同，
// 否则训练与部署的输入量级不一致，预测会完全失效。
// 接口输入固定为 8-bit（unsigned char），所以这里固定 255。
// ===========================================================================
const float NORMALIZE_DIVISOR = 255.0f;   // 0 表示不缩放
const bool USE_LOG_PREPROCESS = false;    // 哈特曼网络不做 log1p（Zernike 任务才做）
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
#if NV_TENSORRT_MAJOR >= 10
    const int nb = engine_->getNbIOTensors();
    bool got_in = false, got_out = false;
    for (int i = 0; i < nb; ++i) {
        const char* name = engine_->getIOTensorName(i);
        if (!name) continue;
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
            if (!got_in) { input_name_ = name; got_in = true; }
        } else if (!got_out) {
            output_name_ = name; got_out = true;
        }
    }
    if (!got_in || !got_out) {
        printf("[TensorRT] binding not found! engine 需含 input / output 两个张量\n");
        return false;
    }
    const nvinfer1::Dims input_dims = engine_->getTensorShape(input_name_.c_str());
    const nvinfer1::Dims output_dims = engine_->getTensorShape(output_name_.c_str());
#else
    input_idx_ = engine_->getBindingIndex("input");
    output_idx_ = engine_->getBindingIndex("output");
    if (input_idx_ < 0 || output_idx_ < 0) {
        printf("[TensorRT] binding name not found! engine 需含 input / output 两个张量\n");
        return false;
    }
    input_name_ = "input";
    output_name_ = "output";
    const nvinfer1::Dims input_dims = engine_->getBindingDimensions(input_idx_);
    const nvinfer1::Dims output_dims = engine_->getBindingDimensions(output_idx_);
#endif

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

#if NV_TENSORRT_MAJOR >= 10
    if (!context_->setTensorAddress(input_name_.c_str(), d_input_) ||
        !context_->setTensorAddress(output_name_.c_str(), d_output_)) {
        printf("[TensorRT] setTensorAddress failed\n");
        return false;
    }
#endif
    return true;
}

void TensorRTInfer::preprocess(const unsigned char* img_if,
                               const unsigned char* img_podf,
                               float* input_buffer) {
    const int plane_sz = input_h_ * input_w_;
    float* ch0 = input_buffer;
    float* ch1 = input_buffer + plane_sz;
    for (int i = 0; i < plane_sz; ++i) {
        float v_if = static_cast<float>(img_if[i]);
        float v_podf = static_cast<float>(img_podf[i]);
        if (NORMALIZE_DIVISOR > 0.0f) {
            v_if /= NORMALIZE_DIVISOR;
            v_podf /= NORMALIZE_DIVISOR;
        }
        if (USE_LOG_PREPROCESS) {
            v_if = std::log1p(v_if);
            v_podf = std::log1p(v_podf);
        }
        ch0[i] = v_if;
        ch1[i] = v_podf;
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
#if NV_TENSORRT_MAJOR >= 10
    if (!context_->enqueueV3(stream_)) return false;
#else
    void* bindings[2] = {nullptr, nullptr};
    bindings[input_idx_] = d_input_;
    bindings[output_idx_] = d_output_;
    if (!context_->enqueueV2(bindings, stream_, nullptr)) return false;
#endif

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
