#pragma once
// ---------------------------------------------------------------------------
// TensorRT 推理封装（哈特曼斜率网络）
//
// 兼容 TensorRT 8.x（getBindingIndex / enqueueV2）与
// TensorRT 10.x（getIOTensorName / enqueueV3），由 NV_TENSORRT_MAJOR 自动切换。
//
// engine 约定（由 deploy/build_engine.py 生成）：
//   binding "input"  : [1, 2, 256, 256] float32
//   binding "output" : [1, 296]         float32
// ---------------------------------------------------------------------------
#include <string>
#include <vector>
#include <cstdio>

#include "NvInfer.h"
#include <cuda_runtime_api.h>

// TensorRT 日志类（必须实现）；屏蔽 kINFO / kVERBOSE 刷屏
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            printf("[TensorRT] %s\n", msg);
    }
};

class TensorRTInfer {
public:
    TensorRTInfer();
    ~TensorRTInfer();

    TensorRTInfer(const TensorRTInfer&) = delete;
    TensorRTInfer& operator=(const TensorRTInfer&) = delete;

    // 加载并反序列化 engine 文件
    bool loadEngine(const std::string& engine_path);

    // 推理：输入两幅 8-bit 原始 PSF 读数，输出 296 个斜率 [x0,y0,x1,y1,...]
    bool infer(const unsigned char* img_if, const unsigned char* img_podf,
               std::vector<float>& slopes);

    void getInputDims(int& channels, int& height, int& width) const {
        channels = input_channels_;
        height = input_h_;
        width = input_w_;
    }
    int getInputSize() const { return input_size_; }
    int getOutputSize() const { return output_size_; }

private:
    // 预处理：只做 x = raw / NORMALIZE_DIVISOR，不做 log1p
    void preprocess(const unsigned char* img_if, const unsigned char* img_podf,
                    float* input_buffer);

    Logger logger_;
    nvinfer1::IRuntime* runtime_ = nullptr;
    nvinfer1::ICudaEngine* engine_ = nullptr;
    nvinfer1::IExecutionContext* context_ = nullptr;
    cudaStream_t stream_ = nullptr;

    std::vector<float> input_host_;      // CPU 端预处理后的 NCHW 输入缓冲
    void* d_input_ = nullptr;            // GPU 输入缓冲
    void* d_output_ = nullptr;           // GPU 输出缓冲

    std::string input_name_ = "input";
    std::string output_name_ = "output";
#if NV_TENSORRT_MAJOR < 10
    int input_idx_ = -1, output_idx_ = -1;   // TRT 8.x：缓存 binding 索引
#endif

    int input_size_ = 0;      // 输入元素总数 = C*H*W
    int output_size_ = 0;     // 输出长度（哈特曼 296）
    int input_channels_ = 2;
    int input_h_ = 256;
    int input_w_ = 256;
};
