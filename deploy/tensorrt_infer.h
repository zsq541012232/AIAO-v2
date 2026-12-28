#pragma once
// ---------------------------------------------------------------------------
// TensorRT 推理封装（哈特曼斜率网络 + Shack-Hartmann 子孔径阵列图像去噪补全）
//
// 固定使用 TensorRT 8.6.1 API（getBindingIndex / enqueueV2）。
//
// engine 约定（由 deploy/build_engine.py 生成，binding 名均为 input / output）：
//   kSlopes      : input [1, 2, 256, 256] float32, output [1, L]       float32
//   kShackImage  : input [1, 1, H, W]     float32, output [1, 1, H, W] float32
//
// 预处理差异（重要）：
//   - kSlopes     : 默认 raw / divisor + 在焦/离焦各自质心归中（双线性亚像素平移）。
//                   divisor / center / center_thr 自动从 <engine>.config.json sidecar 读取，
//                   缺省回退 255 / true / 0.05；infer 可选 img_scale 参数临时覆盖 divisor。
//   - kShackImage : 仅 raw / img_scale + 可选裁剪 [0,1]，绝不做质心归中！
//                   img_scale<=0 时使用 sidecar 的 u8_scale / u16_scale（缺省 255 / 65535）。
// 仅支持斜率模型与 Shack 图像模型；zernike 系数模型会被 build_engine.py 和 loadEngine 拒绝。
// ---------------------------------------------------------------------------
#include <mutex>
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

enum class ModelKind {
    kSlopes = 0,      // 双通道 PSF -> 斜率向量
    kShackImage = 1   // 单通道子孔径阵列图 -> 同尺寸恢复图
};

class TensorRTInfer {
public:
    TensorRTInfer();
    ~TensorRTInfer();

    TensorRTInfer(const TensorRTInfer&) = delete;
    TensorRTInfer& operator=(const TensorRTInfer&) = delete;

    // 加载并反序列化 engine 文件（结合 sidecar 与 input/output 形状识别并校验模型类型）
    bool loadEngine(const std::string& engine_path);

    // 斜率推理：输入两幅 8-bit 原始 PSF 读数，输出 [x0,y0,x1,y1,...]
    // img_scale > 0 时临时覆盖 sidecar 的 divisor，<=0 使用 sidecar 配置。
    // 仅当 kind()==kSlopes 时可用，否则返回 false
    bool infer(const unsigned char* img_if, const unsigned char* img_podf,
               std::vector<float>& slopes, float img_scale = 0.0f);

    // Shack 图像去噪补全：输入 H*W 的 8-bit / 16-bit 原始读数（row-major），
    // 输出 H*W 的 float 恢复图（顺序与原图逐像素对应）。
    // img_scale <= 0 时使用 sidecar 默认（缺省 255.0f U8 / 65535.0f U16）；clip01 为 true 时裁剪到 [0,1]。
    // 不做质心归中。仅当 kind()==kShackImage 时可用。
    bool inferImage(const unsigned char* img, std::vector<float>& out_img,
                    float img_scale = 0.0f, bool clip01 = true);
    bool inferImage16(const unsigned short* img, std::vector<float>& out_img,
                      float img_scale = 0.0f, bool clip01 = true);

    ModelKind kind() const { return kind_; }
    void getInputDims(int& channels, int& height, int& width) const {
        channels = input_channels_;
        height = input_h_;
        width = input_w_;
    }
    int getInputSize() const { return input_size_; }
    int getOutputSize() const { return output_size_; }

private:
    void preprocess(const unsigned char* img_if, const unsigned char* img_podf,
                    float* input_buffer, float img_scale_override = 0.0f);

    template <typename T>
    void scale_image_to_float(const T* src, float scale, bool clip01,
                              float* dst) const;

    // 调用方须已持有 mtx_；input_host_ 已填好
    bool runPipeline(std::vector<float>& out);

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
    int input_idx_ = -1, output_idx_ = -1;   // TensorRT 8.6.1 binding 索引
    int nb_bindings_ = 0;

    ModelKind kind_ = ModelKind::kSlopes;
    // 预处理参数：优先来自 sidecar <engine>.config.json，无 sidecar 时用上述默认值
    float slope_divisor_ = 255.0f;
    bool  slope_center_ = true;
    float slope_center_thr_ = 0.05f;
    float shack_u8_scale_ = 255.0f;
    float shack_u16_scale_ = 65535.0f;
    std::mutex mtx_;                         // 保护共享 context_ / stream_ / host & device buffer

    int input_size_ = 0;      // 输入元素总数 = C*H*W
    int output_size_ = 0;     // 输出元素总数（斜率 L 或图像 H*W）
    int input_channels_ = 2;
    int input_h_ = 256;
    int input_w_ = 256;
};
