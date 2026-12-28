// 仅供单元测试在离线 CPU 环境下编译 deploy/tensorrt_infer.cpp 的最小 TensorRT 8.6 API 桩定义。
// 不用于真实推理；真实构建仍由 deploy/CMakeLists.txt 链接官方 TensorRT 8.6.1。
#pragma once
#include <cstddef>
#include <cstdint>

namespace nvinfer1 {

class ILogger {
public:
    enum class Severity { kINTERNAL_ERROR = 0, kERROR = 1, kWARNING = 2, kINFO = 3, kVERBOSE = 4 };
    virtual ~ILogger() = default;
    virtual void log(Severity severity, const char* msg) noexcept = 0;
};

struct Dims {
    int nbDims = 4;
    int64_t d[8] = {1, 1, 1, 1, 1, 1, 1, 1};
};

class IExecutionContext {
public:
    virtual ~IExecutionContext() = default;
    virtual void destroy() {}
    virtual bool enqueueV2(void* const* bindings, void* stream, void* event_flags) = 0;
};

class ICudaEngine {
public:
    virtual ~ICudaEngine() = default;
    virtual void destroy() {}
    virtual int32_t getNbBindings() const = 0;
    virtual int32_t getBindingIndex(const char* name) const = 0;
    virtual bool bindingIsInput(int32_t idx) const = 0;
    virtual Dims getBindingDimensions(int32_t idx) const = 0;
    virtual IExecutionContext* createExecutionContext() = 0;
};

class IRuntime {
public:
    virtual ~IRuntime() = default;
    virtual void destroy() {}
    virtual ICudaEngine* deserializeCudaEngine(const void* blob, size_t size) = 0;
};

IRuntime* createInferRuntime(ILogger& logger);

}  // namespace nvinfer1
