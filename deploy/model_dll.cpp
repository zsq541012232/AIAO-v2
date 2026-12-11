#define MODEL_INFER_EXPORTS
#include "model_api.h"
#include "tensorrt_infer.h"

#include <algorithm>
#include <cstring>
#include <vector>

void* MODEL_CALL Model_Init(const char* engine_path) {
    if (!engine_path) return nullptr;
    TensorRTInfer* infer = new TensorRTInfer();
    if (infer->loadEngine(engine_path)) {
        return static_cast<void*>(infer);
    }
    delete infer;
    return nullptr;
}

int MODEL_CALL Model_GetInputInfo(void* handle, int* channels, int* height, int* width) {
    if (!handle || !channels || !height || !width) return -1;
    TensorRTInfer* infer = static_cast<TensorRTInfer*>(handle);
    infer->getInputDims(*channels, *height, *width);
    return infer->getInputSize();
}

int MODEL_CALL Model_GetOutputSize(void* handle) {
    if (!handle) return -1;
    return static_cast<TensorRTInfer*>(handle)->getOutputSize();
}

int MODEL_CALL Model_Infer(void* handle,
                           const unsigned char* img_if,
                           const unsigned char* img_podf,
                           float* out_vector,
                           int out_max_len) {
    if (!handle || !img_if || !img_podf || !out_vector || out_max_len <= 0) return -1;
    TensorRTInfer* infer = static_cast<TensorRTInfer*>(handle);
    std::vector<float> pred;
    if (!infer->infer(img_if, img_podf, pred)) return -1;
    // 防止越界，只拷贝调用方能容纳的长度
    const int copy_len = std::min(static_cast<int>(pred.size()), out_max_len);
    std::memcpy(out_vector, pred.data(), static_cast<size_t>(copy_len) * sizeof(float));
    return copy_len;
}

void MODEL_CALL Model_Release(void* handle) {
    if (handle) delete static_cast<TensorRTInfer*>(handle);
}
