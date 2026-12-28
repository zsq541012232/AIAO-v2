#define MODEL_INFER_EXPORTS
#include "model_api.h"
#include "tensorrt_infer.h"

#include <cstring>
#include <vector>

namespace {
// 统一返回码
enum {
    kRetBadArg = -1,
    kRetBufTooSmall = -3,
    kRetKindMismatch = -4,
    kRetInferFailed = -5,
};
}  // namespace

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

int MODEL_CALL Model_GetModelKind(void* handle) {
    if (!handle) return -1;
    return static_cast<int>(static_cast<TensorRTInfer*>(handle)->kind());
}

int MODEL_CALL Model_InferEx(void* handle,
                             const unsigned char* img_if,
                             const unsigned char* img_podf,
                             float* out_vector,
                             int out_max_len,
                             float img_scale) {
    if (!handle || !img_if || !img_podf || !out_vector) return kRetBadArg;
    TensorRTInfer* infer = static_cast<TensorRTInfer*>(handle);
    if (infer->kind() != ModelKind::kSlopes) return kRetKindMismatch;
    const int need = infer->getOutputSize();
    if (out_max_len < need) return kRetBufTooSmall;

    std::vector<float> pred;
    if (!infer->infer(img_if, img_podf, pred, img_scale)) return kRetInferFailed;
    const int n = static_cast<int>(pred.size());
    std::memcpy(out_vector, pred.data(), static_cast<size_t>(n) * sizeof(float));
    return n;
}

int MODEL_CALL Model_Infer(void* handle,
                           const unsigned char* img_if,
                           const unsigned char* img_podf,
                           float* out_vector,
                           int out_max_len) {
    return Model_InferEx(handle, img_if, img_podf, out_vector, out_max_len, 0.0f);
}

int MODEL_CALL Model_InferShackU8(void* handle,
                                  const unsigned char* img,
                                  float* out_img,
                                  int out_max_len,
                                  float img_scale) {
    if (!handle || !img || !out_img) return kRetBadArg;
    TensorRTInfer* infer = static_cast<TensorRTInfer*>(handle);
    if (infer->kind() != ModelKind::kShackImage) return kRetKindMismatch;
    const int need = infer->getOutputSize();
    if (out_max_len < need) return kRetBufTooSmall;

    std::vector<float> pred;
    if (!infer->inferImage(img, pred, img_scale, true)) return kRetInferFailed;
    const int n = static_cast<int>(pred.size());
    std::memcpy(out_img, pred.data(), static_cast<size_t>(n) * sizeof(float));
    return n;
}

int MODEL_CALL Model_InferShackU16(void* handle,
                                   const unsigned short* img,
                                   float* out_img,
                                   int out_max_len,
                                   float img_scale) {
    if (!handle || !img || !out_img) return kRetBadArg;
    TensorRTInfer* infer = static_cast<TensorRTInfer*>(handle);
    if (infer->kind() != ModelKind::kShackImage) return kRetKindMismatch;
    const int need = infer->getOutputSize();
    if (out_max_len < need) return kRetBufTooSmall;

    std::vector<float> pred;
    if (!infer->inferImage16(img, pred, img_scale, true)) return kRetInferFailed;
    const int n = static_cast<int>(pred.size());
    std::memcpy(out_img, pred.data(), static_cast<size_t>(n) * sizeof(float));
    return n;
}

void MODEL_CALL Model_Release(void* handle) {
    if (handle) delete static_cast<TensorRTInfer*>(handle);
}
