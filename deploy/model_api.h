#pragma once
// ---------------------------------------------------------------------------
// C 接口：哈特曼斜率推理（TensorRT）
//
//   engine 由 deploy/build_engine.py 从 export_onnx.py 导出的 ONNX 生成，
//   只有两个 binding，名字必须是 "input" / "output"：
//     input : NCHW [1, 2, 256, 256] float32
//     output: [1, 296] float32，展平顺序 [x0, y0, x1, y1, ...]
//
//   预处理约定（必须与训练侧 datasets/hartmann.py 的 img_scale 一致）：
//     x = raw / NORMALIZE_DIVISOR      （默认 255，即 8-bit 读数 → [0, 1]）
//     不做 log1p / sqrt 等压缩变换
// ---------------------------------------------------------------------------
#ifdef _WIN32
  #ifdef MODEL_INFER_EXPORTS
    #define MODEL_API __declspec(dllexport)
  #else
    #define MODEL_API __declspec(dllimport)
  #endif
  #define MODEL_CALL __cdecl
#else
  #define MODEL_API __attribute__((visibility("default")))
  #define MODEL_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif

// 初始化模型，返回句柄；失败返回 nullptr
MODEL_API void* MODEL_CALL Model_Init(const char* engine_path);

// 查询输入信息，返回输入元素总数 C*H*W（失败返回 -1）
//   channels / height / width 由 engine 读出，哈特曼模型为 2 / 256 / 256
//   单幅图像为 height*width 个 unsigned char（8-bit 原始读数）
MODEL_API int MODEL_CALL Model_GetInputInfo(void* handle, int* channels, int* height, int* width);

// 查询输出长度（哈特曼模型为 296 = 148 子孔径 × 2），失败返回 -1
MODEL_API int MODEL_CALL Model_GetOutputSize(void* handle);

// 单次推理
//   img_if / img_podf : 在焦 / 离焦 PSF 原始读数指针，各 height*width 个
//                       unsigned char（8-bit），按行优先（row-major）排列，
//                       尺寸须为 engine 输入尺寸
//   out_vector        : 输出缓冲，长度至少 out_max_len
//   out_max_len       : 调用方能容纳的长度（建议用 Model_GetOutputSize 查询）
// 返回值：成功返回实际写入的长度，失败返回 -1
MODEL_API int MODEL_CALL Model_Infer(void* handle,
                                     const unsigned char* img_if,
                                     const unsigned char* img_podf,
                                     float* out_vector,
                                     int out_max_len);

// 释放模型资源
MODEL_API void MODEL_CALL Model_Release(void* handle);

#ifdef __cplusplus
}
#endif
