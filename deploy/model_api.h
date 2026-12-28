#pragma once
// ---------------------------------------------------------------------------
// C 接口：哈特曼斜率推理 + Shack-Hartmann 子孔径阵列图像去噪补全（TensorRT 8.6.1）
//
//   engine 由 deploy/build_engine.py 生成，binding 名必须是 "input" / "output"：
//     斜率模型 (kind=0): input [1,2,256,256] -> output [1,296]（[x0,y0,x1,y1,...]）
//     图像模型 (kind=1): input [1,1,H,W]     -> output [1,1,H,W]
//
//   预处理约定：
//     kind=0（斜率）：x = raw / divisor + 两通道各自质心归中；divisor/center/center_thr
//       自动从 <engine>.config.json sidecar 读取（缺省 255 / true / 0.05），可用 Model_InferEx 覆盖 divisor。
//     kind=1（Shack 图像）：x = raw / img_scale，可选裁剪到 [0,1]；
//       绝不做质心归中（微透镜晶格位置固定）。img_scale<=0 时用 sidecar 的 u8_scale/u16_scale（缺省 255/65535）。
//   zernike 系数模型不受 C++ 接口支持。
//
//   统一返回码（所有返回 int 的推理接口）：
//      >0 : 成功，实际写入 out 的 float 个数（斜率为 L，Shack 图像为 H*W）
//      -1 : 句柄或指针为空等非法参数
//      -3 : out_max_len 小于所需输出长度（拒绝执行，不静默截断）
//      -4 : 模型类型不匹配（如对 Shack engine 调 Model_Infer，或对斜率 engine 调 Model_InferShack*）
//      -5 : TensorRT / CUDA 推理执行失败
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

// 初始化模型，返回句柄；失败返回 NULL
MODEL_API void* MODEL_CALL Model_Init(const char* engine_path);

// 查询输入信息，返回输入元素总数 C*H*W（失败返回 -1）
//   channels / height / width 由 engine 读出：斜率模型为 2 / H / W，Shack 图像模型为 1 / H / W
MODEL_API int MODEL_CALL Model_GetInputInfo(void* handle, int* channels, int* height, int* width);

// 查询输出元素总数（斜率模型为 296，Shack 图像模型为 H*W），失败返回 -1
MODEL_API int MODEL_CALL Model_GetOutputSize(void* handle);

// 查询模型类型：0 = 斜率模型 (kSlopes)，1 = Shack 子孔径图像模型 (kShackImage)，失败返回 -1
MODEL_API int MODEL_CALL Model_GetModelKind(void* handle);

// 斜率单次推理（仅 kind=0 模型可调用）
//   img_if / img_podf : 在焦 / 离焦 PSF 原始读数指针，各 height*width 个 unsigned char（8-bit），row-major
//   out_vector        : 输出缓冲
//   out_max_len       : 调用方能容纳的 float 个数（须 >= Model_GetOutputSize）
// 返回值见上方统一返回码（成功返回实际写入长度 L）
MODEL_API int MODEL_CALL Model_Infer(void* handle,
                                     const unsigned char* img_if,
                                     const unsigned char* img_podf,
                                     float* out_vector,
                                     int out_max_len);

// 斜率单次推理（带运行时 img_scale 覆盖）：img_scale <= 0 时使用 sidecar 的 divisor，>0 时覆盖之
MODEL_API int MODEL_CALL Model_InferEx(void* handle,
                                       const unsigned char* img_if,
                                       const unsigned char* img_podf,
                                       float* out_vector,
                                       int out_max_len,
                                       float img_scale);

// Shack 子孔径阵列图像去噪补全（仅 kind=1 模型可调用）
//   img         : H*W 个原始读数，row-major，尺寸须等于 engine 输入 H*W
//                 U8 传 8-bit 图像，U16 传 16-bit 图像（unsigned short 主机端自然字节序）
//   out_img     : 输出缓冲，至少 out_max_len 个 float；成功时写入 H*W 个恢复像素（[0,1] 量级）
//   out_max_len : 输出缓冲容量（建议先调 Model_GetOutputSize 获取 H*W）
//   img_scale   : 归一化除数；传 <=0 使用 sidecar 的 u8_scale / u16_scale（缺省 U8: 255.0，U16: 65535.0）
//                 例如相机 12-bit 有效位深但放在 16-bit 容器里时，可显式传 4095.0
//   输出默认已裁剪到 [0,1]；若需不裁剪的线性缩放，请使用 TensorRTInfer::inferImage(16) C++ 接口
// 返回值：成功返回 H*W，其余见上方统一返回码
MODEL_API int MODEL_CALL Model_InferShackU8(void* handle,
                                            const unsigned char* img,
                                            float* out_img,
                                            int out_max_len,
                                            float img_scale);

MODEL_API int MODEL_CALL Model_InferShackU16(void* handle,
                                             const unsigned short* img,
                                             float* out_img,
                                             int out_max_len,
                                             float img_scale);

// 释放模型资源
MODEL_API void MODEL_CALL Model_Release(void* handle);

#ifdef __cplusplus
}
#endif
