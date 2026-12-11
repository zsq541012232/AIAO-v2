cmake_minimum_required(VERSION 3.20)
project(model_infer LANGUAGES C CXX)
# 源码为 UTF-8，强制 MSVC 按 UTF-8 解析，避免 C4819 与中文日志乱码
if(MSVC)
    add_compile_options(/utf-8)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# 针对 Quadro RTX 4000
set(CMAKE_CUDA_ARCHITECTURES 75)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math")
# 配置路径
set(TENSORRT_ROOT "D:/AIforAO/TensorRT-8.6.1.6/TensorRT-8.6.1.6")
set(CUDA_ROOT "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8")
# 头文件
include_directories(
      ${TENSORRT_ROOT}/include
      ${CUDA_ROOT}/include
)
# 库目录
link_directories(
      ${TENSORRT_ROOT}/lib
      ${CUDA_ROOT}/lib/x64
)
# 编译动态库DLL
add_library(model_infer SHARED
    tensorrt_infer.cpp
    model_dll.cpp
)
add_executable(api_tst api_tst.cpp)
# 链接库
target_link_libraries(model_infer nvinfer cudart)
# 让DLL和EXE都输出至build/bin目录
set_target_properties(model_infer api_tst PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
