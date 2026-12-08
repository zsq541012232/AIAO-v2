cmake_minimum_required(VERSION 3.20)
project(model_infer LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# 目标显卡：NVIDIA RTX 4000 Ada Generation（Ada Lovelace，compute capability 8.9）
#   - CUDA 需 >= 11.8 才有 sm_89
#   - TensorRT 需 >= 8.6.1 才支持 Ada
# 换显卡时改这里：Turing(20xx/Quadro RTX 4000)=75，Ampere(30xx/A4000)=86
# ---------------------------------------------------------------------------
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

# ---------------------------------------------------------------------------
# 依赖路径：优先用 -D 传入，其次环境变量，最后常见安装位置
#   cmake -B build -DTENSORRT_ROOT=D:/AIforAO/TensorRT-8.6.1.6 \
#                    -DCUDA_ROOT="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8"
# ---------------------------------------------------------------------------
if(NOT DEFINED TENSORRT_ROOT)
  if(DEFINED ENV{TENSORRT_ROOT})
    set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}")
  elseif(WIN32)
    file(GLOB _TRT_CANDIDATES "C:/Program Files/NVIDIA Corporation/TensorRT*"
                             "D:/AIforAO/TensorRT*")
    list(GET _TRT_CANDIDATES 0 TENSORRT_ROOT)
  else()
    set(TENSORRT_ROOT "/usr/local/TensorRT")
  endif()
endif()

if(NOT DEFINED CUDA_ROOT)
  if(DEFINED ENV{CUDA_ROOT})
    set(CUDA_ROOT "$ENV{CUDA_ROOT}")
  elseif(WIN32)
    file(GLOB _CUDA_CANDIDATES "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v*")
    list(SORT _CUDA_CANDIDATES)
    list(GET _CUDA_CANDIDATES -1 CUDA_ROOT)   # 取版本号最大的
  else()
    set(CUDA_ROOT "/usr/local/cuda")
  endif()
endif()

message(STATUS "TENSORRT_ROOT = ${TENSORRT_ROOT}")
message(STATUS "CUDA_ROOT     = ${CUDA_ROOT}")
message(STATUS "CUDA arch     = ${CMAKE_CUDA_ARCHITECTURES}")

if(NOT EXISTS "${TENSORRT_ROOT}/include/NvInfer.h")
  message(FATAL_ERROR
    "找不到 ${TENSORRT_ROOT}/include/NvInfer.h\n"
    "请用 -DTENSORRT_ROOT=<TensorRT 解压目录> 指定")
endif()

include_directories(${TENSORRT_ROOT}/include)
link_directories(${TENSORRT_ROOT}/lib)
if(EXISTS "${CUDA_ROOT}/include")
  include_directories(${CUDA_ROOT}/include)
  link_directories(${CUDA_ROOT}/lib/x64 ${CUDA_ROOT}/lib64)
endif()

# ---------------------------------------------------------------------------
# 推理动态库
# ---------------------------------------------------------------------------
add_library(model_infer SHARED
    tensorrt_infer.cpp
    model_dll.cpp
)
target_link_libraries(model_infer nvinfer cudart)

# ---------------------------------------------------------------------------
# 示例 / 延迟测试程序
# ---------------------------------------------------------------------------
option(BUILD_TEST "编译 api_tst 示例程序" ON)
if(BUILD_TEST)
  add_executable(api_tst api_tst.cpp)
  target_link_libraries(api_tst model_infer)
  set_target_properties(api_tst PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()

# DLL 与 EXE 都输出到 build/bin
set_target_properties(model_infer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
