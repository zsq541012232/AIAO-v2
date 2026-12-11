cmake_minimum_required(VERSION 3.20)
project(model_infer LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# 针对 Quadro RTX 4000
set(CMAKE_CUDA_ARCHITECTURES 75)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math")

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
