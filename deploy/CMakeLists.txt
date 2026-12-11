cmake_minimum_required(VERSION 3.20)
project(model_infer LANGUAGES C CXX)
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

add_library(model_infer SHARED
    tensorrt_infer.cpp
    model_dll.cpp
)
target_link_libraries(model_infer nvinfer cudart)
