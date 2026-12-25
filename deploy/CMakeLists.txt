cmake_minimum_required(VERSION 3.20)
project(model_infer LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Target: Quadro RTX 4000 (Turing, SM 75), TensorRT 8.6.1.
# No .cu sources are compiled here; CUDA is linked as a runtime dependency only.

set(TENSORRT_ROOT "" CACHE PATH "TensorRT 8.6.1 installation root")

set(_cuda_default "")
if(DEFINED ENV{CUDA_ROOT} AND NOT "$ENV{CUDA_ROOT}" STREQUAL "")
    set(_cuda_default "$ENV{CUDA_ROOT}")
elseif(WIN32)
    set(_cuda_default "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8")
elseif(EXISTS "/usr/local/cuda/include/cuda_runtime_api.h")
    set(_cuda_default "/usr/local/cuda")
else()
    set(_cuda_default "/usr/local/cuda")
endif()
set(CUDA_ROOT "${_cuda_default}" CACHE PATH "CUDA installation root")

if(NOT TENSORRT_ROOT AND DEFINED ENV{TENSORRT_ROOT})
    set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}")
endif()
if(NOT CUDA_ROOT AND DEFINED ENV{CUDA_ROOT})
    set(CUDA_ROOT "$ENV{CUDA_ROOT}")
endif()

if(MSVC)
    add_compile_options(/utf-8)
endif()

if(NOT EXISTS "${TENSORRT_ROOT}/include/NvInfer.h")
    message(FATAL_ERROR
        "Cannot find TensorRT headers. Set -DTENSORRT_ROOT to the TensorRT 8.6.1 root.")
endif()
if(NOT EXISTS "${CUDA_ROOT}/include/cuda_runtime_api.h")
    message(FATAL_ERROR
        "Cannot find CUDA headers. Set -DCUDA_ROOT to the CUDA installation root.")
endif()

find_library(NVINFER_LIBRARY nvinfer
    PATHS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib64" NO_DEFAULT_PATH)
find_library(CUDART_LIBRARY cudart
    PATHS "${CUDA_ROOT}/lib/x64"
          "${CUDA_ROOT}/lib64"
          "${CUDA_ROOT}/targets/x86_64-linux/lib"
    NO_DEFAULT_PATH)

if(NOT NVINFER_LIBRARY)
    message(FATAL_ERROR "Cannot find nvinfer library under ${TENSORRT_ROOT}/lib or ${TENSORRT_ROOT}/lib64")
endif()
if(NOT CUDART_LIBRARY)
    message(FATAL_ERROR
        "Cannot find cudart library under ${CUDA_ROOT}/{lib/x64,lib64,targets/x86_64-linux/lib}")
endif()

add_library(model_infer SHARED tensorrt_infer.cpp model_dll.cpp)
target_include_directories(model_infer PRIVATE
    "${TENSORRT_ROOT}/include" "${CUDA_ROOT}/include")
target_link_libraries(model_infer PRIVATE "${NVINFER_LIBRARY}" "${CUDART_LIBRARY}")

add_executable(api_tst api_tst.cpp)
target_include_directories(api_tst PRIVATE
    "${TENSORRT_ROOT}/include" "${CUDA_ROOT}/include")
target_link_libraries(api_tst PRIVATE model_infer "${CUDART_LIBRARY}")

add_executable(shack_tst shack_tst.cpp)
target_include_directories(shack_tst PRIVATE
    "${TENSORRT_ROOT}/include" "${CUDA_ROOT}/include")
target_link_libraries(shack_tst PRIVATE model_infer "${CUDART_LIBRARY}")

set_target_properties(model_infer api_tst shack_tst PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
