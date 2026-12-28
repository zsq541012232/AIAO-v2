// C++ sidecar 与预处理对拍测试驱动（配合 tests/cpp_stubs 在 CPU 上运行）。
// 桩引擎把预处理后的 input_host_ 原样拷贝到 output，从而可直接对拍 Python 预处理结果。
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "model_api.h"
#include "NvInfer.h"

namespace {

bool g_is_shack = false;

struct FakeContext : public nvinfer1::IExecutionContext {
    bool enqueueV2(void* const* bindings, void* /*stream*/, void* /*flags*/) override {
        // slope: input [1,2,32,32] -> output [1, 2048]；shack: [1,1,16,16] -> [1,1,16,16]
        const size_t n_floats = g_is_shack ? (16u * 16u) : (2u * 32u * 32u);
        std::memcpy(bindings[1], bindings[0], n_floats * sizeof(float));
        return true;
    }
};

struct FakeEngine : public nvinfer1::ICudaEngine {
    int32_t getNbBindings() const override { return 2; }
    int32_t getBindingIndex(const char* name) const override {
        return std::strcmp(name, "input") == 0 ? 0 : (std::strcmp(name, "output") == 0 ? 1 : -1);
    }
    bool bindingIsInput(int32_t idx) const override { return idx == 0; }
    nvinfer1::Dims getBindingDimensions(int32_t idx) const override {
        nvinfer1::Dims d;
        d.nbDims = (idx == 1 && !g_is_shack) ? 2 : 4;
        if (g_is_shack) {
            d.d[0] = 1; d.d[1] = 1; d.d[2] = 16; d.d[3] = 16;
        } else {
            d.d[0] = 1; d.d[1] = 2; d.d[2] = 32; d.d[3] = 32;
            if (idx == 1) d.d[1] = 2048;
        }
        return d;
    }
    nvinfer1::IExecutionContext* createExecutionContext() override { return new FakeContext(); }
};

class FakeRuntime : public nvinfer1::IRuntime {
public:
    explicit FakeRuntime(bool is_shack) { g_is_shack = is_shack; }
    nvinfer1::ICudaEngine* deserializeCudaEngine(const void*, size_t) override {
        return new FakeEngine();
    }
};

bool readU8(const char* path, std::vector<unsigned char>& v, size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    v.resize(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n));
    return static_cast<bool>(f);
}

bool writeF32(const char* path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    return static_cast<bool>(f);
}

}  // namespace

nvinfer1::IRuntime* nvinfer1::createInferRuntime(ILogger&) {
    // 由命令行参数设置 g_is_shack（main 在 loadEngine 前构造）
    return new FakeRuntime(g_is_shack);
}

int main(int argc, char** argv) {
    if (argc < 3) return 10;
    const std::string cmd = argv[1];
    const std::string engine_path = argv[2];
    g_is_shack = engine_path.find("shack") != std::string::npos;

    if (cmd == "probe") {
        void* h = Model_Init(engine_path.c_str());
        if (!h) {
            printf("INIT_FAIL\n");
            return 2;
        }
        printf("kind=%d out=%d\n", Model_GetModelKind(h), Model_GetOutputSize(h));
        Model_Release(h);
        return 0;
    }

    if (cmd == "infer_s" && argc >= 7) {
        void* h = Model_Init(engine_path.c_str());
        if (!h) return 2;
        std::vector<unsigned char> a, b;
        if (!readU8(argv[3], a, 32u * 32u) || !readU8(argv[4], b, 32u * 32u)) return 3;
        const float scale = std::strtof(argv[5], nullptr);
        std::vector<float> out(static_cast<size_t>(Model_GetOutputSize(h)), 0.0f);
        int ret;
        if (scale > 0.0f) {
            ret = Model_InferEx(h, a.data(), b.data(), out.data(), static_cast<int>(out.size()), scale);
        } else {
            ret = Model_Infer(h, a.data(), b.data(), out.data(), static_cast<int>(out.size()));
        }
        Model_Release(h);
        if (ret != static_cast<int>(out.size()) || !writeF32(argv[6], out)) return 4;
        printf("OK %d\n", ret);
        return 0;
    }

    if (cmd == "infer_shack8" && argc >= 6) {
        void* h = Model_Init(engine_path.c_str());
        if (!h) return 2;
        std::vector<unsigned char> a;
        if (!readU8(argv[3], a, 16u * 16u)) return 3;
        const float scale = std::strtof(argv[4], nullptr);
        std::vector<float> out(static_cast<size_t>(Model_GetOutputSize(h)), 0.0f);
        int ret = Model_InferShackU8(h, a.data(), out.data(), static_cast<int>(out.size()), scale);
        Model_Release(h);
        if (ret != static_cast<int>(out.size()) || !writeF32(argv[5], out)) return 4;
        printf("OK %d\n", ret);
        return 0;
    }

    return 11;
}
