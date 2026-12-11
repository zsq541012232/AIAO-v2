// ---------------------------------------------------------------------------
// 推理接口示例程序：加载 engine，用随机数据跑 N 次，统计延迟。
//
//   Windows : api_tst.exe D:/AIforAO/deploy/model.engine 200
//   Linux   : ./api_tst weights/hartmann.engine 200
//
// 只演示接口用法与延迟；真实调用请把 img_if / img_podf 换成相机读数
// （row-major，长度 height*width 的 unsigned char 数组，8-bit 原始读数未缩放）。
// ---------------------------------------------------------------------------
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "model_api.h"

int main(int argc, char** argv) {
    const std::string engine_path =
        (argc > 1) ? argv[1] : "weights/hartmann.engine";
    const int num_test = (argc > 2) ? std::atoi(argv[2]) : 200;
    const bool print_out = (argc > 3) && std::strcmp(argv[3], "--print") == 0;

    printf(">>> loading engine: %s\n", engine_path.c_str());
    void* model = Model_Init(engine_path.c_str());
    if (!model) {
        fprintf(stderr, "!!! fail to load engine\n");
        return 1;
    }

    int in_c = 0, in_h = 0, in_w = 0;
    const int in_size = Model_GetInputInfo(model, &in_c, &in_h, &in_w);
    const int out_size = Model_GetOutputSize(model);
    if (in_size <= 0 || out_size <= 0) {
        fprintf(stderr, "!!! fail to query model info\n");
        Model_Release(model);
        return 1;
    }
    printf(">>> input : C=%d H=%d W=%d (%d elements, %d bytes per image)\n",
           in_c, in_h, in_w, in_size, in_h * in_w);
    printf(">>> output: %d floats\n", out_size);

    const int plane = in_h * in_w;
    std::vector<unsigned char> img_if(plane), img_podf(plane);
    std::vector<float> pred(out_size);

    // 预热：首次调用含 engine 首次调度开销，不计入统计
    for (int w = 0; w < 20; ++w) {
        Model_Infer(model, img_if.data(), img_podf.data(), pred.data(), out_size);
    }

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 255);   // 模拟 8-bit 读数
    std::vector<double> ms;
    ms.reserve(num_test);

    for (int i = 0; i < num_test; ++i) {
        for (int j = 0; j < plane; ++j) {
            img_if[j] = static_cast<unsigned char>(dist(rng));
            img_podf[j] = static_cast<unsigned char>(dist(rng));
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int n = Model_Infer(model, img_if.data(), img_podf.data(),
                                  pred.data(), out_size);
        const auto t1 = std::chrono::steady_clock::now();
        if (n != out_size) {
            fprintf(stderr, "!!! infer failed at iter %d (ret=%d)\n", i, n);
            Model_Release(model);
            return 1;
        }
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        if (print_out && i < 3) {
            printf("  sample %d  slope[0]=(%.5f, %.5f)  slope[147]=(%.5f, %.5f)\n",
                   i, pred[0], pred[1], pred[out_size - 2], pred[out_size - 1]);
        }
    }

    std::sort(ms.begin(), ms.end());
    const double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size();
    printf(">>> %d runs  mean=%.3f ms  median=%.3f ms  min=%.3f ms  p99=%.3f ms\n",
           num_test, mean, ms[ms.size() / 2], ms.front(),
           ms[static_cast<size_t>(ms.size() * 0.99)]);

    Model_Release(model);
    return 0;
}
