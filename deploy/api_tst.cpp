// 真实数据验证：读 8-bit 灰度 BMP（IFimg{idx}.bmp / DFimg{idx}.bmp）→ 推理 → 打印斜率
//   api_tst.exe <engine> <数据目录> [起始索引=1] [样本数=10]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "model_api.h"

// 读 8-bit 灰度 BMP（未压缩、调色板为恒等灰度）到 px（top-down，W*H 字节）
static bool load_bmp(const char* path, int W, int H, std::vector<unsigned char>& px) {
    std::ifstream f(path, std::ios::binary);
    unsigned char hd[54];
    if (!f.read(reinterpret_cast<char*>(hd), 54)) return false;
    const unsigned off = hd[10] | hd[11] << 8 | hd[12] << 16 | (unsigned)hd[13] << 24;
    const int w = (int)(hd[18] | hd[19] << 8 | hd[20] << 16 | (unsigned)hd[21] << 24);
    const int h = (int)(hd[22] | hd[23] << 8 | hd[24] << 16 | (unsigned)hd[25] << 24);
    if (hd[0] != 'B' || hd[1] != 'M' || hd[28] != 8 || hd[29] != 0 || hd[30] != 0) return false;
    if (w != W || (h != H && h != -H)) return false;
    const int stride = (W + 3) & ~3;                                // BMP 行按 4 字节对齐
    px.resize((size_t)W * H);
    for (int y = 0; y < H; ++y) {
        f.seekg(off + (size_t)stride * (h > 0 ? H - 1 - y : y));     // h>0 时自下而上存储
        f.read(reinterpret_cast<char*>(&px[(size_t)y * W]), W);
    }
    return f.good();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("usage: %s <engine> <data_dir> [start=1] [count=10]\n", argv[0]);
        return 1;
    }
    const int start = argc > 3 ? std::atoi(argv[3]) : 1;
    const int count = argc > 4 ? std::atoi(argv[4]) : 10;

    void* model = Model_Init(argv[1]);
    if (!model) {
        printf("!!! load engine failed: %s\n", argv[1]);
        return 1;
    }
    int c = 0, H = 0, W = 0;
    Model_GetInputInfo(model, &c, &H, &W);
    const int out_size = Model_GetOutputSize(model);
    printf(">>> input %dx%d, output %d\n", W, H, out_size);

    std::vector<unsigned char> img_if((size_t)H * W), img_df((size_t)H * W);
    std::vector<float> pred(out_size);
    char path[512];
    for (int i = start; i < start + count; ++i) {
        std::snprintf(path, sizeof path, "%s/IFimg%d.bmp", argv[2], i);
        if (!load_bmp(path, W, H, img_if)) { printf("[skip] %s\n", path); continue; }
        std::snprintf(path, sizeof path, "%s/DFimg%d.bmp", argv[2], i);
        if (!load_bmp(path, W, H, img_df)) { printf("[skip] %s\n", path); continue; }

        const int n = Model_Infer(model, img_if.data(), img_df.data(), pred.data(), out_size);
        if (n != out_size) { printf("!!! infer failed (ret=%d)\n", n); break; }

        bool finite = true;
        for (int k = 0; k < out_size; ++k) finite = finite && std::isfinite(pred[k]);
        printf("idx %d  slope[0]=(%.5f, %.5f)  slope[last]=(%.5f, %.5f)%s\n", i,
               pred[0], pred[1], pred[out_size - 2], pred[out_size - 1],
               finite ? "" : "  !!! NaN/Inf");
    }
    Model_Release(model);
    return 0;
}
