// Shack-Hartmann 子孔径阵列图像去噪补全验证程序（纯 STL，无 OpenCV / std::filesystem）
//   shack_tst <engine> <input_file> [img_scale=0自动] [iters=20]
//
// 支持输入格式（按文件头自动识别）：
//   - BMP : 8-bit 灰度、未压缩（bottom-up 自动翻转，行 4 字节对齐）
//   - PGM : P5 二进制灰度，maxval <= 255 为 8-bit，maxval > 255 为 16-bit 大端
//   - RAW : 无头原始数据，文件大小 == W*H 视为 uint8，== 2*W*H 视为 uint16 小端
//
// 输出（写在输入文件同目录、去扩展名后加后缀）：
//   <stem>_restored.pgm  : 16-bit 大端 PGM（clamp(out,0,1)*65535）
//   <stem>_restored.f32  : float32 原始数组（H*W 个 float，小端/x86 原生）
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "model_api.h"

namespace {

unsigned int rd_u32le(const unsigned char* p) {
    return static_cast<unsigned int>(p[0]) |
           (static_cast<unsigned int>(p[1]) << 8) |
           (static_cast<unsigned int>(p[2]) << 16) |
           (static_cast<unsigned int>(p[3]) << 24);
}

bool load_bmp(const std::string& path, int W, int H,
              std::vector<unsigned char>& px, std::vector<unsigned short>& px16) {
    std::ifstream f(path.c_str(), std::ios::binary);
    unsigned char hd[54];
    if (!f.read(reinterpret_cast<char*>(hd), 54)) return false;
    const unsigned off = rd_u32le(hd + 10);
    const int w = static_cast<int>(rd_u32le(hd + 18));
    const int h = static_cast<int>(rd_u32le(hd + 22));
    if (hd[0] != 'B' || hd[1] != 'M' || hd[28] != 8 || hd[29] != 0 || hd[30] != 0) return false;
    if (w != W || (h != H && h != -H)) return false;
    const int stride = (W + 3) & ~3;                                // BMP 行按 4 字节对齐
    px.resize(static_cast<size_t>(W) * H);
    px16.clear();
    for (int y = 0; y < H; ++y) {
        f.seekg(static_cast<std::streamoff>(off + static_cast<size_t>(stride) * (h > 0 ? H - 1 - y : y)));
        f.read(reinterpret_cast<char*>(&px[static_cast<size_t>(y) * W]), W);
        if (f.gcount() != W) return false;
    }
    return true;
}

// 读取 P5 头中的下一个 token（跳过空白与 # 注释）
bool pgm_next_token(std::ifstream& f, std::string& tok) {
    tok.clear();
    char c = 0;
    while (f.get(c)) {
        if (c == '#') {
            std::string line;
            std::getline(f, line);
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        tok.push_back(c);
        break;
    }
    if (tok.empty()) return false;
    while (f.get(c)) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            // P5 规范头后以单个空白结束；兼容 Windows CRLF
            if (c == '\r') {
                if (f.peek() == '\n') f.get(c);
            }
            return true;
        }
        tok.push_back(c);
    }
    return false;
}

bool load_pgm(const std::string& path, int W, int H, int* maxval_out,
              std::vector<unsigned char>& px, std::vector<unsigned short>& px16) {
    std::ifstream f(path.c_str(), std::ios::binary);
    std::string magic, sw, sh, smax;
    if (!pgm_next_token(f, magic) || magic != "P5") return false;
    if (!pgm_next_token(f, sw) || !pgm_next_token(f, sh) || !pgm_next_token(f, smax)) return false;
    const int w = std::atoi(sw.c_str());
    const int h = std::atoi(sh.c_str());
    const int maxval = std::atoi(smax.c_str());
    if (w != W || h != H || maxval <= 0 || maxval > 65535) return false;
    *maxval_out = maxval;

    const size_t n = static_cast<size_t>(W) * H;
    if (maxval < 256) {
        px.resize(n);
        px16.clear();
        f.read(reinterpret_cast<char*>(px.data()), static_cast<std::streamsize>(n));
        return static_cast<size_t>(f.gcount()) == n;
    } else {
        std::vector<unsigned char> buf(n * 2);
        px16.resize(n);
        px.clear();
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (static_cast<size_t>(f.gcount()) != buf.size()) return false;
        for (size_t i = 0; i < n; ++i) {
            px16[i] = static_cast<unsigned short>((buf[2 * i] << 8) | buf[2 * i + 1]);  // 大端
        }
        return true;
    }
}

bool load_raw(const std::string& path, int W, int H,
              std::vector<unsigned char>& px, std::vector<unsigned short>& px16) {
    std::ifstream f(path.c_str(), std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize bytes = f.tellg();
    f.seekg(0, std::ios::beg);
    const size_t n = static_cast<size_t>(W) * H;
    px.clear();
    px16.clear();
    if (bytes == static_cast<std::streamsize>(n)) {
        px.resize(n);
        f.read(reinterpret_cast<char*>(px.data()), bytes);
        return static_cast<std::streamsize>(f.gcount()) == bytes;
    }
    if (bytes == static_cast<std::streamsize>(n * 2)) {
        std::vector<unsigned char> buf(n * 2);
        px16.resize(n);
        f.read(reinterpret_cast<char*>(buf.data()), bytes);
        if (static_cast<std::streamsize>(f.gcount()) != bytes) return false;
        for (size_t i = 0; i < n; ++i) {
            px16[i] = static_cast<unsigned short>(buf[2 * i] | (buf[2 * i + 1] << 8));  // 小端
        }
        return true;
    }
    printf("!!! raw 文件字节数 %lld 与 W*H=%zu 或 2*W*H=%zu 均不符\n",
           static_cast<long long>(bytes), n, n * 2);
    return false;
}

bool save_pgm16(const std::string& path, int W, int H, const std::vector<float>& img) {
    std::ofstream f(path.c_str(), std::ios::binary);
    if (!f) return false;
    const std::string header = "P5\n" + std::to_string(W) + " " + std::to_string(H) + "\n65535\n";
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    std::vector<unsigned char> buf(static_cast<size_t>(W) * H * 2);
    for (size_t i = 0; i < static_cast<size_t>(W) * H; ++i) {
        float v = img[i];
        if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        const unsigned short q = static_cast<unsigned short>(v * 65535.0f + 0.5f);
        buf[2 * i] = static_cast<unsigned char>((q >> 8) & 0xFF);
        buf[2 * i + 1] = static_cast<unsigned char>(q & 0xFF);
    }
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return f.good();
}

bool save_f32(const std::string& path, const std::vector<float>& img) {
    std::ofstream f(path.c_str(), std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(img.data()),
            static_cast<std::streamsize>(img.size() * sizeof(float)));
    return f.good();
}

std::string strip_ext(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash))
        return path;
    return path.substr(0, dot);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("usage: %s <engine> <input_file(.bmp/.pgm/.raw)> [img_scale=0(auto)] [iters=20]\n", argv[0]);
        return 1;
    }
    const std::string input_path = argv[2];
    const float img_scale = argc > 3 ? static_cast<float>(std::atof(argv[3])) : 0.0f;
    const int iters = argc > 4 ? std::max(1, std::atoi(argv[4])) : 20;

    void* model = Model_Init(argv[1]);
    if (!model) {
        printf("!!! load engine failed: %s\n", argv[1]);
        return 1;
    }

    const int kind = Model_GetModelKind(model);
    if (kind != 1) {
        printf("!!! Model_GetModelKind = %d，期望 1（Shack 图像模型）。"
               "斜率 engine 请用 api_tst，本程序只测 --task shack 导出的 engine。\n", kind);
        Model_Release(model);
        return 2;
    }

    int c = 0, H = 0, W = 0;
    const int in_size = Model_GetInputInfo(model, &c, &H, &W);
    const int out_size = Model_GetOutputSize(model);
    if (c != 1 || in_size != H * W || out_size != H * W || H <= 0 || W <= 0) {
        printf("!!! engine 尺寸异常: C=%d H=%d W=%d in=%d out=%d\n", c, H, W, in_size, out_size);
        Model_Release(model);
        return 2;
    }
    printf(">>> model kind = %d (shack image), input %dx%d, output %d floats\n", kind, W, H, out_size);

    // 先看文件头判断格式
    std::ifstream probe(input_path.c_str(), std::ios::binary);
    char magic[2] = {0, 0};
    probe.read(magic, 2);
    probe.close();
    if (!probe.good() && !probe.eof()) {
        printf("!!! cannot open input: %s\n", input_path.c_str());
        Model_Release(model);
        return 1;
    }

    std::vector<unsigned char> px8;
    std::vector<unsigned short> px16;
    bool is16 = false;
    bool ok = false;
    int pgm_maxval = 0;

    if (magic[0] == 'B' && magic[1] == 'M') {
        ok = load_bmp(input_path, W, H, px8, px16);
        if (!ok) printf("!!! BMP 读取失败（需 8-bit 未压缩灰度 BMP 且尺寸为 %dx%d）\n", W, H);
    } else if (magic[0] == 'P' && magic[1] == '5') {
        ok = load_pgm(input_path, W, H, &pgm_maxval, px8, px16);
        is16 = ok && !px16.empty();
        if (!ok) printf("!!! PGM 读取失败（需 P5 格式且尺寸为 %dx%d）\n", W, H);
    } else {
        ok = load_raw(input_path, W, H, px8, px16);
        is16 = ok && !px16.empty();
    }
    if (!ok) {
        Model_Release(model);
        return 1;
    }

    float eff_scale = img_scale;
    if (eff_scale <= 0.0f) {
        if (!is16) {
            eff_scale = 255.0f;
            if (pgm_maxval > 0 && pgm_maxval != 255) {
                printf("    提示：PGM maxval=%d，默认按 8-bit /255 归一化；如需 /maxval 请显式传 img_scale=%d\n",
                       pgm_maxval, pgm_maxval);
            }
        } else {
            eff_scale = 65535.0f;
            if (pgm_maxval > 0 && pgm_maxval != 65535) {
                printf("    提示：PGM maxval=%d，默认按 16-bit /65535 归一化；如需 /maxval 请显式传 img_scale=%d\n",
                       pgm_maxval, pgm_maxval);
            }
        }
    }

    std::vector<float> out(out_size, 0.0f);
    auto run_once = [&]() -> int {
        if (is16) return Model_InferShackU16(model, px16.data(), out.data(), out_size, img_scale);
        return Model_InferShackU8(model, px8.data(), out.data(), out_size, img_scale);
    };

    // 预热 3 次
    for (int i = 0; i < 3; ++i) {
        const int ret = run_once();
        if (ret != out_size) {
            printf("!!! warmup infer failed (ret=%d, expect=%d)\n", ret, out_size);
            Model_Release(model);
            return 3;
        }
    }

    double total_ms = 0.0, min_ms = 1e30, max_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const int ret = run_once();
        const auto t1 = std::chrono::steady_clock::now();
        if (ret != out_size) {
            printf("!!! infer failed at iter %d (ret=%d)\n", i, ret);
            Model_Release(model);
            return 3;
        }
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        total_ms += ms;
        min_ms = std::min(min_ms, ms);
        max_ms = std::max(max_ms, ms);
    }

    double sum = 0.0, vmin = 1e30, vmax = -1e30;
    int nonfinite = 0;
    for (int i = 0; i < out_size; ++i) {
        const float v = out[i];
        if (!std::isfinite(v)) { ++nonfinite; continue; }
        sum += v;
        vmin = std::min(vmin, static_cast<double>(v));
        vmax = std::max(vmax, static_cast<double>(v));
    }
    printf(">>> 输入类型: %s, img_scale=%.1f (raw/scale), 不做质心归中\n",
           is16 ? "16-bit" : "8-bit", eff_scale);
    printf(">>> 推理耗时 (%d iters, 含预处理/拷贝): avg %.3f ms, min %.3f ms, max %.3f ms\n",
           iters, total_ms / iters, min_ms, max_ms);
    printf(">>> 输出统计: min=%.6f mean=%.6f max=%.6f, NaN/Inf=%d%s\n",
           vmin, sum / out_size, vmax, nonfinite, nonfinite ? "  !!! NaN/Inf" : "");

    const std::string stem = strip_ext(input_path) + "_restored";
    const std::string pgm_path = stem + ".pgm";
    const std::string f32_path = stem + ".f32";
    const bool w1 = save_pgm16(pgm_path, W, H, out);
    const bool w2 = save_f32(f32_path, out);
    printf(">>> 写出: %s %s\n    %s %s\n",
           w1 ? "OK" : "FAIL", pgm_path.c_str(),
           w2 ? "OK" : "FAIL", f32_path.c_str());

    Model_Release(model);
    return (nonfinite == 0 && w1 && w2) ? 0 : 4;
}
