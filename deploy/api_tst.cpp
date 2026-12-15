// ---------------------------------------------------------------------------
// 推理接口测试程序。
//
//   1) 真实数据（--data）：读取目录里成对的 PSF 图像逐对推理，统计延迟；
//      同目录下存在 HSSlop{idx}.txt 时与标签对比误差。
//   2) 随机数据（默认）：只验证接口用法与延迟。
//
//   Windows : api_tst.exe D:/AIforAO/deploy/model.engine --data D:/dataset/hartmann --print
//             api_tst.exe D:/AIforAO/deploy/model.engine 200
//   Linux   : ./api_tst weights/hartmann.engine --data ../dataset/hartmann
//
// 数据目录约定（与 datasets/hartmann.py 一致，扩展名换成下面支持的格式）：
//     IFimg{idx}.bmp|.raw|.bin|.pgm    在焦 PSF
//     DFimg{idx}.bmp|.raw|.bin|.pgm    离焦 PSF
//     HSSlop{idx}.txt                  斜率标签，每行一个数，共 296 个（可选）
//
// 图像格式（零依赖，不引入 OpenCV）：
//     .bmp        : 未压缩（BI_RGB）8 / 24 / 32 bit，bottom-up 自动翻转成
//                   top-down，彩色按 PIL convert("L") 的权重转灰度
//     .raw / .bin : 原始 8-bit 灰度读数，row-major，文件大小必须等于 H*W 字节
//     .pgm        : 二进制 P5，maxval <= 255
//   尺寸必须等于 engine 输入尺寸（256x256），不符的样本打印原因后跳过。
//   jpg / png 等压缩格式先转成 raw，转换脚本见 deploy/README.md。
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#include "model_api.h"

namespace fs = std::filesystem;

namespace {

// ---------------------------------------------------------------------------
// 文件读取
// ---------------------------------------------------------------------------
bool read_file_bytes(const fs::path& p, std::vector<unsigned char>& buf) {
    std::ifstream f(p, std::ios::binary);
    if (!f.is_open()) return false;
    f.seekg(0, std::ios::end);
    const std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    if (size < 0) return false;
    buf.resize(static_cast<size_t>(size));
    f.read(reinterpret_cast<char*>(buf.data()), size);
    return f.gcount() == size;
}

// 二进制 PGM（P5），8-bit
bool read_pgm(const fs::path& p, std::vector<unsigned char>& pixels,
              int& w, int& h) {
    std::ifstream f(p, std::ios::binary);
    if (!f.is_open()) return false;
    std::string magic;
    int maxval = 0;
    f >> magic >> w >> h >> maxval;
    if (!f || magic != "P5" || w <= 0 || h <= 0 || maxval <= 0 || maxval > 255)
        return false;
    f.get();                      // 头部与像素数据之间的那个空白字符
    std::vector<unsigned char> buf(static_cast<size_t>(w) * static_cast<size_t>(h));
    f.read(reinterpret_cast<char*>(buf.data()),
           static_cast<std::streamsize>(buf.size()));
    if (f.gcount() != static_cast<std::streamsize>(buf.size())) return false;
    pixels.swap(buf);
    return true;
}

// ---------------------------------------------------------------------------
// BMP（未压缩 BI_RGB，8 / 24 / 32 bit）→ 8-bit 灰度，top-down row-major
// ---------------------------------------------------------------------------
unsigned read_u16(const unsigned char* p) {
    return static_cast<unsigned>(p[0]) | (static_cast<unsigned>(p[1]) << 8);
}

unsigned read_u32(const unsigned char* p) {
    return static_cast<unsigned>(p[0]) | (static_cast<unsigned>(p[1]) << 8) |
           (static_cast<unsigned>(p[2]) << 16) |
           (static_cast<unsigned>(p[3]) << 24);
}

int read_i32(const unsigned char* p) { return static_cast<int>(read_u32(p)); }

bool read_bmp(const fs::path& p, std::vector<unsigned char>& pixels,
              int& w, int& h, std::string& why) {
    std::vector<unsigned char> buf;
    if (!read_file_bytes(p, buf)) {
        why = "无法读取文件";
        return false;
    }
    if (buf.size() < 54 || buf[0] != 'B' || buf[1] != 'M') {
        why = "不是 BMP 文件";
        return false;
    }
    const unsigned off_bits = read_u32(&buf[10]);
    const unsigned info_size = read_u32(&buf[14]);
    if (info_size < 40) {
        why = "不支持的 DIB 头（需 BITMAPINFOHEADER 及以上）";
        return false;
    }

    const int width = read_i32(&buf[18]);
    const int raw_height = read_i32(&buf[22]);      // 负数表示 top-down
    const unsigned bpp = read_u16(&buf[28]);
    const unsigned compression = read_u32(&buf[30]);
    unsigned clr_used = read_u32(&buf[46]);

    if (width <= 0 || raw_height == 0) {
        why = "BMP 宽高非法";
        return false;
    }
    if (compression != 0) {
        why = "仅支持未压缩 BMP（BI_RGB）";
        return false;
    }
    if (bpp != 8 && bpp != 24 && bpp != 32) {
        why = "仅支持 8 / 24 / 32 bit BMP，实际 " + std::to_string(bpp) + " bit";
        return false;
    }

    const int height = raw_height < 0 ? -raw_height : raw_height;
    const bool bottom_up = raw_height > 0;
    const size_t stride = (static_cast<size_t>(width) * bpp + 31) / 32 * 4;
    if (static_cast<size_t>(off_bits) + stride * static_cast<size_t>(height) >
        buf.size()) {
        why = "BMP 像素数据不完整";
        return false;
    }

    const unsigned char* data = buf.data() + off_bits;
    const unsigned char* pal = buf.data() + 14 + info_size;
    if (bpp == 8) {
        if (clr_used == 0) clr_used = 256;
        if (14 + static_cast<size_t>(info_size) +
                static_cast<size_t>(clr_used) * 4 > buf.size()) {
            why = "BMP 调色板不完整";
            return false;
        }
    }

    std::vector<unsigned char> out(static_cast<size_t>(width) *
                                   static_cast<size_t>(height));
    for (int y = 0; y < height; ++y) {
        const size_t src_row = static_cast<size_t>(bottom_up ? height - 1 - y : y);
        const unsigned char* row = data + stride * src_row;
        unsigned char* dst = out.data() + static_cast<size_t>(width) *
                                            static_cast<size_t>(y);
        for (int x = 0; x < width; ++x) {
            unsigned char r = 0, g = 0, b = 0;
            if (bpp == 8) {
                const unsigned idx = row[x];
                if (idx >= clr_used) {
                    why = "BMP 调色板索引越界";
                    return false;
                }
                const unsigned char* e = pal + idx * 4;   // B G R A
                b = e[0];
                g = e[1];
                r = e[2];
            } else {
                const unsigned char* px = row + static_cast<size_t>(x) * (bpp / 8);
                b = px[0];
                g = px[1];
                r = px[2];
            }
            // 与训练侧 PIL convert("L") 相同的 ITU-R 601-2 权重
            dst[x] = static_cast<unsigned char>(0.299 * r + 0.587 * g + 0.114 * b +
                                                0.5);
        }
    }
    pixels.swap(out);
    w = width;
    h = height;
    return true;
}

// 读入单幅 8-bit 灰度图；尺寸不是 expect_w x expect_h 时返回 false 并给出原因
bool load_image_8bit(const fs::path& p, int expect_w, int expect_h,
                     std::vector<unsigned char>& out, std::string& why) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    const size_t plane = static_cast<size_t>(expect_w) * static_cast<size_t>(expect_h);

    const bool sized = (ext == ".bmp" || ext == ".pgm");
    if (sized) {
        int w = 0, h = 0;
        std::vector<unsigned char> px;
        const bool ok = (ext == ".bmp") ? read_bmp(p, px, w, h, why)
                                        : read_pgm(p, px, w, h);
        if (!ok) {
            if (ext == ".pgm") why = "PGM 解析失败（需二进制 P5，maxval <= 255）";
            return false;
        }
        if (w != expect_w || h != expect_h) {
            why = "尺寸 " + std::to_string(w) + "x" + std::to_string(h) +
                  " 与 engine 输入 " + std::to_string(expect_w) + "x" +
                  std::to_string(expect_h) + " 不符";
            return false;
        }
        out.swap(px);
        return true;
    }

    std::vector<unsigned char> buf;
    if (!read_file_bytes(p, buf)) {
        why = "无法读取文件";
        return false;
    }
    if (buf.size() != plane) {
        why = "文件大小 " + std::to_string(buf.size()) + " 字节 != H*W = " +
              std::to_string(plane) + " 字节";
        return false;
    }
    out.swap(buf);
    return true;
}

// 标签：空白分隔的浮点数，个数必须是 expect_len
bool load_label(const fs::path& p, int expect_len, std::vector<float>& label) {
    std::ifstream f(p);
    if (!f.is_open()) return false;
    std::vector<float> v;
    float x = 0.0f;
    while (f >> x) v.push_back(x);
    if (static_cast<int>(v.size()) != expect_len) return false;
    label.swap(v);
    return true;
}

// ---------------------------------------------------------------------------
// 数据目录扫描：IFimg{idx} / DFimg{idx} 成对收集
// ---------------------------------------------------------------------------
struct Pair {
    std::string idx;
    fs::path if_path;
    fs::path df_path;
};

bool all_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) {
        return std::isdigit(c) != 0;
    });
}

std::vector<Pair> collect_pairs(const fs::path& dir) {
    const char* const kExts[] = {".bmp", ".raw", ".bin", ".pgm"};
    const std::string kIf = "IFimg", kDf = "DFimg";

    std::map<std::string, fs::path> ifs, dfs;
    std::error_code ec;
    fs::directory_iterator it(dir, ec);
    if (ec) {
        fprintf(stderr, "!!! 无法遍历目录 %s: %s\n",
                dir.string().c_str(), ec.message().c_str());
        return {};
    }
    for (; it != fs::directory_iterator(); ++it) {
        std::error_code fec;
        if (!it->is_regular_file(fec) || fec) continue;
        const fs::path p = it->path();
        std::string ext = p.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (std::find(std::begin(kExts), std::end(kExts), ext) ==
            std::end(kExts))
            continue;

        const std::string stem = p.stem().string();
        if (stem.rfind(kIf, 0) == 0 && stem.size() > kIf.size())
            ifs[stem.substr(kIf.size())] = p;
        else if (stem.rfind(kDf, 0) == 0 && stem.size() > kDf.size())
            dfs[stem.substr(kDf.size())] = p;
    }

    std::vector<Pair> pairs;
    for (const auto& kv : ifs) {
        const auto found = dfs.find(kv.first);
        if (found != dfs.end()) pairs.push_back({kv.first, kv.second, found->second});
    }
    // 纯数字索引按数值排序（位数短的在前），否则按字典序
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
        const bool na = all_digits(a.idx), nb = all_digits(b.idx);
        if (na && nb && a.idx.size() != b.idx.size())
            return a.idx.size() < b.idx.size();
        return a.idx < b.idx;
    });
    return pairs;
}

// ---------------------------------------------------------------------------
// 延迟统计
// ---------------------------------------------------------------------------
double elapsed_ms(std::chrono::steady_clock::time_point t0,
                  std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void print_latency(std::vector<double> ms) {
    if (ms.empty()) return;
    std::sort(ms.begin(), ms.end());
    const double mean = std::accumulate(ms.begin(), ms.end(), 0.0) /
                        static_cast<double>(ms.size());
    printf(">>> %zu runs  mean=%.3f ms  median=%.3f ms  min=%.3f ms  p99=%.3f ms\n",
           ms.size(), mean, ms[ms.size() / 2], ms.front(),
           ms[static_cast<size_t>(ms.size() * 0.99)]);
}

// ---------------------------------------------------------------------------
// 模式 1：真实数据
// ---------------------------------------------------------------------------
int run_real_data(void* model, int in_h, int in_w, int out_size,
                  const std::string& data_dir, int max_samples, bool print_out) {
    std::error_code ec;
    if (!fs::is_directory(data_dir, ec)) {
        fprintf(stderr, "!!! 不是目录: %s\n", data_dir.c_str());
        return 1;
    }
    std::vector<Pair> pairs = collect_pairs(data_dir);
    if (pairs.empty()) {
        fprintf(stderr, "!!! %s 下没有成对的 IFimg{idx} / DFimg{idx}（.bmp/.raw/.bin/.pgm）\n",
                data_dir.c_str());
        return 1;
    }
    if (max_samples > 0 && static_cast<int>(pairs.size()) > max_samples)
        pairs.resize(static_cast<size_t>(max_samples));
    printf(">>> 数据目录: %s（%zu 对图像）\n", data_dir.c_str(), pairs.size());

    const int plane = in_h * in_w;
    std::vector<unsigned char> img_if(plane, 0), img_podf(plane, 0);
    std::vector<float> pred(static_cast<size_t>(out_size), 0.0f);
    std::vector<float> label(static_cast<size_t>(out_size), 0.0f);

    // 预热：首次调用含 engine 首次调度开销，不计入统计
    for (int w = 0; w < 20; ++w)
        Model_Infer(model, img_if.data(), img_podf.data(), pred.data(), out_size);

    int ran = 0, skipped = 0, with_label = 0, nonfinite = 0;
    long long n_elem = 0;
    double se_sum = 0.0, max_abs = 0.0;
    std::vector<double> ms;

    for (const Pair& pr : pairs) {
        std::string why;
        if (!load_image_8bit(pr.if_path, in_w, in_h, img_if, why)) {
            printf("[skip] %s: %s\n", pr.if_path.filename().string().c_str(),
                   why.c_str());
            ++skipped;
            continue;
        }
        if (!load_image_8bit(pr.df_path, in_w, in_h, img_podf, why)) {
            printf("[skip] %s: %s\n", pr.df_path.filename().string().c_str(),
                   why.c_str());
            ++skipped;
            continue;
        }

        const auto t0 = std::chrono::steady_clock::now();
        const int n = Model_Infer(model, img_if.data(), img_podf.data(),
                                  pred.data(), out_size);
        const auto t1 = std::chrono::steady_clock::now();
        if (n != out_size) {
            fprintf(stderr, "!!! infer failed on idx %s (ret=%d)\n",
                    pr.idx.c_str(), n);
            return 1;
        }
        ms.push_back(elapsed_ms(t0, t1));
        ++ran;

        const bool finite = std::all_of(pred.begin(), pred.end(),
                                        [](float v) { return std::isfinite(v); });
        if (!finite) {
            ++nonfinite;
            printf("[warn] idx %s: 输出含 NaN/Inf\n", pr.idx.c_str());
        }

        const fs::path lab_path = fs::path(data_dir) / ("HSSlop" + pr.idx + ".txt");
        bool has_label = false;
        double rmse = 0.0;
        if (fs::exists(lab_path, ec) && !ec) {
            if (load_label(lab_path, out_size, label)) {
                has_label = true;
            } else {
                printf("[warn] %s: 标签不是 %d 个数，跳过对比\n",
                       lab_path.filename().string().c_str(), out_size);
            }
        }
        if (has_label && finite) {
            double se = 0.0, mx = 0.0;
            for (int i = 0; i < out_size; ++i) {
                const double d = static_cast<double>(pred[i]) -
                                 static_cast<double>(label[i]);
                se += d * d;
                mx = std::max(mx, std::fabs(d));
            }
            rmse = std::sqrt(se / out_size);
            se_sum += se;
            n_elem += out_size;
            max_abs = std::max(max_abs, mx);
            ++with_label;
        }

        if (print_out) {
            printf("  idx %s  slope[0]=(%.5f, %.5f)  slope[last]=(%.5f, %.5f)",
                   pr.idx.c_str(), pred[0], pred[1],
                   pred[out_size - 2], pred[out_size - 1]);
            if (has_label && finite) printf("  RMSE=%.6f", rmse);
            printf("\n");
        }
    }

    if (ms.empty()) {
        fprintf(stderr, "!!! 没有可用样本（全部被跳过）\n");
        return 1;
    }
    printf(">>> 推理 %d 个样本，跳过 %d 个\n", ran, skipped);
    print_latency(ms);
    if (with_label > 0) {
        printf(">>> 精度（%d 个有标签样本）: RMSE=%.6f  max|err|=%.6f\n",
               with_label, std::sqrt(se_sum / static_cast<double>(n_elem)),
               max_abs);
    } else {
        printf(">>> 未找到可用的 HSSlop{idx}.txt 标签，跳过精度对比\n");
    }
    if (nonfinite > 0)
        printf("!!! %d 个样本输出含 NaN/Inf\n", nonfinite);
    return 0;
}

// ---------------------------------------------------------------------------
// 模式 2：随机数据（只测接口与延迟）
// ---------------------------------------------------------------------------
int run_random(void* model, int in_h, int in_w, int out_size, int num_test,
               bool print_out) {
    const int plane = in_h * in_w;
    std::vector<unsigned char> img_if(static_cast<size_t>(plane), 0);
    std::vector<unsigned char> img_podf(static_cast<size_t>(plane), 0);
    std::vector<float> pred(static_cast<size_t>(out_size), 0.0f);

    // 预热：首次调用含 engine 首次调度开销，不计入统计
    for (int w = 0; w < 20; ++w)
        Model_Infer(model, img_if.data(), img_podf.data(), pred.data(), out_size);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 255);   // 模拟 8-bit 读数
    std::vector<double> ms;
    ms.reserve(static_cast<size_t>(num_test));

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
            return 1;
        }
        ms.push_back(elapsed_ms(t0, t1));

        if (print_out && i < 3) {
            printf("  sample %d  slope[0]=(%.5f, %.5f)  slope[last]=(%.5f, %.5f)\n",
                   i, pred[0], pred[1], pred[out_size - 2], pred[out_size - 1]);
        }
    }

    print_latency(ms);
    return 0;
}

void print_usage(const char* prog) {
    printf("usage: %s <engine> [--data <dir>] [--max N] [--print]\n"
           "  <engine>      engine 文件路径（默认 weights/hartmann.engine）\n"
           "  --data <dir>  真实数据目录：IFimg{idx}/DFimg{idx} (.bmp/.raw/.bin/.pgm)，\n"
           "                有 HSSlop{idx}.txt 时对比误差；不给则用随机数据测延迟\n"
           "  --max N       真实数据模式下最多跑前 N 对\n"
           "  --print       打印每个样本的斜率（真实数据）/ 前 3 次结果（随机数据）\n"
           "  兼容旧用法：%s <engine> [num_test] [--print]\n",
           prog, prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::string engine_path;
    std::string data_dir;
    int num_test = 200;
    int max_samples = 0;
    bool print_out = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--data" && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (a == "--max" && i + 1 < argc) {
            max_samples = std::atoi(argv[++i]);
        } else if (a == "--print") {
            print_out = true;
        } else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (engine_path.empty()) {
            engine_path = a;
        } else {
            num_test = std::atoi(a.c_str());   // 兼容旧用法：api_tst engine 200
        }
    }
    if (engine_path.empty()) engine_path = "weights/hartmann.engine";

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

    const int ret = data_dir.empty()
        ? run_random(model, in_h, in_w, out_size, num_test, print_out)
        : run_real_data(model, in_h, in_w, out_size, data_dir, max_samples,
                        print_out);

    Model_Release(model);
    return ret;
}
