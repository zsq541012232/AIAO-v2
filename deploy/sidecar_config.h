#pragma once
// ---------------------------------------------------------------------------
// 自包含的 TensorRT engine sidecar 配置读取（<engine 去扩展名>.config.json）。
//
// 只依赖 C++ 标准库，兼容 Windows MSVC / Linux GCC 离线构建，不依赖 nlohmann/json。
// 供 Model_Init / loadEngine 自动恢复训练侧的预处理参数，避免改参数后重编 C++。
// ---------------------------------------------------------------------------
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace aiao_sidecar {

struct JsonValue {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    const JsonValue* find(const std::string& key) const {
        if (type != Object) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    bool getBool(bool def) const { return type == Bool ? b : def; }
    double getNum(double def) const { return type == Number ? num : def; }
    std::string getStr(const std::string& def) const { return type == String ? str : def; }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s), pos_(0) {}

    bool parse(JsonValue& out) {
        skipWs();
        if (!parseValue(out, 0)) return false;
        skipWs();
        return pos_ == s_.size();
    }

private:
    const std::string& s_;
    size_t pos_;

    void skipWs() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool match(const char* lit) {
        size_t i = 0;
        while (lit[i]) {
            if (pos_ + i >= s_.size() || s_[pos_ + i] != lit[i]) return false;
            ++i;
        }
        pos_ += i;
        return true;
    }

    bool parseString(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= s_.size()) return false;
            char esc = s_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (pos_ + 4 > s_.size()) return false;
                    unsigned int code = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s_[pos_++];
                        code <<= 4;
                        if (h >= '0' && h <= '9') code |= (h - '0');
                        else if (h >= 'a' && h <= 'f') code |= (h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') code |= (h - 'A' + 10);
                        else return false;
                    }
                    if (code < 0x80) {
                        out.push_back(static_cast<char>(code));
                    } else if (code < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                    }
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    bool parseValue(JsonValue& out, int depth) {
        if (depth > 32) return false;
        skipWs();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '{') {
            ++pos_;
            out = JsonValue();
            out.type = JsonValue::Object;
            skipWs();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            while (pos_ < s_.size()) {
                skipWs();
                std::string key;
                if (!parseString(key)) return false;
                skipWs();
                if (pos_ >= s_.size() || s_[pos_] != ':') return false;
                ++pos_;
                JsonValue val;
                if (!parseValue(val, depth + 1)) return false;
                out.obj[key] = val;
                skipWs();
                if (pos_ >= s_.size()) return false;
                if (s_[pos_] == ',') { ++pos_; continue; }
                if (s_[pos_] == '}') { ++pos_; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++pos_;
            out = JsonValue();
            out.type = JsonValue::Array;
            skipWs();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            while (pos_ < s_.size()) {
                JsonValue val;
                if (!parseValue(val, depth + 1)) return false;
                out.arr.push_back(val);
                skipWs();
                if (pos_ >= s_.size()) return false;
                if (s_[pos_] == ',') { ++pos_; continue; }
                if (s_[pos_] == ']') { ++pos_; return true; }
                return false;
            }
            return false;
        }
        if (c == '"') {
            out = JsonValue();
            out.type = JsonValue::String;
            return parseString(out.str);
        }
        if (c == 't') {
            if (!match("true")) return false;
            out = JsonValue(); out.type = JsonValue::Bool; out.b = true; return true;
        }
        if (c == 'f') {
            if (!match("false")) return false;
            out = JsonValue(); out.type = JsonValue::Bool; out.b = false; return true;
        }
        if (c == 'n') {
            if (!match("null")) return false;
            out = JsonValue(); out.type = JsonValue::Null; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* begin = s_.c_str() + pos_;
            char* endptr = nullptr;
            double v = std::strtod(begin, &endptr);
            if (endptr == begin) return false;
            pos_ += static_cast<size_t>(endptr - begin);
            out = JsonValue(); out.type = JsonValue::Number; out.num = v;
            return true;
        }
        return false;
    }
};

inline bool readFileText(const std::string& path, std::string& text) {
    std::ifstream f(path.c_str(), std::ios::binary);
    if (!f.is_open()) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    text = ss.str();
    return true;
}

struct PreprocessSidecar {
    bool present = false;
    std::string path_used;
    std::string model_name;
    std::string kind;                 // preprocess.kind: slope_psf / shack_image
    bool has_cpp_model_kind = false;
    int cpp_model_kind = 0;

    // kSlopes 斜率模型预处理
    double divisor = 255.0;
    bool center = true;
    double center_thr = 0.05;

    // kShackImage 图像模型预处理
    double u8_scale = 255.0;
    double u16_scale = 65535.0;
};

// 读取 engine 旁的 sidecar JSON。文件不存在时返回 false 且 cfg.present=false（调用方用默认常量）。
inline bool loadPreprocessSidecar(const std::string& engine_path, PreprocessSidecar& cfg) {
    cfg = PreprocessSidecar();
    std::string stem = engine_path;
    const size_t slash = engine_path.find_last_of("/\\");
    const size_t dot = engine_path.find_last_of('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        stem = engine_path.substr(0, dot);
    }
    const std::string candidates[2] = {stem + ".config.json", engine_path + ".config.json"};
    std::string text;
    for (const auto& p : candidates) {
        if (readFileText(p, text)) {
            cfg.path_used = p;
            break;
        }
    }
    if (cfg.path_used.empty()) return false;

    JsonValue root;
    JsonParser parser(text);
    if (!parser.parse(root) || root.type != JsonValue::Object) {
        cfg.path_used.clear();
        return false;
    }
    cfg.present = true;
    cfg.model_name = root.find("model_name") ? root.find("model_name")->getStr("") : "";
    if (const JsonValue* cmk = root.find("cpp_model_kind")) {
        if (cmk->type == JsonValue::Number) {
            cfg.has_cpp_model_kind = true;
            cfg.cpp_model_kind = static_cast<int>(cmk->num);
        }
    }
    if (const JsonValue* pre = root.find("preprocess")) {
        if (pre->type == JsonValue::Object) {
            cfg.kind = pre->find("kind") ? pre->find("kind")->getStr("") : "";
            cfg.divisor = pre->find("divisor") ? pre->find("divisor")->getNum(255.0) : 255.0;
            cfg.center = pre->find("center") ? pre->find("center")->getBool(true) : true;
            cfg.center_thr = pre->find("center_thr") ? pre->find("center_thr")->getNum(0.05) : 0.05;
            cfg.u8_scale = pre->find("u8_scale") ? pre->find("u8_scale")->getNum(255.0) : 255.0;
            cfg.u16_scale = pre->find("u16_scale") ? pre->find("u16_scale")->getNum(65535.0) : 65535.0;
        }
    }
    return true;
}

}  // namespace aiao_sidecar
