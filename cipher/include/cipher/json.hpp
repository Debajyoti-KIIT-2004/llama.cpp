#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace cipher {

class Json {
public:
    using Object = std::map<std::string, Json>;
    using Array = std::vector<Json>;
    using Value = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;

    Json() : value_(nullptr) {}
    Json(std::nullptr_t) : value_(nullptr) {}
    Json(bool b) : value_(b) {}
    Json(int i) : value_(static_cast<int64_t>(i)) {}
    Json(int64_t i) : value_(i) {}
    Json(size_t i) : value_(static_cast<int64_t>(i)) {}
    Json(double d) : value_(d) {}
    Json(const char* s) : value_(std::string(s)) {}
    Json(std::string s) : value_(std::move(s)) {}
    Json(Array a) : value_(std::move(a)) {}
    Json(Object o) : value_(std::move(o)) {}

    static Json object() { return Json(Object{}); }
    static Json array() { return Json(Array{}); }

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(value_); }
    bool is_bool() const { return std::holds_alternative<bool>(value_); }
    bool is_int() const { return std::holds_alternative<int64_t>(value_); }
    bool is_double() const { return std::holds_alternative<double>(value_); }
    bool is_number() const { return is_int() || is_double(); }
    bool is_string() const { return std::holds_alternative<std::string>(value_); }
    bool is_array() const { return std::holds_alternative<Array>(value_); }
    bool is_object() const { return std::holds_alternative<Object>(value_); }

    bool as_bool() const { return std::get<bool>(value_); }
    int64_t as_int() const {
        if (is_int()) return std::get<int64_t>(value_);
        if (is_double()) return static_cast<int64_t>(std::get<double>(value_));
        throw std::runtime_error("Json value is not an integer");
    }
    double as_double() const {
        if (is_double()) return std::get<double>(value_);
        if (is_int()) return static_cast<double>(std::get<int64_t>(value_));
        throw std::runtime_error("Json value is not a number");
    }
    const std::string& as_string() const { return std::get<std::string>(value_); }
    const Array& as_array() const { return std::get<Array>(value_); }
    Array& as_array() { return std::get<Array>(value_); }
    const Object& as_object() const { return std::get<Object>(value_); }
    Object& as_object() { return std::get<Object>(value_); }

    bool contains(const std::string& key) const {
        if (!is_object()) return false;
        const auto& obj = as_object();
        return obj.find(key) != obj.end();
    }

    const Json& at(const std::string& key) const {
        return as_object().at(key);
    }

    Json& operator[](const std::string& key) {
        if (!is_object()) value_ = Object{};
        return std::get<Object>(value_)[key];
    }

    void push_back(Json v) {
        if (!is_array()) value_ = Array{};
        std::get<Array>(value_).push_back(std::move(v));
    }

    template <typename T>
    T value_or(const std::string& key, T default_val) const {
        if (!contains(key) || at(key).is_null()) return default_val;
        const Json& v = at(key);
        if constexpr (std::is_same_v<T, bool>) return v.as_bool();
        else if constexpr (std::is_same_v<T, int>) return static_cast<int>(v.as_int());
        else if constexpr (std::is_same_v<T, int64_t>) return v.as_int();
        else if constexpr (std::is_same_v<T, size_t>) return static_cast<size_t>(v.as_int());
        else if constexpr (std::is_same_v<T, double>) return v.as_double();
        else if constexpr (std::is_same_v<T, std::string>) return v.as_string();
        return default_val;
    }

    std::string dump(int indent = -1) const {
        std::ostringstream oss;
        dump_impl(oss, indent, 0);
        return oss.str();
    }

    static Json parse(std::string_view input) {
        Parser parser(input);
        Json result = parser.parse_value();
        parser.skip_ws();
        if (!parser.eof()) {
            throw std::runtime_error("Trailing characters in JSON input");
        }
        return result;
    }

private:
    Value value_;

    static void write_escaped_string(std::ostringstream& oss, const std::string& s) {
        oss << '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"': oss << "\\\""; break;
                case '\\': oss << "\\\\"; break;
                case '\b': oss << "\\b"; break;
                case '\f': oss << "\\f"; break;
                case '\n': oss << "\\n"; break;
                case '\r': oss << "\\r"; break;
                case '\t': oss << "\\t"; break;
                default:
                    if (c < 0x20) {
                        oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
                    } else {
                        oss << static_cast<char>(c);
                    }
            }
        }
        oss << '"';
    }

    void dump_impl(std::ostringstream& oss, int indent, int depth) const {
        if (is_null()) {
            oss << "null";
        } else if (is_bool()) {
            oss << (as_bool() ? "true" : "false");
        } else if (is_int()) {
            oss << as_int();
        } else if (is_double()) {
            double d = as_double();
            if (std::isnan(d) || std::isinf(d)) {
                oss << "null";
            } else {
                oss << std::setprecision(10) << d;
            }
        } else if (is_string()) {
            write_escaped_string(oss, as_string());
        } else if (is_array()) {
            const auto& arr = as_array();
            oss << '[';
            for (size_t i = 0; i < arr.size(); ++i) {
                if (i > 0) oss << ',';
                if (indent >= 0) {
                    oss << '\n' << std::string((depth + 1) * indent, ' ');
                }
                arr[i].dump_impl(oss, indent, depth + 1);
            }
            if (!arr.empty() && indent >= 0) {
                oss << '\n' << std::string(depth * indent, ' ');
            }
            oss << ']';
        } else if (is_object()) {
            const auto& obj = as_object();
            oss << '{';
            bool first = true;
            for (const auto& [k, v] : obj) {
                if (!first) oss << ',';
                first = false;
                if (indent >= 0) {
                    oss << '\n' << std::string((depth + 1) * indent, ' ');
                }
                write_escaped_string(oss, k);
                oss << (indent >= 0 ? ": " : ":");
                v.dump_impl(oss, indent, depth + 1);
            }
            if (!obj.empty() && indent >= 0) {
                oss << '\n' << std::string(depth * indent, ' ');
            }
            oss << '}';
        }
    }

    class Parser {
    public:
        explicit Parser(std::string_view s) : s_(s), pos_(0) {}

        bool eof() const { return pos_ >= s_.size(); }

        void skip_ws() {
            while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }

        Json parse_value() {
            skip_ws();
            if (eof()) throw std::runtime_error("Unexpected end of JSON input");
            char c = s_[pos_];
            if (c == 'n') return parse_null();
            if (c == 't' || c == 'f') return parse_bool();
            if (c == '"') return Json(parse_string());
            if (c == '[') return parse_array();
            if (c == '{') return parse_object();
            if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
            throw std::runtime_error(std::string("Unexpected JSON token: ") + c);
        }

    private:
        std::string_view s_;
        size_t pos_;

        char get() {
            if (eof()) throw std::runtime_error("Unexpected end of JSON input");
            return s_[pos_++];
        }

        Json parse_null() {
            if (s_.substr(pos_, 4) == "null") {
                pos_ += 4;
                return Json(nullptr);
            }
            throw std::runtime_error("Invalid literal (expected null)");
        }

        Json parse_bool() {
            if (s_.substr(pos_, 4) == "true") {
                pos_ += 4;
                return Json(true);
            }
            if (s_.substr(pos_, 5) == "false") {
                pos_ += 5;
                return Json(false);
            }
            throw std::runtime_error("Invalid boolean literal");
        }

        std::string parse_string() {
            if (get() != '"') throw std::runtime_error("Expected '\"'");
            std::string out;
            while (!eof()) {
                char c = get();
                if (c == '"') return out;
                if (c == '\\') {
                    char esc = get();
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
                            if (pos_ + 4 > s_.size()) throw std::runtime_error("Invalid unicode escape");
                            unsigned int code = std::stoul(std::string(s_.substr(pos_, 4)), nullptr, 16);
                            pos_ += 4;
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
                        default:
                            throw std::runtime_error("Invalid escape sequence");
                    }
                } else {
                    out.push_back(c);
                }
            }
            throw std::runtime_error("Unterminated string");
        }

        Json parse_number() {
            size_t start = pos_;
            bool is_float = false;
            if (s_[pos_] == '-') ++pos_;
            while (!eof() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
            if (!eof() && s_[pos_] == '.') {
                is_float = true;
                ++pos_;
                while (!eof() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
            }
            if (!eof() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
                is_float = true;
                ++pos_;
                if (!eof() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
                while (!eof() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
            }
            std::string num_str(s_.substr(start, pos_ - start));
            if (is_float) return Json(std::stod(num_str));
            return Json(static_cast<int64_t>(std::stoll(num_str)));
        }

        Json parse_array() {
            get(); // '['
            Array arr;
            skip_ws();
            if (!eof() && s_[pos_] == ']') {
                ++pos_;
                return Json(std::move(arr));
            }
            while (true) {
                arr.push_back(parse_value());
                skip_ws();
                char c = get();
                if (c == ']') break;
                if (c != ',') throw std::runtime_error("Expected ',' or ']' in array");
            }
            return Json(std::move(arr));
        }

        Json parse_object() {
            get(); // '{'
            Object obj;
            skip_ws();
            if (!eof() && s_[pos_] == '}') {
                ++pos_;
                return Json(std::move(obj));
            }
            while (true) {
                skip_ws();
                std::string key = parse_string();
                skip_ws();
                if (get() != ':') throw std::runtime_error("Expected ':' in object");
                obj[std::move(key)] = parse_value();
                skip_ws();
                char c = get();
                if (c == '}') break;
                if (c != ',') throw std::runtime_error("Expected ',' or '}' in object");
            }
            return Json(std::move(obj));
        }
    };
};

} // namespace cipher
