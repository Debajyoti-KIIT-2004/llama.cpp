#pragma once

#ifdef CIPHER_USE_GTEST
#include <gtest/gtest.h>
#else

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cipher_test {

struct TestCase {
    std::string suite;
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> cases;
    return cases;
}

struct Registrar {
    Registrar(const char* suite, const char* name, std::function<void()> fn) {
        registry().push_back({suite, name, std::move(fn)});
    }
};

inline int run_all() {
    int passed = 0;
    int failed = 0;
    for (const auto& tc : registry()) {
        try {
            tc.fn();
            std::cout << "[  PASSED  ] " << tc.suite << "." << tc.name << "\n";
            passed++;
        } catch (const std::exception& e) {
            std::cerr << "[  FAILED  ] " << tc.suite << "." << tc.name << " — " << e.what() << "\n";
            failed++;
        }
    }
    std::cout << "\nSummary: " << passed << " passed, " << failed << " failed.\n";
    return failed == 0 ? 0 : 1;
}

} // namespace cipher_test

#define TEST(suite, name)                                                         \
    static void test_##suite##_##name();                                          \
    static cipher_test::Registrar reg_##suite##_##name(#suite, #name, test_##suite##_##name); \
    static void test_##suite##_##name()

#define EXPECT_TRUE(cond)                                                         \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::ostringstream _oss;                                              \
            _oss << "EXPECT_TRUE failed: " #cond " (line " << __LINE__ << ")";    \
            throw std::runtime_error(_oss.str());                                 \
        }                                                                         \
    } while (0)

#define EXPECT_FALSE(cond) EXPECT_TRUE(!(cond))

#define EXPECT_EQ(a, b)                                                           \
    do {                                                                          \
        auto _va = (a);                                                           \
        auto _vb = (b);                                                           \
        if (!(_va == _vb)) {                                                      \
            std::ostringstream _oss;                                              \
            _oss << "EXPECT_EQ failed: " #a " != " #b " (line " << __LINE__ << ")"; \
            throw std::runtime_error(_oss.str());                                 \
        }                                                                         \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                    \
    do {                                                                          \
        double _da = static_cast<double>(a);                                      \
        double _db = static_cast<double>(b);                                      \
        if (std::abs(_da - _db) > (tol)) {                                        \
            std::ostringstream _oss;                                              \
            _oss << "EXPECT_NEAR failed: |" << _da << " - " << _db << "| > " << (tol) \
                 << " (line " << __LINE__ << ")";                                 \
            throw std::runtime_error(_oss.str());                                 \
        }                                                                         \
    } while (0)

#define EXPECT_THROW(expr, exc_type)                                              \
    do {                                                                          \
        bool _caught = false;                                                     \
        try {                                                                     \
            expr;                                                                 \
        } catch (const exc_type&) {                                               \
            _caught = true;                                                       \
        }                                                                         \
        if (!_caught) {                                                           \
            std::ostringstream _oss;                                              \
            _oss << "EXPECT_THROW failed: expected " #exc_type " (line " << __LINE__ << ")"; \
            throw std::runtime_error(_oss.str());                                 \
        }                                                                         \
    } while (0)

#endif
