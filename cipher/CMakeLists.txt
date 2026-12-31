cmake_minimum_required(VERSION 3.18)
project(cipher VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CIPHER_ENABLE_LLAMACPP "Enable native llama.cpp GGUF inference backend" OFF)
option(CIPHER_BUILD_TESTS "Build CIPHER unit, integration, and scientific validation tests" ON)
option(CIPHER_USE_GTEST "Link GoogleTest via FetchContent when building tests" OFF)

set(CIPHER_LIB_SOURCES
    src/config.cpp
    src/dataset.cpp
    src/inference.cpp
    src/uncertainty.cpp
    src/reliability.cpp
    src/adaptive_controller.cpp
    src/benchmark.cpp
)

add_library(cipher_core STATIC ${CIPHER_LIB_SOURCES})
target_include_directories(cipher_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
    target_compile_options(cipher_core PRIVATE /W4 /O2)
else()
    target_compile_options(cipher_core PRIVATE -Wall -Wextra -Wpedantic -O2)
endif()

if(CIPHER_ENABLE_LLAMACPP)
    find_package(llama QUIET)
    if(NOT llama_FOUND)
        if(DEFINED LLAMA_CPP_DIR AND EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
            add_subdirectory("${LLAMA_CPP_DIR}" llama_cpp_build EXCLUDE_FROM_ALL)
        else()
            include(FetchContent)
            FetchContent_Declare(
                llama_cpp
                GIT_REPOSITORY https://github.com/ggerganov/llama.cpp.git
                GIT_TAG master
                GIT_SHALLOW TRUE
            )
            set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
            set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
            set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
            FetchContent_MakeAvailable(llama_cpp)
        endif()
    endif()
    target_compile_definitions(cipher_core PUBLIC CIPHER_ENABLE_LLAMACPP)
    target_link_libraries(cipher_core PUBLIC llama)
endif()

add_executable(cipher src/main.cpp)
target_link_libraries(cipher PRIVATE cipher_core)

if(CIPHER_BUILD_TESTS)
    enable_testing()
    add_executable(cipher_tests tests/test_cipher.cpp)
    target_link_libraries(cipher_tests PRIVATE cipher_core)
    if(CIPHER_USE_GTEST)
        include(FetchContent)
        FetchContent_Declare(
            googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
        )
        FetchContent_MakeAvailable(googletest)
        target_compile_definitions(cipher_tests PRIVATE CIPHER_USE_GTEST)
        target_link_libraries(cipher_tests PRIVATE GTest::gtest_main)
    endif()
    add_test(NAME cipher_all_tests COMMAND cipher_tests)
endif()

# Temporary native inference smoke test
add_executable(cipher_native_smoke tests/native_smoke.cpp)
target_link_libraries(cipher_native_smoke PRIVATE cipher_core)
