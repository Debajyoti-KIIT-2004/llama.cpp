CXX      ?= g++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Wpedantic -Wno-maybe-uninitialized -Iinclude
BUILD    := build

CORE_SRCS := \
	src/config.cpp \
	src/dataset.cpp \
	src/inference.cpp \
	src/uncertainty.cpp \
	src/reliability.cpp \
	src/adaptive_controller.cpp \
	src/benchmark.cpp

CORE_OBJS := $(patsubst src/%.cpp,$(BUILD)/%.o,$(CORE_SRCS))

.PHONY: all test clean run-benchmark run-ablate

all: $(BUILD)/cipher $(BUILD)/cipher_tests

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/cipher: $(CORE_OBJS) src/main.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(CORE_OBJS) src/main.cpp -o $@

$(BUILD)/cipher_tests: $(CORE_OBJS) tests/test_cipher.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(CORE_OBJS) tests/test_cipher.cpp -o $@

test: $(BUILD)/cipher_tests
	./$(BUILD)/cipher_tests

run-benchmark: $(BUILD)/cipher
	./$(BUILD)/cipher benchmark --config configs/default_experiment.json

run-ablate: $(BUILD)/cipher
	./$(BUILD)/cipher ablate --config configs/default_experiment.json

clean:
	rm -rf $(BUILD)
