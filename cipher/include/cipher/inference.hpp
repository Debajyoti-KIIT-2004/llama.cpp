#pragma once

#include "cipher/config.hpp"
#include "cipher/dataset.hpp"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace cipher {

struct TokenDistribution {
    std::string chosen_token;
    double chosen_prob = 0.0;
    std::vector<double> top_probs; // Normalized or partial probability mass for top-k tokens

    // Exact next-token entropy when full vocabulary logits are available.
    // Absent for older replay traces and backends that do not expose it.
    std::optional<double> full_entropy;
};

struct GenerationParams {
    double temperature = 0.7;
    double top_p = 0.95;
    int max_tokens = 128;
    uint64_t seed = 42;
};

struct GenerationResult {
    std::string text;
    std::string extracted_answer;
    int prompt_tokens = 0;
    int generated_tokens = 0;
    double latency_ms = 0.0;
    uint64_t seed_used = 0;
    bool has_token_probs = false;
    std::vector<TokenDistribution> token_distributions;
    bool success = true;
    std::string error_message;
};

struct ModelMetadata {
    std::string backend_name;
    std::string model_id;
    std::string quantization;
    std::string model_hash;
    int context_length = 2048;
    bool is_simulated = false;
};

class InferenceBackend {
public:
    virtual ~InferenceBackend() = default;
    virtual ModelMetadata metadata() const = 0;
    virtual GenerationResult generate(const std::string& prompt,
                                      const GenerationParams& params,
                                      const Sample* context_sample = nullptr) = 0;
};

// Deterministic CPU simulation backend for pipeline verification, CI, and unit testing.
// Explicitly marked is_simulated = true in all logs and benchmarks.
class MockStochasticBackend : public InferenceBackend {
public:
    explicit MockStochasticBackend(const InferenceConfig& config);
    ModelMetadata metadata() const override;
    GenerationResult generate(const std::string& prompt,
                              const GenerationParams& params,
                              const Sample* context_sample = nullptr) override;

private:
    InferenceConfig config_;
    ModelMetadata meta_;
};

// Replays pre-recorded JSONL inference logs from real llama.cpp runs.
class ReplayBackend : public InferenceBackend {
public:
    explicit ReplayBackend(const InferenceConfig& config);
    ModelMetadata metadata() const override;
    GenerationResult generate(const std::string& prompt,
                              const GenerationParams& params,
                              const Sample* context_sample = nullptr) override;

private:
    InferenceConfig config_;
    ModelMetadata meta_;
    std::unordered_map<std::string, std::vector<GenerationResult>> cache_;
    std::unordered_map<std::string, size_t> cursor_;
};

#ifdef CIPHER_ENABLE_LLAMACPP
// Native llama.cpp GGUF inference backend with RAII lifecycle management.
class LlamaCppBackend : public InferenceBackend {
public:
    explicit LlamaCppBackend(const InferenceConfig& config);
    ~LlamaCppBackend() override;
    LlamaCppBackend(const LlamaCppBackend&) = delete;
    LlamaCppBackend& operator=(const LlamaCppBackend&) = delete;

    ModelMetadata metadata() const override;
    GenerationResult generate(const std::string& prompt,
                              const GenerationParams& params,
                              const Sample* context_sample = nullptr) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
#endif

// Returns the smallest prefix reaching top_p. Input probabilities must be
// finite, non-negative and sorted in descending order. Returns nullopt if invalid.
std::optional<size_t> nucleus_size_from_sorted_probs(
    const std::vector<double>& sorted_probs, double top_p);

std::unique_ptr<InferenceBackend> create_inference_backend(const InferenceConfig& config);

// Utility: answer extraction and exact/normalized correctness check
std::string build_qa_prompt(const Sample& sample);
std::string build_verbalised_confidence_prompt(const Sample& sample, const std::string& answer);
std::string normalize_answer_text(const std::string& text);
std::string extract_math_answer(const std::string& text);
bool evaluate_answer_correctness(const std::string& predicted, const std::string& reference, const std::string& domain);

} // namespace cipher
