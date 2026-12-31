#pragma once

#include "cipher/json.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace cipher {

struct InferenceConfig {
    std::string backend = "mock";         // "llama_cpp", "replay", or "mock"
    std::string model_path = "";          // GGUF path for llama.cpp or JSONL trace path for replay
    std::string model_id = "mock-slm-q4"; // Human-readable model identifier
    std::string quantization = "Q4_K_M";
    int context_length = 2048;
    int max_tokens = 128;
    int n_threads = 4;
    double temperature = 0.7;
    double top_p = 0.95;
    uint64_t seed = 42;
    bool deterministic = true;
    int top_k_probs = 32; // Number of top token probabilities to retain for entropy
};

struct AdaptiveConfig {
    int min_samples = 1;
    int max_samples = 5;
    double accept_confidence_threshold = 0.80;  // Early-stop accept if P(correct) >= high
    double abstain_confidence_threshold = 0.25; // Early-stop abstain if P(correct) <= low
    double uncertainty_threshold = 0.65;        // Trigger additional sample if entropy/disagreement high
    int max_token_budget = 640;                 // Hard cap on generated tokens per question
    int max_call_budget = 5;
     int calibration_samples_per_question = 2; // Independent calibration sampling budget                    // Hard cap on inference calls per question
    double sampling_temperature = 0.7;
    std::string stopping_policy = "confidence_band"; // "confidence_band", "entropy_gate", "fixed"
};

struct SelectivePredictionConfig {
    double acceptance_threshold = 0.60;
    std::vector<double> target_coverages = {0.50, 0.70, 0.80, 0.90};
};

struct CalibrationConfig {
    std::string method = "logistic_regression"; // "logistic_regression", "isotonic", "single_signal", "average"
    std::vector<double> l2_grid = {0.01, 0.1, 1.0, 10.0};
    double learning_rate = 0.1;
    int max_iterations = 500;
    double tolerance = 1e-6;
    int ece_bins = 10;
    std::string model_save_path = "results/reliability_model.json";
};

struct FeatureConfig {
    bool use_token_entropy = true;
    bool use_verbalised_confidence = true;
    bool use_semantic_disagreement = true;
    bool use_shift_indicators = true;
    double semantic_similarity_threshold = 0.72;
    std::string embedding_backend = "ngram_tfidf"; // "ngram_tfidf" or "gguf_embedding"
    std::string embedding_model_version = "ngram_tfidf_v1";
};

struct ExperimentConfig {
    std::string experiment_id = "cipher_exp_001";
    std::string config_version = "1.0";
    std::vector<std::string> dataset_paths = {
        "data/gsm8k_sample.jsonl",
        "data/truthfulqa_sample.jsonl",
        "data/mbpp_sample.jsonl"
    };
    double calibration_ratio = 0.40;
    double validation_ratio = 0.15;
    double test_ratio = 0.45;
    uint64_t split_seed = 42;
   bool explicit_splits = false;
int bootstrap_samples = 500;
    std::string output_dir = "results";

    InferenceConfig inference;
    AdaptiveConfig adaptive;
    SelectivePredictionConfig selective;
    CalibrationConfig calibration;
    FeatureConfig features;

    static ExperimentConfig from_file(const std::string& path);
    static ExperimentConfig from_json(const Json& j);
    Json to_json() const;
    void save(const std::string& path) const;
};

} // namespace cipher
