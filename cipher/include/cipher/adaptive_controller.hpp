#pragma once

#include "cipher/config.hpp"
#include "cipher/dataset.hpp"
#include "cipher/inference.hpp"
#include "cipher/json.hpp"
#include "cipher/reliability.hpp"
#include "cipher/uncertainty.hpp"
#include <string>
#include <vector>

namespace cipher {

enum class SamplingDecision {
    ACCEPT,
    ABSTAIN
};

enum class InferenceMethod {
    VERBALISED_CONFIDENCE,
    TOKEN_ENTROPY,
    FIXED_SELF_CONSISTENCY,
    STATIC_MULTI_SIGNAL,
    ADAPTIVE_MULTI_SIGNAL
};

std::string to_string(SamplingDecision d);
std::string to_string(InferenceMethod m);

struct SamplingStepLog {
    int step_index = 0;
    int tokens_generated = 0;
    int cumulative_tokens = 0;
    double estimated_reliability = 0.0;
    std::optional<double> mean_entropy;
    std::optional<double> pairwise_disagreement;
    std::string action; // "continue_uncertain", "stop_confident_accept", "stop_confident_abstain", "stop_budget_reached", "stop_fixed_complete"
};

struct SampleEvaluationRecord {
    std::string sample_id;
    std::string base_id;
    std::string domain;
    std::string shift_type;
    std::string method_name;

    std::string prediction;
  std::vector<std::string> raw_generations;
  std::string reference_answer;
    bool is_correct = false;

    double confidence_score = 0.0; // Estimated P(correct | x) in [0, 1]
    SamplingDecision decision = SamplingDecision::ABSTAIN;

    int inference_calls = 0;
    int generated_tokens = 0;
    double total_latency_ms = 0.0;

    UncertaintyFeatureVector features;
    std::vector<SamplingStepLog> step_logs;

    Json to_json() const;
};

class AdaptiveSamplingController {
public:
    AdaptiveSamplingController(const AdaptiveConfig& adaptive_cfg,
                               const SelectivePredictionConfig& selective_cfg,
                               const FeatureConfig& feature_cfg,
                               double top_p = 0.95,int max_generation_tokens = 128);

    // Executes one sample under the chosen experimental method.
    // Strictly enforces max_samples, max_call_budget, and max_token_budget.
    SampleEvaluationRecord evaluate_sample(const Sample& sample,
                                           InferenceMethod method,
                                           InferenceBackend& backend,
                                           const UncertaintyExtractor& extractor,
                                           const ReliabilityEstimator* single_step_estimator,
                                           const ReliabilityEstimator* multi_step_estimator,
                                           uint64_t base_seed) const;

private:
    AdaptiveConfig adaptive_cfg_;
    SelectivePredictionConfig selective_cfg_;
    FeatureConfig feature_cfg_;
    double top_p_;
    int max_generation_tokens_;
};

} // namespace cipher
