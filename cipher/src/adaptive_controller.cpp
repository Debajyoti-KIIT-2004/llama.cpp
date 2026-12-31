#include "cipher/adaptive_controller.hpp"
#include <algorithm>
#include <cmath>

namespace cipher {

std::string to_string(SamplingDecision d) {
    return d == SamplingDecision::ACCEPT ? "accept" : "abstain";
}

std::string to_string(InferenceMethod m) {
    switch (m) {
        case InferenceMethod::VERBALISED_CONFIDENCE: return "verbalised_confidence";
        case InferenceMethod::TOKEN_ENTROPY: return "token_entropy";
        case InferenceMethod::FIXED_SELF_CONSISTENCY: return "fixed_self_consistency";
        case InferenceMethod::STATIC_MULTI_SIGNAL: return "static_multi_signal";
        case InferenceMethod::ADAPTIVE_MULTI_SIGNAL: return "adaptive_multi_signal";
    }
    return "unknown";
}

Json SampleEvaluationRecord::to_json() const {
    Json j = Json::object();
    j["sample_id"] = sample_id;
    j["base_id"] = base_id;
    j["domain"] = domain;
    j["shift_type"] = shift_type;
    j["method"] = method_name;
     j["prediction"] = prediction;
   //j["raw_generations"] = raw_generations;
Json raw_generations_json = Json::array();

for (const auto& response : raw_generations) {
    raw_generations_json.push_back(response);
}

j["raw_generations"] = std::move(raw_generations_json);
j["reference_answer"] = reference_answer;
    j["is_correct"] = is_correct;
    j["confidence_score"] = confidence_score;
    j["decision"] = to_string(decision);
    j["inference_calls"] = inference_calls;
    j["generated_tokens"] = generated_tokens;
    j["total_latency_ms"] = total_latency_ms;
    j["features"] = features.to_json();

    Json steps = Json::array();
    for (const auto& s : step_logs) {
        Json sj = Json::object();
        sj["step_index"] = s.step_index;
        sj["tokens_generated"] = s.tokens_generated;
        sj["cumulative_tokens"] = s.cumulative_tokens;
        sj["estimated_reliability"] = s.estimated_reliability;
        sj["mean_entropy"] = s.mean_entropy.has_value() ? Json(*s.mean_entropy) : Json(nullptr);
        sj["pairwise_disagreement"] = s.pairwise_disagreement.has_value() ? Json(*s.pairwise_disagreement) : Json(nullptr);
        sj["action"] = s.action;
        steps.push_back(std::move(sj));
    }
    j["sampling_steps"] = std::move(steps);
    return j;
}

AdaptiveSamplingController::AdaptiveSamplingController(const AdaptiveConfig& adaptive_cfg,
                                                       const SelectivePredictionConfig& selective_cfg,
                                                       const FeatureConfig& feature_cfg,
                                                       double top_p,int max_generation_tokens)
    : adaptive_cfg_(adaptive_cfg),
      selective_cfg_(selective_cfg),
      feature_cfg_(feature_cfg),
      top_p_(top_p), max_generation_tokens_(std::max(1, max_generation_tokens)) {}

SampleEvaluationRecord AdaptiveSamplingController::evaluate_sample(
    const Sample& sample,
    InferenceMethod method,
    InferenceBackend& backend,
    const UncertaintyExtractor& extractor,
    const ReliabilityEstimator* single_step_estimator,
    const ReliabilityEstimator* multi_step_estimator,
    uint64_t base_seed) const {

    SampleEvaluationRecord rec;
    rec.sample_id = sample.id;
    rec.base_id = sample.base_id;
    rec.domain = sample.domain;
    rec.shift_type = sample.shift_type;
    rec.method_name = to_string(method);
    rec.reference_answer = sample.reference_answer;

    // Extract distribution-shift indicators (zero LLM inference cost)
    rec.features.shift = extractor.extract_shift_indicators(sample);

    std::string qa_prompt = build_qa_prompt(sample);

    // Determine effective hard budget caps (controller never silently exceeds limits)
    int effective_max_calls = std::max(1, std::min(adaptive_cfg_.max_samples, adaptive_cfg_.max_call_budget));
    int effective_min_samples = std::clamp(adaptive_cfg_.min_samples, 1, effective_max_calls);
    int token_budget = std::max(1, adaptive_cfg_.max_token_budget);

    int target_samples = 1;
    bool is_adaptive = false;
    bool need_verbalised = false;

    switch (method) {
        case InferenceMethod::VERBALISED_CONFIDENCE:
            target_samples = 1;
            need_verbalised = true;
            break;
        case InferenceMethod::TOKEN_ENTROPY:
            target_samples = 1;
            break;
        case InferenceMethod::FIXED_SELF_CONSISTENCY:
            target_samples = effective_max_calls;
            break;
        case InferenceMethod::STATIC_MULTI_SIGNAL:
            target_samples = effective_max_calls;
            need_verbalised = feature_cfg_.use_verbalised_confidence;
            break;
        case InferenceMethod::ADAPTIVE_MULTI_SIGNAL:
            target_samples = effective_max_calls;
            is_adaptive = (adaptive_cfg_.stopping_policy != "fixed");
            need_verbalised = feature_cfg_.use_verbalised_confidence;
            break;
    }

    std::vector<std::string> candidate_answers;
    std::vector<double> mean_entropies;
    std::vector<double> max_entropies;
    size_t valid_entropy_tokens = 0;

    for (int step = 1; step <= target_samples; ++step) {
        // Enforce hard budgets before every backend invocation.
        if (rec.inference_calls >= effective_max_calls ||
            rec.generated_tokens >= token_budget) {
            break;
        }

        GenerationParams gp;
        gp.temperature = (step == 1 && !is_adaptive && target_samples == 1)
                             ? 0.2
                             : adaptive_cfg_.sampling_temperature;
        gp.top_p = top_p_;
        //gp.max_tokens = std::min(128, token_budget - rec.generated_tokens);
        gp.max_tokens = std::min(
    max_generation_tokens_,
    token_budget - rec.generated_tokens
    );
      if (gp.max_tokens <= 0) break;
        gp.seed = base_seed + static_cast<uint64_t>(step * 1009);

        GenerationResult gen = backend.generate(qa_prompt, gp, &sample);
if (gen.success) {
    rec.raw_generations.push_back(gen.text);
}
rec.inference_calls++;
        rec.generated_tokens += gen.generated_tokens;
        rec.total_latency_ms += gen.latency_ms;

        if (!gen.success) {
            SamplingStepLog slog;
            slog.step_index = step;
            slog.tokens_generated = gen.generated_tokens;
            slog.cumulative_tokens = rec.generated_tokens;
            slog.estimated_reliability = 0.0;
            slog.action = "inference_error";
            rec.step_logs.push_back(std::move(slog));
            break;
        }

        candidate_answers.push_back(gen.extracted_answer);

        auto te = UncertaintyExtractor::extract_token_entropy(gen);
        if (te.mean_entropy.has_value()) {
            mean_entropies.push_back(*te.mean_entropy);
            max_entropies.push_back(*te.max_entropy);
            valid_entropy_tokens += te.valid_token_count;
        }

        // Update aggregated token entropy
        if (!mean_entropies.empty()) {
            double s = 0.0;
            for (double v : mean_entropies) s += v;
            rec.features.token_entropy.mean_entropy = s / static_cast<double>(mean_entropies.size());
            rec.features.token_entropy.max_entropy = *std::max_element(max_entropies.begin(), max_entropies.end());
            rec.features.token_entropy.valid_token_count = valid_entropy_tokens;
        }

        // Query verbalised confidence once on initial prediction if required
        if (step == 1 && need_verbalised &&
            rec.inference_calls < effective_max_calls &&
            rec.generated_tokens < token_budget) {
            GenerationParams vgp;
            vgp.temperature = 0.0;
            //vgp.max_tokens = std::min(16, token_budget - rec.generated_tokens);

            vgp.max_tokens = std::min(
    std::min(16, max_generation_tokens_),
    token_budget - rec.generated_tokens);
           if (vgp.max_tokens <= 0) break;
            vgp.seed = base_seed + 7919ULL;
            std::string vprompt = build_verbalised_confidence_prompt(sample, candidate_answers.front());
            GenerationResult vgen = backend.generate(vprompt, vgp, &sample);
            rec.inference_calls++;
            rec.generated_tokens += vgen.generated_tokens;
            rec.total_latency_ms += vgen.latency_ms;
            rec.features.verbalised = UncertaintyExtractor::parse_verbalised_confidence(vgen.text);
        }

        // Update semantic disagreement if >= 2 samples
        if (candidate_answers.size() >= 2) {
            rec.features.disagreement = extractor.extract_semantic_disagreement(candidate_answers);
        }

        // Estimate current step reliability
        double step_conf = 0.5;
        auto feat_vec = rec.features.to_optional_vector(feature_cfg_);
        if (step == 1 && single_step_estimator && single_step_estimator->is_fitted()) {
            step_conf = single_step_estimator->predict_proba(feat_vec);
        } else if (multi_step_estimator && multi_step_estimator->is_fitted()) {
            step_conf = multi_step_estimator->predict_proba(feat_vec);
        } else if (single_step_estimator && single_step_estimator->is_fitted()) {
            step_conf = single_step_estimator->predict_proba(feat_vec);
        } else if (rec.features.verbalised.score.has_value()) {
            step_conf = *rec.features.verbalised.score;
        }

        SamplingStepLog slog;
        slog.step_index = step;
        slog.tokens_generated = gen.generated_tokens;
        slog.cumulative_tokens = rec.generated_tokens;
        slog.estimated_reliability = step_conf;
        slog.mean_entropy = rec.features.token_entropy.mean_entropy;
        slog.pairwise_disagreement = rec.features.disagreement.pairwise_disagreement;

        if (!is_adaptive) {
            slog.action = (step == target_samples) ? "stop_fixed_complete" : "continue_fixed";
            rec.step_logs.push_back(std::move(slog));
            continue;
        }

        // Adaptive stopping evaluation
        if (step < effective_min_samples) {
            slog.action = "continue_min_samples";
            rec.step_logs.push_back(std::move(slog));
            continue;
        }

        bool budget_exhausted = (step >= target_samples) ||
                                (rec.inference_calls >= adaptive_cfg_.max_call_budget) ||
                                (rec.generated_tokens >= token_budget);

        if (budget_exhausted) {
            slog.action = "stop_budget_reached";
            rec.step_logs.push_back(std::move(slog));
            break;
        }

        if (adaptive_cfg_.stopping_policy == "entropy_gate") {
            double ent = rec.features.token_entropy.mean_entropy.value_or(0.0);
            if (ent < adaptive_cfg_.uncertainty_threshold &&
                (!rec.features.disagreement.pairwise_disagreement.has_value() ||
                 *rec.features.disagreement.pairwise_disagreement < 0.25)) {
                slog.action = "stop_low_entropy";
                rec.step_logs.push_back(std::move(slog));
                break;
            }
            slog.action = "continue_high_entropy";
            rec.step_logs.push_back(std::move(slog));
        } else {
            // Default: "confidence_band" stopping policy
            if (step_conf >= adaptive_cfg_.accept_confidence_threshold) {
                slog.action = "stop_confident_accept";
                rec.step_logs.push_back(std::move(slog));
                break;
            }
            if (step_conf <= adaptive_cfg_.abstain_confidence_threshold) {
                slog.action = "stop_confident_abstain";
                rec.step_logs.push_back(std::move(slog));
                break;
            }
            slog.action = "continue_uncertain";
            rec.step_logs.push_back(std::move(slog));
        }
    }

    // Select final consensus prediction
    rec.prediction = extractor.select_consensus_answer(candidate_answers, sample.domain);
    rec.is_correct = evaluate_answer_correctness(rec.prediction, sample.reference_answer, sample.domain);

    // Final reliability score according to method
    auto final_vec = rec.features.to_optional_vector(feature_cfg_);
    switch (method) {
        case InferenceMethod::VERBALISED_CONFIDENCE:
            rec.confidence_score = rec.features.verbalised.score.value_or(0.5);
            break;
        case InferenceMethod::TOKEN_ENTROPY:
            if (single_step_estimator && single_step_estimator->is_fitted()) {
                rec.confidence_score = single_step_estimator->predict_proba(final_vec);
            } else {
                // Monotonic fallback: exp(-mean_entropy)
                rec.confidence_score = std::exp(-rec.features.token_entropy.mean_entropy.value_or(1.0));
            }
            break;
        case InferenceMethod::FIXED_SELF_CONSISTENCY:
            if (rec.features.disagreement.majority_vote_ratio.has_value()) {
                rec.confidence_score = *rec.features.disagreement.majority_vote_ratio;
            } else {
                rec.confidence_score = 0.5;
            }
            break;
        case InferenceMethod::STATIC_MULTI_SIGNAL:
            rec.confidence_score = (multi_step_estimator && multi_step_estimator->is_fitted())
                                       ? multi_step_estimator->predict_proba(final_vec)
                                       : 0.5;
            break;
        case InferenceMethod::ADAPTIVE_MULTI_SIGNAL:
            if (candidate_answers.size() == 1 && single_step_estimator && single_step_estimator->is_fitted()) {
                rec.confidence_score = single_step_estimator->predict_proba(final_vec);
            } else if (multi_step_estimator && multi_step_estimator->is_fitted()) {
                rec.confidence_score = multi_step_estimator->predict_proba(final_vec);
            } else if (single_step_estimator && single_step_estimator->is_fitted()) {
                rec.confidence_score = single_step_estimator->predict_proba(final_vec);
            } else {
                rec.confidence_score = 0.5;
            }
            break;
    }

    rec.confidence_score = std::clamp(rec.confidence_score, 0.0, 1.0);
    rec.decision = (rec.confidence_score >= selective_cfg_.acceptance_threshold)
                       ? SamplingDecision::ACCEPT
                       : SamplingDecision::ABSTAIN;
    return rec;
}

} // namespace cipher
