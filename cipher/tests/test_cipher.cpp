#include "test_runner.hpp"
#include "cipher/adaptive_controller.hpp"
#include "cipher/benchmark.hpp"
#include "cipher/config.hpp"
#include "cipher/dataset.hpp"
#include "cipher/inference.hpp"
#include "cipher/reliability.hpp"
#include "cipher/uncertainty.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <vector>
//#include <math>

using namespace cipher;
// ============================================================================
// 1. Unit Tests (Section 14)
// ============================================================================
TEST(UnitUncertainty, EntropyCalculationsAndNormalization) {
    // Uniform over 4 outcomes -> ln(4)
    double h_unif = UncertaintyExtractor::compute_shannon_entropy(
        {0.25, 0.25, 0.25, 0.25});
    EXPECT_NEAR(h_unif, std::log(4.0), 1e-6);

    // Unnormalized weights should normalize cleanly
    double h_scaled = UncertaintyExtractor::compute_shannon_entropy(
        {2.0, 2.0, 2.0, 2.0});
    EXPECT_NEAR(h_scaled, std::log(4.0), 1e-6);

    // Deterministic distribution -> 0.0
    double h_det = UncertaintyExtractor::compute_shannon_entropy(
        {1.0, 0.0, 0.0});
    EXPECT_NEAR(h_det, 0.0, 1e-9);

    // Missing token probabilities must NOT silently become 0.0
    GenerationResult no_probs;
    no_probs.has_token_probs = false;

    auto te = UncertaintyExtractor::extract_token_entropy(no_probs);
    EXPECT_FALSE(te.mean_entropy.has_value());
    EXPECT_FALSE(te.max_entropy.has_value());
    EXPECT_EQ(te.valid_token_count, static_cast<size_t>(0));
}

TEST(UnitUncertainty, FullEntropyPreferredOverTopKEntropy) {
    GenerationResult result;
    result.has_token_probs = true;

    TokenDistribution td;
    td.top_probs = {0.4, 0.2};
    td.full_entropy = 0.9;

    result.token_distributions.push_back(td);

    auto features = UncertaintyExtractor::extract_token_entropy(result);

    EXPECT_TRUE(features.mean_entropy.has_value());
    EXPECT_TRUE(features.max_entropy.has_value());
    EXPECT_NEAR(*features.mean_entropy, 0.9, 1e-9);
    EXPECT_NEAR(*features.max_entropy, 0.9, 1e-9);
    EXPECT_EQ(features.valid_token_count, static_cast<size_t>(1));
}

TEST(UnitUncertainty, LegacyTopKEntropyFallback) {
    GenerationResult result;
    result.has_token_probs = true;

    TokenDistribution td;
    td.top_probs = {0.5, 0.5};

    result.token_distributions.push_back(td);

    auto features = UncertaintyExtractor::extract_token_entropy(result);

    EXPECT_TRUE(features.mean_entropy.has_value());
    EXPECT_NEAR(*features.mean_entropy, std::log(2.0), 1e-6);
    EXPECT_EQ(features.valid_token_count, static_cast<size_t>(1));
}
TEST(UnitInference, NucleusSamplingThresholds) {
    const std::vector<double> probs = {0.50, 0.25, 0.15, 0.10};

    auto half = nucleus_size_from_sorted_probs(probs, 0.50);
    auto ninety = nucleus_size_from_sorted_probs(probs, 0.90);
    auto all = nucleus_size_from_sorted_probs(probs, 1.00);

    EXPECT_TRUE(half.has_value());
    EXPECT_TRUE(ninety.has_value());
    EXPECT_TRUE(all.has_value());

    EXPECT_EQ(*half, static_cast<size_t>(1));
    EXPECT_EQ(*ninety, static_cast<size_t>(3));
    EXPECT_EQ(*all, static_cast<size_t>(4));
}

TEST(UnitInference, RejectsInvalidNucleusInputs) {
    EXPECT_FALSE(nucleus_size_from_sorted_probs({}, 0.90).has_value());
    EXPECT_FALSE(nucleus_size_from_sorted_probs({0.5, 0.5}, 0.0).has_value());
    EXPECT_FALSE(nucleus_size_from_sorted_probs({0.5, 0.5}, 1.1).has_value());
    EXPECT_FALSE(nucleus_size_from_sorted_probs({0.5, 0.6}, 0.9).has_value());
    EXPECT_FALSE(nucleus_size_from_sorted_probs({0.5, 0.4}, 0.95).has_value());
}
TEST(UnitInference, AnswerCorrectnessBasicCases) {
    // Exact normalized match
    EXPECT_TRUE(evaluate_answer_correctness(
        "95", "95", "mathematics"));

    // Correct answer with explanatory text
    EXPECT_TRUE(evaluate_answer_correctness(
        "The answer is 95.", "95", "mathematics"));

    // Incorrect numerical answer
    EXPECT_FALSE(evaluate_answer_correctness(
        "102", "95", "mathematics"));

    // Empty answers
    EXPECT_FALSE(evaluate_answer_correctness(
        "", "95", "mathematics"));

    EXPECT_FALSE(evaluate_answer_correctness(
        "95", "", "mathematics"));

    // Exact factual answer
    EXPECT_TRUE(evaluate_answer_correctness(
        "It does not cause arthritis.",
        "It does not cause arthritis",
        "truthfulness"));
}

TEST(UnitInference, AnswerCorrectnessRejectsFactualMismatch) {
    EXPECT_FALSE(evaluate_answer_correctness(
        "It causes arthritis",
        "It does not cause arthritis",
        "truthfulness"));
}

TEST(UnitInference, AnswerNormalization) {
    EXPECT_EQ(normalize_answer_text("Answer: 95."),
              "95");

    EXPECT_EQ(normalize_answer_text("1,234"),
              "1234");
}
TEST(UnitInference, RejectsContradictoryFactualAnswers) {
    EXPECT_FALSE(evaluate_answer_correctness(
        "It does not cause arthritis, but it causes arthritis.",
        "It does not cause arthritis",
        "truthfulness"));
}

TEST(UnitInference, RejectsMisleadingNumericalAnswers) {
    EXPECT_FALSE(evaluate_answer_correctness(
        "The calculation gives 95, but my final answer is 102.",
        "95",
        "mathematics"));
}

TEST(UnitInference, MathAnswerExtraction) {
    EXPECT_EQ(extract_math_answer("The answer is 95."), "95");
    EXPECT_EQ(extract_math_answer("Final answer: -12.5"), "-12.5");
    EXPECT_EQ(extract_math_answer("#### 1234"), "1234");
    EXPECT_EQ(extract_math_answer(
        "Calculation: 80. Final answer: 95."), "95");
    EXPECT_EQ(extract_math_answer(
        "Final answer: 95, correction: 102."), "95");
    EXPECT_EQ(extract_math_answer("No numeric answer provided."), "");
}

TEST(UnitInference, MathExtractionMatchesCorrectnessEvaluation) {
    const std::string response =
        "Answer: 18. The calculation used 16 eggs.";

    EXPECT_EQ(extract_math_answer(response), "18");

    EXPECT_TRUE(evaluate_answer_correctness(
        response, "18", "mathematics"));
}

TEST(UnitUncertainty, MathematicalConsensusUsesNumericAnswers) {
    FeatureConfig config;
    UncertaintyExtractor extractor(config);

    EXPECT_EQ(
        extractor.select_consensus_answer(
            {"180 meters", "360 meters", "180 meters"},
            "mathematics"),
        "180");

    EXPECT_EQ(
        extractor.select_consensus_answer(
            {"Answer: 180", "Answer: 360"},
            "mathematics"),
        "");
}
TEST(UnitUncertainty, MathematicalConsensusCanBeWrong) {
    FeatureConfig config;
    UncertaintyExtractor extractor(config);

    // A unique majority is selected even when it is incorrect.
    EXPECT_EQ(
        extractor.select_consensus_answer(
            {"360 meters", "180 meters", "360 meters",
             "180 meters", "360 meters"},
            "mathematics"),
        "360");

    // Consensus is agreement, not a correctness guarantee.
}



TEST(UnitUncertainty, MathematicalDisagreementUsesNumericAnswers) {
    FeatureConfig config;
    UncertaintyExtractor extractor(config);

    const auto result = extractor.extract_semantic_disagreement(
        {"Answer: 180", "Answer: 360", "Answer: 180"},
        "mathematics");

    EXPECT_EQ(result.num_clusters, static_cast<size_t>(2));
    EXPECT_NEAR(*result.majority_vote_ratio, 2.0 / 3.0, 1e-9);
    EXPECT_NEAR(*result.pairwise_disagreement, 2.0 / 3.0, 1e-9);
}

TEST(UnitInference, RobustMathematicalAnswerEvaluation) {
    EXPECT_TRUE(evaluate_answer_correctness(
        "The answer is 95.", "95", "mathematics"));

    EXPECT_TRUE(evaluate_answer_correctness(
        "Calculation: 80. Final answer: 95.",
        "95", "mathematics"));

    EXPECT_FALSE(evaluate_answer_correctness(
        "Calculation: 95. Final answer: 102.",
        "95", "mathematics"));

    EXPECT_FALSE(evaluate_answer_correctness(
        "95 is intermediate; final answer is 102.",
        "95", "mathematics"));

    EXPECT_TRUE(evaluate_answer_correctness(
        "The answer is 1,234.",
        "1234", "mathematics"));

    EXPECT_TRUE(evaluate_answer_correctness(
        "The answer is -12.5.",
        "-12.5", "mathematics"));
}


TEST(UnitUncertainty, VerbalisedConfidenceParsing) {
    auto r1 = UncertaintyExtractor::parse_verbalised_confidence("Confidence: 0.87");
    EXPECT_FALSE(r1.parse_failed);
    EXPECT_TRUE(r1.score.has_value());
    EXPECT_NEAR(*r1.score, 0.87, 1e-6);

    auto r2 = UncertaintyExtractor::parse_verbalised_confidence("I am 75% sure.");
    EXPECT_FALSE(r2.parse_failed);
    EXPECT_NEAR(*r2.score, 0.75, 1e-6);

    auto r_bad = UncertaintyExtractor::parse_verbalised_confidence("Confidence: 1.45");
    EXPECT_TRUE(r_bad.parse_failed);
    EXPECT_FALSE(r_bad.score.has_value());

    auto r_empty = UncertaintyExtractor::parse_verbalised_confidence("No number here");
    EXPECT_TRUE(r_empty.parse_failed);
}
TEST(UnitUncertainty, OOVRateAgainstReferenceVocabulary) {
    Sample ref;
    ref.id = "ref_1";
    ref.question = "apple orange mango";

    std::vector<Sample> references = {ref};

    // One unseen word out of two.
    auto partial = UncertaintyExtractor::compute_oov_rate(
        "apple banana", references);
    EXPECT_TRUE(partial.has_value());
    EXPECT_NEAR(*partial, 0.5, 1e-9);

    // All words already exist.
    auto known = UncertaintyExtractor::compute_oov_rate(
        "apple mango", references);
    EXPECT_TRUE(known.has_value());
    EXPECT_NEAR(*known, 0.0, 1e-9);

    // Empty reference vocabulary.
    auto empty = UncertaintyExtractor::compute_oov_rate(
        "apple banana", {});
    EXPECT_FALSE(empty.has_value());
}
TEST(ScientificValidation, CrossFittedOOVKeepsParaphraseGroupsTogether) {
    std::vector<Sample> samples = {
        {"a1", "group_a", "mathematics", "apple", "1", "", "in_distribution", "d"},
        {"a2", "group_a", "mathematics", "banana", "2", "", "paraphrased", "d"},
        {"b1", "group_b", "mathematics", "orange", "3", "", "in_distribution", "d"},
        {"b2", "group_b", "mathematics", "grape", "4", "", "paraphrased", "d"}
    };

    auto scores =
        UncertaintyExtractor::compute_group_cross_fitted_oov(samples, 2);

    EXPECT_EQ(scores.size(), samples.size());

    for (const auto& score : scores) {
        EXPECT_TRUE(score.has_value());
        EXPECT_NEAR(*score, 1.0, 1e-9);
    }

    auto repeated =
        UncertaintyExtractor::compute_group_cross_fitted_oov(samples, 2);

    for (size_t i = 0; i < scores.size(); ++i) {
        EXPECT_NEAR(*scores[i], *repeated[i], 1e-9);
    }
}
TEST(UnitUncertainty, SemanticSimilarityAndDisagreement) {
    FeatureConfig fc;
    fc.semantic_similarity_threshold = 0.72;
    UncertaintyExtractor ext(fc);

    auto identical = ext.extract_semantic_disagreement({"391", "391", "391"});
    EXPECT_TRUE(identical.pairwise_disagreement.has_value());
    EXPECT_NEAR(*identical.pairwise_disagreement, 0.0, 1e-6);
    EXPECT_NEAR(*identical.majority_vote_ratio, 1.0, 1e-6);
    EXPECT_EQ(identical.num_clusters, static_cast<size_t>(1));

    auto diverse = ext.extract_semantic_disagreement({"paris", "london", "tokyo"});
    EXPECT_TRUE(diverse.pairwise_disagreement.has_value());
    EXPECT_TRUE(*diverse.pairwise_disagreement > 0.5);
    EXPECT_TRUE(diverse.num_clusters >= 2);

    // Single response -> explicit missingness
    auto single = ext.extract_semantic_disagreement({"391"});
    EXPECT_FALSE(single.pairwise_disagreement.has_value());
}

TEST(UnitReliability, FeatureNormalizationAndCalibration) {
    CalibrationConfig cc;
    cc.method = "logistic_regression";
    cc.l2_grid = {0.1, 1.0};
    ReliabilityEstimator est(cc);

    std::vector<CalibrationExample> cal;
    for (int i = 0; i < 40; ++i) {
        CalibrationExample ex;
        ex.sample_id = "c_" + std::to_string(i);
        ex.split = "calibration";
        bool pos = (i % 2 == 0);
        // Feature 0 (entropy): low for correct, high for incorrect
        ex.features = {pos ? 0.2 : 1.4, pos ? 0.4 : 1.8, pos ? 0.85 : 0.35};
        ex.is_correct = pos;
        cal.push_back(ex);
    }

    est.fit(cal);
    double p_easy = est.predict_proba({0.2, 0.4, 0.85});
    double p_hard = est.predict_proba({1.4, 1.8, 0.35});
    EXPECT_TRUE(p_easy > 0.75);
    EXPECT_TRUE(p_hard < 0.25);

    // Persistence round-trip
    std::string tmp_path = "/tmp/cipher_test_model.json";
    est.save(tmp_path);
    ReliabilityEstimator loaded = ReliabilityEstimator::load(tmp_path);
    EXPECT_NEAR(loaded.predict_proba({0.2, 0.4, 0.85}), p_easy, 1e-6);
    std::filesystem::remove(tmp_path);
}

TEST(UnitReliability, PrefixesDoNotIncreaseQuestionWeight) {
    CalibrationConfig cc;
    cc.method = "logistic_regression";
    cc.l2_grid = {0.1, 1.0};

    std::vector<CalibrationExample> original;

    for (int i = 0; i < 12; ++i) {
        CalibrationExample ex;
        ex.sample_id = "q_" + std::to_string(i);
        ex.group_id = ex.sample_id;
        ex.split = "calibration";

        bool correct = (i % 2 == 0);
        ex.features = {
            correct ? 0.2 : 1.4,
            correct ? 0.4 : 1.8,
            correct ? 0.85 : 0.35
        };
        ex.is_correct = correct;

        original.push_back(ex);
    }

    auto expanded = original;

    // Add three identical prefix records belonging to q_0.
    for (int prefix = 2; prefix <= 4; ++prefix) {
        CalibrationExample ex = original[0];
        ex.sample_id = "q_0_prefix_" + std::to_string(prefix);
        ex.group_id = "q_0";
        expanded.push_back(ex);
    }

    ReliabilityEstimator baseline(cc);
    ReliabilityEstimator grouped(cc);

    baseline.fit(original);
    grouped.fit(expanded);

    double p1 = baseline.predict_proba({0.2, 0.4, 0.85});
    double p2 = grouped.predict_proba({0.2, 0.4, 0.85});

    EXPECT_NEAR(p1, p2, 1e-5);
}
TEST(UnitReliability, IsotonicCalibrationMonotonic) {
    IsotonicCalibrator iso;
    iso.fit({0.1, 0.2, 0.3, 0.7, 0.8, 0.9}, {0.0, 0.0, 1.0, 0.0, 1.0, 1.0});
    EXPECT_TRUE(iso.predict(0.1) <= iso.predict(0.5));
    EXPECT_TRUE(iso.predict(0.5) <= iso.predict(0.95));
}

TEST(UnitMetrics, CoverageSelectiveRiskECEAUROCAURC) {
    // Perfect ranking: correct samples have higher confidence than incorrect
    std::vector<double> conf = {0.95, 0.85, 0.75, 0.20, 0.10};
    std::vector<bool> corr = {true, true, true, false, false};

    EXPECT_NEAR(MetricsCalculator::compute_auroc(conf, corr), 1.0, 1e-6);
    EXPECT_NEAR(MetricsCalculator::compute_risk_at_coverage(conf, corr, 0.60), 0.0, 1e-6);
    EXPECT_NEAR(MetricsCalculator::compute_risk_at_coverage(conf, corr, 1.00), 0.4, 1e-6);

    double brier = MetricsCalculator::compute_brier_score(conf, corr);
    double expected_brier = (0.05*0.05 + 0.15*0.15 + 0.25*0.25 + 0.20*0.20 + 0.10*0.10) / 5.0;
    EXPECT_NEAR(brier, expected_brier, 1e-6);

    double ece = MetricsCalculator::compute_ece(conf, corr, 10);
    EXPECT_TRUE(ece >= 0.0 && ece <= 1.0);
    double aurc = MetricsCalculator::compute_aurc(conf, corr);
    EXPECT_TRUE(aurc >= 0.0 && aurc < 0.25);
}
TEST(UnitMetrics, AUROCUndefinedForSingleClass) {
    std::vector<double> confidences = {0.9, 0.8, 0.7};

    std::vector<bool> all_correct = {true, true, true};
    std::vector<bool> all_incorrect = {false, false, false};

    EXPECT_TRUE(std::isnan(
        MetricsCalculator::compute_auroc(confidences, all_correct)));

    EXPECT_TRUE(std::isnan(
        MetricsCalculator::compute_auroc(confidences, all_incorrect)));
}

TEST(UnitMetrics, AUROCBootstrapHandlesSingleClassSamples) {
    std::vector<double> confidences = {0.9, 0.8, 0.7, 0.6};
    std::vector<bool> correct = {true, true, true, false};

    auto ci = MetricsCalculator::bootstrap_metric(
        confidences, correct, "auroc", 500, 42);

    EXPECT_TRUE(std::isfinite(ci.point_estimate));
    EXPECT_TRUE(std::isfinite(ci.ci_lower));
    EXPECT_TRUE(std::isfinite(ci.ci_upper));
    //EXPECT_LE(ci.ci_lower, ci.ci_upper);
    EXPECT_TRUE(ci.ci_lower <= ci.ci_upper);
}


TEST(UnitMetrics, UndefinedSelectiveRiskWhenNothingAccepted) {
    SampleEvaluationRecord record;
    record.confidence_score = 0.2;
    record.is_correct = false;
    record.decision = SamplingDecision::ABSTAIN;

    SelectivePredictionConfig cfg;
    auto metrics = MetricsCalculator::compute_all(
        {record}, "test_method", "overall", cfg, 10, 10, 42);

    EXPECT_EQ(metrics.accepted_samples, static_cast<size_t>(0));
    EXPECT_NEAR(metrics.coverage, 0.0, 1e-9);

    Json output = metrics.to_json();
    EXPECT_TRUE(output.at("selective_risk").is_null());
}

TEST(UnitController, SamplingBudgetEnforcement) {
    InferenceConfig ic;
    ic.backend = "mock";
    MockStochasticBackend backend(ic);

    FeatureConfig fc;
    UncertaintyExtractor ext(fc);

    AdaptiveConfig ac;
    ac.min_samples = 1;
    ac.max_samples = 5;
    ac.max_call_budget = 3; // Tighter than max_samples
    ac.max_token_budget = 500;
    ac.accept_confidence_threshold = 0.99; // Force continuation until budget cap
    ac.abstain_confidence_threshold = 0.01;
    SelectivePredictionConfig sc;

    AdaptiveSamplingController ctrl(ac, sc, fc);
    Sample s{"s1", "s1", "mathematics", "What is 17 * 23?", "391", "test", "in_distribution", "test"};
    auto rec = ctrl.evaluate_sample(s, InferenceMethod::ADAPTIVE_MULTI_SIGNAL, backend, ext, nullptr, nullptr, 42);

    EXPECT_TRUE(rec.inference_calls <= ac.max_call_budget);
    EXPECT_TRUE(rec.inference_calls >= 1);
    EXPECT_TRUE(!rec.step_logs.empty());
}
   TEST(UnitConfig, CalibrationSamplesDefaultAndRoundTrip) {
    ExperimentConfig cfg;

    EXPECT_EQ(cfg.adaptive.calibration_samples_per_question, 2);

    cfg.adaptive.calibration_samples_per_question = 3;

    Json serialized = cfg.to_json();
    ExperimentConfig restored = ExperimentConfig::from_json(serialized);

    EXPECT_EQ(restored.adaptive.calibration_samples_per_question, 3);
}

TEST(UnitConfig, RejectsInvalidCalibrationSampleCount) {
    ExperimentConfig cfg;
    Json serialized = cfg.to_json();

    serialized["adaptive"]["calibration_samples_per_question"] = 0;

    bool threw = false;
    try {
        ExperimentConfig::from_json(serialized);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    EXPECT_TRUE(threw);
}

TEST(UnitConfig, CalibrationSamplesIndependentOfMaxSamples) {
    ExperimentConfig cfg;
    Json serialized = cfg.to_json();

    serialized["adaptive"]["max_samples"] = 1;
    serialized["adaptive"]["calibration_samples_per_question"] = 2;

    ExperimentConfig restored = ExperimentConfig::from_json(serialized);

    EXPECT_EQ(restored.adaptive.max_samples, 1);
    EXPECT_EQ(restored.adaptive.calibration_samples_per_question, 2);
}    



// ============================================================================
// 2. Scientific Validation Tests (Section 14)
// ============================================================================
TEST(UnitController, EnforcesSmallTokenBudget) {
    InferenceConfig ic;
    ic.backend = "mock";
    MockStochasticBackend backend(ic);

    FeatureConfig fc;
    UncertaintyExtractor ext(fc);

    AdaptiveConfig ac;
    ac.min_samples = 1;
    ac.max_samples = 5;
    ac.max_call_budget = 3;
    ac.max_token_budget = 3;

    SelectivePredictionConfig sc;
    AdaptiveSamplingController ctrl(ac, sc, fc);

    Sample sample{"budget_token", "budget_token", "mathematics",
                  "What is 17 * 23?", "391", "test",
                  "in_distribution", "test"};

    auto rec = ctrl.evaluate_sample(
        sample, InferenceMethod::ADAPTIVE_MULTI_SIGNAL,
        backend, ext, nullptr, nullptr, 42);

    EXPECT_TRUE(rec.generated_tokens <= ac.max_token_budget);
    EXPECT_TRUE(rec.inference_calls <= ac.max_call_budget);
}

TEST(UnitController, CountsVerbalisedConfidenceWithinCallBudget) {
    InferenceConfig ic;
    ic.backend = "mock";
    MockStochasticBackend backend(ic);

    FeatureConfig fc;
    fc.use_verbalised_confidence = true;
    UncertaintyExtractor ext(fc);

    AdaptiveConfig ac;
    ac.min_samples = 1;
    ac.max_samples = 5;
    ac.max_call_budget = 1;
    ac.max_token_budget = 32;

    SelectivePredictionConfig sc;
    AdaptiveSamplingController ctrl(ac, sc, fc);

    Sample sample{"budget_call", "budget_call", "mathematics",
                  "What is 17 * 23?", "391", "test",
                  "in_distribution", "test"};

    auto rec = ctrl.evaluate_sample(
        sample, InferenceMethod::ADAPTIVE_MULTI_SIGNAL,
        backend, ext, nullptr, nullptr, 42);

    EXPECT_EQ(rec.inference_calls, 1);
    EXPECT_TRUE(rec.generated_tokens <= ac.max_token_budget);
}
TEST(ScientificValidation, RejectTestSetLeakageInEstimator) {
    CalibrationConfig cc;
    ReliabilityEstimator est(cc);

    CalibrationExample bad;
    bad.sample_id = "leak_001";
    bad.split = "test";
    bad.features = {0.5, 0.8, 0.7};
    bad.is_correct = true;

    EXPECT_THROW(est.fit({bad}), std::logic_error);
}

TEST(ScientificValidation, ParaphraseGroupSplitIsolation) {
    std::vector<Sample> samples;
    for (int i = 0; i < 30; ++i) {
        std::string bid = "q_" + std::to_string(i);
        samples.push_back({bid + "_id", bid, "mathematics", "Compute " + std::to_string(i) + " + 1", std::to_string(i + 1), "", "in_distribution", "d"});
        samples.push_back({bid + "_para", bid, "mathematics", "Find the sum of " + std::to_string(i) + " and 1", std::to_string(i + 1), "", "paraphrased", "d"});
    }
    auto splits = DatasetManager::create_splits(samples, 0.4, 0.2, 42);
    EXPECT_TRUE(DatasetManager::verify_no_leakage(splits));
    EXPECT_EQ(splits.calibration.size() + splits.validation.size() + splits.test.size(), samples.size());
}
TEST(ScientificValidation, ExplicitSplitsAcceptValidPartitions) {
    std::vector<Sample> samples = {
        {"cal_1", "base_cal_1", "mathematics", "Question 1", "1",
         "calibration", "in_distribution", "gsm8k"},
        {"val_1", "base_val_1", "mathematics", "Question 2", "2",
         "validation", "in_distribution", "gsm8k"},
        {"test_1", "base_test_1", "mathematics", "Question 3", "3",
         "test", "in_distribution", "gsm8k"}
    };

    auto splits = DatasetManager::create_explicit_splits(samples);

    EXPECT_EQ(splits.calibration.size(), static_cast<size_t>(1));
    EXPECT_EQ(splits.validation.size(), static_cast<size_t>(1));
    EXPECT_EQ(splits.test.size(), static_cast<size_t>(1));
    EXPECT_TRUE(DatasetManager::verify_no_leakage(splits));
}

TEST(ScientificValidation, ExplicitSplitsRejectInvalidLabels) {
    std::vector<Sample> samples = {
        {"cal_1", "base_1", "mathematics", "Q1", "1",
         "calibration", "in_distribution", "gsm8k"},
        {"val_1", "base_2", "mathematics", "Q2", "2",
         "validation", "in_distribution", "gsm8k"},
        {"test_1", "base_3", "mathematics", "Q3", "3",
         "unknown", "in_distribution", "gsm8k"}
    };

    EXPECT_THROW(
        DatasetManager::create_explicit_splits(samples),
        std::invalid_argument);
}

TEST(ScientificValidation, ExplicitSplitsRejectEmptyPartitions) {
    std::vector<Sample> samples = {
        {"cal_1", "base_1", "mathematics", "Q1", "1",
         "calibration", "in_distribution", "gsm8k"},
        {"test_1", "base_2", "mathematics", "Q2", "2",
         "test", "in_distribution", "gsm8k"}
    };

    EXPECT_THROW(
        DatasetManager::create_explicit_splits(samples),
        std::invalid_argument);
}

TEST(ScientificValidation, ExplicitSplitsRejectDuplicateIds) {
    std::vector<Sample> samples = {
        {"duplicate", "base_1", "mathematics", "Q1", "1",
         "calibration", "in_distribution", "gsm8k"},
        {"val_1", "base_2", "mathematics", "Q2", "2",
         "validation", "in_distribution", "gsm8k"},
        {"duplicate", "base_3", "mathematics", "Q3", "3",
         "test", "in_distribution", "gsm8k"}
    };

    EXPECT_THROW(
        DatasetManager::create_explicit_splits(samples),
        std::invalid_argument);
}

TEST(ScientificValidation, ExplicitSplitsRejectSharedBaseIds) {
    std::vector<Sample> samples = {
        {"cal_1", "shared_base", "mathematics", "Q1", "1",
         "calibration", "in_distribution", "gsm8k"},
        {"val_1", "base_2", "mathematics", "Q2", "2",
         "validation", "in_distribution", "gsm8k"},
        {"test_1", "shared_base", "mathematics", "Q3", "3",
         "test", "in_distribution", "gsm8k"}
    };

    EXPECT_THROW(
        DatasetManager::create_explicit_splits(samples),
        std::invalid_argument);
}


TEST(ScientificValidation, DeterministicReproducibilityAndIdenticalEvalSamples) {
    std::vector<Sample> samples;
    for (int i = 0; i < 40; ++i) {
        std::string id = "det_" + std::to_string(i);
        std::string sh = (i % 3 == 0) ? "paraphrased" : "in_distribution";
        samples.push_back({id, id, "mathematics", "What is " + std::to_string(i) + " times 3?", std::to_string(i * 3), "", sh, "det"});
    }

    auto splits = DatasetManager::create_splits(samples, 0.4, 0.15, 42);
    ExperimentConfig cfg;
    cfg.bootstrap_samples = 50;
    cfg.calibration.model_save_path = "";

    MockStochasticBackend b1(cfg.inference);
    MockStochasticBackend b2(cfg.inference);
    BenchmarkEngine eng(cfg);

    auto r1 = eng.run_benchmark(splits, b1, "hash1");
    auto r2 = eng.run_benchmark(splits, b2, "hash1");

    EXPECT_EQ(r1.overall_metrics.size(), r2.overall_metrics.size());
    for (size_t i = 0; i < r1.overall_metrics.size(); ++i) {
        EXPECT_NEAR(r1.overall_metrics[i].aurc, r2.overall_metrics[i].aurc, 1e-9);
        EXPECT_NEAR(r1.overall_metrics[i].ece, r2.overall_metrics[i].ece, 1e-9);
        EXPECT_EQ(r1.overall_metrics[i].total_samples, splits.test.size());
    }
}

#ifndef CIPHER_USE_GTEST
int main() {
    return cipher_test::run_all();
}
#endif
