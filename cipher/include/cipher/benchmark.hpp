#pragma once

#include "cipher/adaptive_controller.hpp"
#include "cipher/config.hpp"
#include "cipher/json.hpp"
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cipher {

struct RiskCoveragePoint {
    double threshold = 0.0;
    double coverage = 0.0;
    double selective_risk = 0.0;
    size_t accepted_count = 0;
};

struct CalibrationBin {
    double bin_lower = 0.0;
    double bin_upper = 0.0;
    double mean_confidence = 0.0;
    double empirical_accuracy = 0.0;
    size_t count = 0;
};

struct BootstrapCI {
    double point_estimate = 0.0;
    double ci_lower = 0.0;
    double ci_upper = 0.0;
};

struct EvaluationMetrics {
    std::string method_name;
    std::string condition_label; // "overall", "in_distribution", "paraphrased", "complex", "cross_domain"
    size_t total_samples = 0;
    size_t accepted_samples = 0;

    double accuracy = 0.0;
    double coverage = 0.0;
    double selective_risk = 0.0;

    double ece = 0.0;
    double brier_score = 0.0;
    double auroc = 0.0;
    double aurc = 0.0;

    std::map<std::string, double> risk_at_coverage; // e.g. "0.50" -> risk

    double avg_inference_calls = 0.0;
    double avg_generated_tokens = 0.0;
    double p50_latency_ms = 0.0;
    double p95_latency_ms = 0.0;
    double peak_memory_mb = 0.0;

    BootstrapCI aurc_ci;
    BootstrapCI ece_ci;
    BootstrapCI auroc_ci;

    std::vector<RiskCoveragePoint> risk_coverage_curve;
    std::vector<CalibrationBin> calibration_bins;

    Json to_json() const;
};

class MetricsCalculator {
public:
    static double compute_ece(const std::vector<double>& confidences,
                              const std::vector<bool>& correct,
                              int num_bins = 10,
                              std::vector<CalibrationBin>* out_bins = nullptr);

    static double compute_brier_score(const std::vector<double>& confidences,
                                      const std::vector<bool>& correct);

    static double compute_auroc(const std::vector<double>& confidences,
                                const std::vector<bool>& correct);

    static std::vector<RiskCoveragePoint> compute_risk_coverage_curve(
        const std::vector<double>& confidences,
        const std::vector<bool>& correct);

    static double compute_aurc(const std::vector<double>& confidences,
                               const std::vector<bool>& correct);

    static double compute_risk_at_coverage(const std::vector<double>& confidences,
                                           const std::vector<bool>& correct,
                                           double target_coverage);

    static double compute_percentile(std::vector<double> values, double percentile);

    static BootstrapCI bootstrap_metric(const std::vector<double>& confidences,
                                        const std::vector<bool>& correct,
                                        const std::string& metric_name,
                                        int num_bootstrap,
                                        uint64_t seed,
                                        int ece_bins = 10);

    static EvaluationMetrics compute_all(const std::vector<SampleEvaluationRecord>& records,
                                         const std::string& method_name,
                                         const std::string& condition_label,
                                         const SelectivePredictionConfig& selective_cfg,
                                         int ece_bins,
                                         int bootstrap_samples,
                                         uint64_t seed);

    static double get_peak_rss_mb();
};

struct BenchmarkResult {
    std::string experiment_id;
    std::string timestamp_utc;
    ModelMetadata model_meta;
    std::string dataset_hash;
    std::vector<EvaluationMetrics> overall_metrics;
    std::vector<EvaluationMetrics> shifted_metrics;
    std::map<std::string, std::vector<SampleEvaluationRecord>> per_method_records;
    std::vector<std::string> excluded_methods;
    // Calibration and validation compute overhead.
    size_t calibration_samples = 0;
    size_t calibration_inference_calls = 0;
    size_t calibration_generated_tokens = 0;
    size_t validation_samples = 0;
    size_t validation_inference_calls = 0;
    size_t validation_generated_tokens = 0;
    Json to_json() const;
    void export_csv(const std::string& path) const;
    void export_json(const std::string& path) const;
    void export_sample_logs_jsonl(const std::string& path) const;
};

struct AblationEntry {
    std::string ablation_name;
    std::string description;
    EvaluationMetrics overall;
    std::map<std::string, EvaluationMetrics> by_shift;
    Json to_json() const;
};

class BenchmarkEngine {
public:
    explicit BenchmarkEngine(const ExperimentConfig& config);

    BenchmarkResult run_benchmark(const DatasetSplits& splits,
                                  InferenceBackend& backend,
                                  const std::string& dataset_hash) const;

    std::vector<AblationEntry> run_ablations(const DatasetSplits& splits,
                                             InferenceBackend& backend,
                                             const std::string& dataset_hash) const;

private:
    ExperimentConfig config_;
};

} // namespace cipher
