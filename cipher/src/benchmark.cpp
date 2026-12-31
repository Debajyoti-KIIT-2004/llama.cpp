#include "cipher/benchmark.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include<limits>
#include <map>
#if defined(__linux__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace cipher {

namespace {

std::string current_utc_iso8601() {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm utc_tm{};
#if defined(_WIN32)
    gmtime_s(&utc_tm, &t);
#else
    gmtime_r(&t, &utc_tm);
#endif
    std::ostringstream oss;
    oss << std::put_time(&utc_tm, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

std::string format_coverage_key(double cov) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << cov;
    return oss.str();
}

} // namespace

// ============================================================================
// MetricsCalculator
// ============================================================================
double MetricsCalculator::compute_ece(const std::vector<double>& confidences,
                                      const std::vector<bool>& correct,
                                      int num_bins,
                                      std::vector<CalibrationBin>* out_bins) {
    if (confidences.empty() || confidences.size() != correct.size() || num_bins <= 0) return 0.0;

    std::vector<CalibrationBin> bins(static_cast<size_t>(num_bins));
    for (int b = 0; b < num_bins; ++b) {
        bins[b].bin_lower = static_cast<double>(b) / static_cast<double>(num_bins);
        bins[b].bin_upper = static_cast<double>(b + 1) / static_cast<double>(num_bins);
    }

    for (size_t i = 0; i < confidences.size(); ++i) {
        double c = std::clamp(confidences[i], 0.0, 1.0);
        int idx = std::min(num_bins - 1, static_cast<int>(c * static_cast<double>(num_bins)));
        bins[idx].mean_confidence += c;
        bins[idx].empirical_accuracy += correct[i] ? 1.0 : 0.0;
        bins[idx].count++;
    }

    double ece = 0.0;
    double n = static_cast<double>(confidences.size());
    for (auto& b : bins) {
        if (b.count > 0) {
            b.mean_confidence /= static_cast<double>(b.count);
            b.empirical_accuracy /= static_cast<double>(b.count);
            ece += (static_cast<double>(b.count) / n) * std::abs(b.empirical_accuracy - b.mean_confidence);
        }
    }
    if (out_bins) *out_bins = std::move(bins);
    return ece;
}

double MetricsCalculator::compute_brier_score(const std::vector<double>& confidences,
                                              const std::vector<bool>& correct) {
    if (confidences.empty() || confidences.size() != correct.size()) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < confidences.size(); ++i) {
        double diff = std::clamp(confidences[i], 0.0, 1.0) - (correct[i] ? 1.0 : 0.0);
        sum += diff * diff;
    }
    return sum / static_cast<double>(confidences.size());
}

double MetricsCalculator::compute_auroc(const std::vector<double>& confidences,
                                        const std::vector<bool>& correct) {
    if (confidences.empty() || confidences.size() != correct.size()) return 0.5;

    // Exact Mann-Whitney U statistic with tie handling (positive class = correct == true)
    size_t n = confidences.size();
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return confidences[a] < confidences[b]; });

    double n_pos = 0.0, n_neg = 0.0;
    for (bool c : correct) {
        if (c) n_pos += 1.0;
        else n_neg += 1.0;
    }
    //if (n_pos == 0.0 || n_neg == 0.0) return 0.5;
    if (n_pos == 0.0 || n_neg == 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
   }
    double rank_sum_pos = 0.0;
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j + 1 < n && std::abs(confidences[idx[j + 1]] - confidences[idx[i]]) <= 1e-12) {
            ++j;
        }
        double avg_rank = 0.5 * (static_cast<double>(i + 1) + static_cast<double>(j + 1));
        for (size_t k = i; k <= j; ++k) {
            if (correct[idx[k]]) rank_sum_pos += avg_rank;
        }
        i = j + 1;
    }

    double u = rank_sum_pos - (n_pos * (n_pos + 1.0)) / 2.0;
    return std::clamp(u / (n_pos * n_neg), 0.0, 1.0);
}

std::vector<RiskCoveragePoint> MetricsCalculator::compute_risk_coverage_curve(
    const std::vector<double>& confidences,
    const std::vector<bool>& correct) {
    std::vector<RiskCoveragePoint> curve;
    if (confidences.empty() || confidences.size() != correct.size()) return curve;

    size_t n = confidences.size();
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    // Sort descending by confidence
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        if (std::abs(confidences[a] - confidences[b]) > 1e-12) return confidences[a] > confidences[b];
        return a < b;
    });

    size_t errors = 0;
    curve.reserve(n);
    for (size_t k = 0; k < n; ++k) {
        if (!correct[idx[k]]) errors++;
        RiskCoveragePoint pt;
        pt.threshold = confidences[idx[k]];
        pt.accepted_count = k + 1;
        pt.coverage = static_cast<double>(k + 1) / static_cast<double>(n);
        pt.selective_risk = static_cast<double>(errors) / static_cast<double>(k + 1);
        curve.push_back(pt);
    }
    return curve;
}

double MetricsCalculator::compute_aurc(const std::vector<double>& confidences,
                                       const std::vector<bool>& correct) {
    auto curve = compute_risk_coverage_curve(confidences, correct);
    if (curve.empty()) return 0.0;
    // Standard Geifman & El-Yaniv AURC: mean selective risk over all 1..N coverage points
    double sum_risk = 0.0;
    for (const auto& pt : curve) sum_risk += pt.selective_risk;
    return sum_risk / static_cast<double>(curve.size());
}

double MetricsCalculator::compute_risk_at_coverage(const std::vector<double>& confidences,
                                                   const std::vector<bool>& correct,
                                                   double target_coverage) {
    auto curve = compute_risk_coverage_curve(confidences, correct);
    if (curve.empty()) return 0.0;
    size_t k = static_cast<size_t>(std::ceil(std::clamp(target_coverage, 0.0, 1.0) * static_cast<double>(curve.size())));
    if (k == 0) k = 1;
    if (k > curve.size()) k = curve.size();
    return curve[k - 1].selective_risk;
}

double MetricsCalculator::compute_percentile(std::vector<double> values, double percentile) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    double pos = std::clamp(percentile, 0.0, 100.0) / 100.0 * static_cast<double>(values.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = static_cast<size_t>(std::ceil(pos));
    double frac = pos - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

BootstrapCI MetricsCalculator::bootstrap_metric(const std::vector<double>& confidences,
                                                const std::vector<bool>& correct,
                                                const std::string& metric_name,
                                                int num_bootstrap,
                                                uint64_t seed,
                                                int ece_bins) {
    BootstrapCI ci;
    if (confidences.empty()) return ci;

    auto eval_fn = [&](const std::vector<double>& c, const std::vector<bool>& y) -> double {
        if (metric_name == "aurc") return compute_aurc(c, y);
        if (metric_name == "ece") return compute_ece(c, y, ece_bins);
        if (metric_name == "auroc") return compute_auroc(c, y);
        return compute_brier_score(c, y);
    };

    ci.point_estimate = eval_fn(confidences, correct);
    if (num_bootstrap <= 1) {
        ci.ci_lower = ci.point_estimate;
        ci.ci_upper = ci.point_estimate;
        return ci;
    }

    size_t n = confidences.size();
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<size_t> dist(0, n - 1);

    std::vector<double> boot_vals;
    boot_vals.reserve(static_cast<size_t>(num_bootstrap));
    std::vector<double> bc(n);
    std::vector<bool> by(n);

    for (int b = 0; b < num_bootstrap; ++b) {
        for (size_t i = 0; i < n; ++i) {
            size_t j = dist(rng);
            bc[i] = confidences[j];
            by[i] = correct[j];
        }
       // boot_vals.push_back(eval_fn(bc, by));
       double value = eval_fn(bc, by);

     // Skip undefined bootstrap estimates, such as single-class AUROC samples.
       if (std::isfinite(value)) {
       boot_vals.push_back(value);
      }
    }

    if (boot_vals.empty()) {
    ci.ci_lower = std::numeric_limits<double>::quiet_NaN();
    ci.ci_upper = std::numeric_limits<double>::quiet_NaN();
    return ci;
    }

  ci.ci_lower = compute_percentile(boot_vals, 2.5);
  ci.ci_upper = compute_percentile(boot_vals, 97.5);
    return ci;
}

double MetricsCalculator::get_peak_rss_mb() {
#if defined(__linux__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
#elif defined(__APPLE__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

EvaluationMetrics MetricsCalculator::compute_all(const std::vector<SampleEvaluationRecord>& records,
                                                 const std::string& method_name,
                                                 const std::string& condition_label,
                                                 const SelectivePredictionConfig& selective_cfg,
                                                 int ece_bins,
                                                 int bootstrap_samples,
                                                 uint64_t seed) {
    EvaluationMetrics m;
    m.method_name = method_name;
    m.condition_label = condition_label;
    m.total_samples = records.size();
    m.peak_memory_mb = get_peak_rss_mb();
    if (records.empty()) return m;

    std::vector<double> confs;
    std::vector<bool> corr;
    std::vector<double> latencies;
    confs.reserve(records.size());
    corr.reserve(records.size());
    latencies.reserve(records.size());

    size_t correct_total = 0;
    size_t accepted = 0;
    size_t accepted_errors = 0;
    double total_calls = 0.0;
    double total_tokens = 0.0;

    for (const auto& r : records) {
        confs.push_back(r.confidence_score);
        corr.push_back(r.is_correct);
        latencies.push_back(r.total_latency_ms);
        if (r.is_correct) correct_total++;
        if (r.decision == SamplingDecision::ACCEPT) {
            accepted++;
            if (!r.is_correct) accepted_errors++;
        }
        total_calls += static_cast<double>(r.inference_calls);
        total_tokens += static_cast<double>(r.generated_tokens);
    }

    double n = static_cast<double>(records.size());
    m.accepted_samples = accepted;
    m.accuracy = static_cast<double>(correct_total) / n;
    m.coverage = static_cast<double>(accepted) / n;
    m.selective_risk = (accepted > 0) ? (static_cast<double>(accepted_errors) / static_cast<double>(accepted)) : 0.0;

    m.ece = compute_ece(confs, corr, ece_bins, &m.calibration_bins);
    m.brier_score = compute_brier_score(confs, corr);
    m.auroc = compute_auroc(confs, corr);
    m.risk_coverage_curve = compute_risk_coverage_curve(confs, corr);
    m.aurc = compute_aurc(confs, corr);

    for (double cov : selective_cfg.target_coverages) {
        m.risk_at_coverage[format_coverage_key(cov)] = compute_risk_at_coverage(confs, corr, cov);
    }

    m.avg_inference_calls = total_calls / n;
    m.avg_generated_tokens = total_tokens / n;
    m.p50_latency_ms = compute_percentile(latencies, 50.0);
    m.p95_latency_ms = compute_percentile(latencies, 95.0);

    m.aurc_ci = bootstrap_metric(confs, corr, "aurc", bootstrap_samples, seed + 11, ece_bins);
    m.ece_ci = bootstrap_metric(confs, corr, "ece", bootstrap_samples, seed + 23, ece_bins);
    m.auroc_ci = bootstrap_metric(confs, corr, "auroc", bootstrap_samples, seed + 37, ece_bins);

    return m;
}

Json EvaluationMetrics::to_json() const {
    Json j = Json::object();
    j["method"] = method_name;
    j["condition"] = condition_label;
    j["total_samples"] = static_cast<int64_t>(total_samples);
    j["accepted_samples"] = static_cast<int64_t>(accepted_samples);
    j["accuracy"] = accuracy;
    j["coverage"] = coverage;
    // Undefined when no predictions are accepted.
    j["selective_risk"] = accepted_samples > 0
        ? Json(selective_risk) : Json(nullptr);
    j["ece"] = ece;
    j["brier_score"] = brier_score;

// AUROC convention:
// Positive class = correct prediction.
// Higher confidence indicates a greater likelihood of correctness.
j["auroc"] = auroc;
j["auroc_definition"] = "correctness_auroc";
j["auroc_positive_class"] = "correct";
j["auroc_score"] = "confidence";

j["error_detection_auroc"] = auroc;
j["error_detection_auroc_definition"] = "error_detection_auroc";
j["error_detection_auroc_positive_class"] = "incorrect";
j["error_detection_auroc_score"] = "1-confidence";

j["aurc"] = aurc;
    j["avg_inference_calls"] = avg_inference_calls;
    j["avg_generated_tokens"] = avg_generated_tokens;
    j["p50_latency_ms"] = p50_latency_ms;
    j["p95_latency_ms"] = p95_latency_ms;
    j["peak_memory_mb"] = peak_memory_mb;

    Json rac = Json::object();
    for (const auto& [k, v] : risk_at_coverage) rac[k] = v;
    j["risk_at_coverage"] = std::move(rac);

    auto ci_json = [](const BootstrapCI& ci) {
        Json c = Json::object();
        c["estimate"] = ci.point_estimate;
        c["ci_lower"] = ci.ci_lower;
        c["ci_upper"] = ci.ci_upper;
        return c;
    };
    j["aurc_ci"] = ci_json(aurc_ci);
    j["ece_ci"] = ci_json(ece_ci);
    j["auroc_ci"] = ci_json(auroc_ci);

    Json rc = Json::array();
    // Subsample curve to <= 100 points for compact JSON
    size_t stride = std::max<size_t>(1, risk_coverage_curve.size() / 100);
    for (size_t i = 0; i < risk_coverage_curve.size(); i += stride) {
        const auto& pt = risk_coverage_curve[i];
        Json pj = Json::object();
        pj["coverage"] = pt.coverage;
        pj["selective_risk"] = pt.selective_risk;
        pj["threshold"] = pt.threshold;
        rc.push_back(std::move(pj));
    }
    j["risk_coverage_curve"] = std::move(rc);

    Json cb = Json::array();
    for (const auto& b : calibration_bins) {
        Json bj = Json::object();
        bj["bin_lower"] = b.bin_lower;
        bj["bin_upper"] = b.bin_upper;
        bj["mean_confidence"] = b.mean_confidence;
        bj["empirical_accuracy"] = b.empirical_accuracy;
        bj["count"] = static_cast<int64_t>(b.count);
        cb.push_back(std::move(bj));
    }
    j["calibration_bins"] = std::move(cb);
    return j;
}

// ============================================================================
// BenchmarkResult Exporters
// ============================================================================
Json BenchmarkResult::to_json() const {
    Json j = Json::object();
    j["experiment_id"] = experiment_id;
    j["timestamp_utc"] = timestamp_utc;
    j["dataset_hash"] = dataset_hash;

    Json mm = Json::object();
    mm["backend_name"] = model_meta.backend_name;
    mm["model_id"] = model_meta.model_id;
    mm["quantization"] = model_meta.quantization;
    mm["model_hash"] = model_meta.model_hash;
    mm["context_length"] = model_meta.context_length;
    mm["is_simulated"] = model_meta.is_simulated;
    j["model_metadata"] = std::move(mm);

    Json ov = Json::array();
    for (const auto& m : overall_metrics) ov.push_back(m.to_json());
    j["overall_metrics"] = std::move(ov);

    Json sh = Json::array();
    for (const auto& m : shifted_metrics) sh.push_back(m.to_json());
    j["shifted_metrics"] = std::move(sh);
        Json excluded = Json::array();
    for (const auto& reason : excluded_methods) {
        excluded.push_back(reason);
    }
    j["excluded_methods"] = std::move(excluded);
    Json calibration = Json::object();
calibration["samples"] = static_cast<int64_t>(calibration_samples);
calibration["inference_calls"] = static_cast<int64_t>(calibration_inference_calls);
calibration["generated_tokens"] = static_cast<int64_t>(calibration_generated_tokens);
j["calibration_overhead"] = std::move(calibration);

Json validation = Json::object();
validation["samples"] = static_cast<int64_t>(validation_samples);
validation["inference_calls"] = static_cast<int64_t>(validation_inference_calls);
validation["generated_tokens"] = static_cast<int64_t>(validation_generated_tokens);
j["validation_overhead"] = std::move(validation);

    return j;
}

void BenchmarkResult::export_json(const std::string& path) const {
    std::ofstream ofs(path);
    if (!ofs.is_open()) throw std::runtime_error("Cannot write benchmark JSON: " + path);
    ofs << to_json().dump(2) << '\n';
}

void BenchmarkResult::export_csv(const std::string& path) const {
    std::ofstream ofs(path);
    if (!ofs.is_open()) throw std::runtime_error("Cannot write benchmark CSV: " + path);

    ofs << "method,condition,total_samples,accepted_samples,accuracy,coverage,selective_risk,"
        << "ece,brier_score,auroc,aurc,aurc_ci_lo,aurc_ci_hi,risk_at_50,risk_at_80,"
        << "avg_calls,avg_tokens,p50_latency_ms,p95_latency_ms,peak_memory_mb\n";

    auto write_row = [&](const EvaluationMetrics& m) {
        auto get_r = [&](const std::string& k) {
            auto it = m.risk_at_coverage.find(k);
            return it != m.risk_at_coverage.end() ? it->second : 0.0;
        };
        ofs << m.method_name << ','
            << m.condition_label << ','
            << m.total_samples << ','
            << m.accepted_samples << ','
            << std::fixed << std::setprecision(5)
            << m.accuracy << ','
            << m.coverage << ','
            ;
        if (m.accepted_samples > 0) ofs << m.selective_risk;
        ofs << ','
            << m.ece << ','
            << m.brier_score << ','
            << m.auroc << ','
            << m.aurc << ','
            << m.aurc_ci.ci_lower << ','
            << m.aurc_ci.ci_upper << ','
            << get_r("0.50") << ','
            << get_r("0.80") << ','
            << std::setprecision(3)
            << m.avg_inference_calls << ','
            << m.avg_generated_tokens << ','
            << m.p50_latency_ms << ','
            << m.p95_latency_ms << ','
            << m.peak_memory_mb << '\n';
    };

    for (const auto& m : overall_metrics) write_row(m);
    for (const auto& m : shifted_metrics) write_row(m);
}

void BenchmarkResult::export_sample_logs_jsonl(const std::string& path) const {
    std::ofstream ofs(path);
    if (!ofs.is_open()) throw std::runtime_error("Cannot write sample logs JSONL: " + path);
    for (const auto& [method, records] : per_method_records) {
        for (const auto& r : records) {
            Json row = r.to_json();
            row["experiment_id"] = experiment_id;
            row["model_id"] = model_meta.model_id;
            row["quantization"] = model_meta.quantization;
            row["dataset_hash"] = dataset_hash;
            ofs << row.dump() << '\n';
        }
    }
}

Json AblationEntry::to_json() const {
    Json j = Json::object();
    j["ablation_name"] = ablation_name;
    j["description"] = description;
    j["overall"] = overall.to_json();
    Json bs = Json::object();
    for (const auto& [k, v] : by_shift) bs[k] = v.to_json();
    j["by_shift"] = std::move(bs);

    return j;
}
// ============================================================================
// BenchmarkEngine
// ============================================================================
BenchmarkEngine::BenchmarkEngine(const ExperimentConfig& config) : config_(config) {}

namespace {





// Helper: collect calibration & validation features for fitting single-step & multi-step estimators
void collect_calibration_examples(const std::vector<Sample>& samples,
                                  InferenceBackend& backend,
                                  const UncertaintyExtractor& extractor,
                                  const FeatureConfig& feat_cfg,
                                  const AdaptiveConfig& adaptive_cfg,
                                  double top_p,
                                   int max_generation_tokens,
                                  uint64_t seed,
                                  size_t& inference_calls,
                                  size_t& generated_tokens,
                                  std::vector<CalibrationExample>& single_step_out,
                                  std::vector<CalibrationExample>& multi_step_out,
                                      bool cross_fit_oov) {
    single_step_out.clear();
    multi_step_out.clear();
    //int n_multi = std::max(2, std::min(adaptive_cfg.max_samples, adaptive_cfg.max_call_budget));
    //int n_multi = std::clamp(adaptive_cfg.calibration_samples_per_question, 1,adaptive_cfg.max_samples);
    int n_multi = adaptive_cfg.calibration_samples_per_question;
    std::vector<std::optional<double>> cross_fitted_oov;

    if (cross_fit_oov && feat_cfg.use_shift_indicators) {
        //cross_fitted_oov = compute_cross_fitted_oov(samples);
cross_fitted_oov =UncertaintyExtractor::compute_group_cross_fitted_oov(samples);
}

for (size_t idx = 0; idx < samples.size(); ++idx) {
        const auto& s = samples[idx];
        uint64_t s_seed = seed + static_cast<uint64_t>(idx * 97);

        UncertaintyFeatureVector fv;
        fv.shift = extractor.extract_shift_indicators(s);

        std::string qa_prompt = build_qa_prompt(s);
        std::vector<std::string> answers;
        std::vector<double> mean_ents;
        std::vector<double> max_ents;

        for (int k = 1; k <= n_multi; ++k) {
            GenerationParams gp;
            gp.temperature = adaptive_cfg.sampling_temperature;
            gp.top_p = top_p;
            //gp.max_tokens = 128;
            gp.max_tokens = std::max(1, max_generation_tokens);
            gp.seed = s_seed + static_cast<uint64_t>(k * 1009);
            GenerationResult gen = backend.generate(qa_prompt, gp, &s);
            inference_calls++;
            generated_tokens += static_cast<size_t>(std::max(0, gen.generated_tokens));
            if (!gen.success) continue;

            answers.push_back(gen.extracted_answer);
            auto te = UncertaintyExtractor::extract_token_entropy(gen);
            if (te.mean_entropy.has_value()) {
                mean_ents.push_back(*te.mean_entropy);
                max_ents.push_back(*te.max_entropy);
            }

            if (k == 1) {
                if (feat_cfg.use_verbalised_confidence) {
                    GenerationParams vgp;
                    vgp.temperature = 0.0;
                    //vgp.max_tokens = 16;
                    vgp.max_tokens = std::min(16, std::max(1, max_generation_tokens));
                    vgp.seed = s_seed + 7919ULL;
                    GenerationResult vgen = backend.generate(
                        build_verbalised_confidence_prompt(s, answers.front()), vgp, &s);
                        inference_calls++;
                        generated_tokens += static_cast<size_t>(
                          std::max(0, vgen.generated_tokens));
                    fv.verbalised = UncertaintyExtractor::parse_verbalised_confidence(vgen.text);
                }
                if (!mean_ents.empty()) {
                    fv.token_entropy.mean_entropy = mean_ents.front();
                    fv.token_entropy.max_entropy = max_ents.front();
                }

                CalibrationExample ex1;
                ex1.sample_id = s.id;
ex1.group_id = s.id;
ex1.split = s.split;
                ex1.features = fv.to_optional_vector(feat_cfg);
if (cross_fit_oov && ex1.features.size() > 7) {
    ex1.features[7] = cross_fitted_oov[idx];
}
                ex1.is_correct = evaluate_answer_correctness(answers.front(), s.reference_answer, s.domain);
                single_step_out.push_back(std::move(ex1));
            }
        }

        if (answers.size() >= 2) {
    for (size_t prefix = 2; prefix <= answers.size(); ++prefix) {

        UncertaintyFeatureVector prefix_fv = fv;

        // Calculate entropy using only generations in this prefix.
        size_t entropy_count = std::min(prefix, mean_ents.size());

        if (entropy_count > 0) {
            double entropy_sum = std::accumulate(
                mean_ents.begin(),
                mean_ents.begin() + entropy_count,
                0.0
            );

            prefix_fv.token_entropy.mean_entropy =
                entropy_sum / static_cast<double>(entropy_count);

            prefix_fv.token_entropy.max_entropy =
                *std::max_element(
                    max_ents.begin(),
                    max_ents.begin() + entropy_count
                );
        }

        // Calculate disagreement using only prefix answers.
        std::vector<std::string> prefix_answers(
            answers.begin(),
            answers.begin() + prefix
        );

        prefix_fv.disagreement =
            extractor.extract_semantic_disagreement(
                prefix_answers, s.domain
            );

        // Generate consensus for this prefix.
        std::string consensus =
            extractor.select_consensus_answer(
                prefix_answers, s.domain
            );

        CalibrationExample exm;
        exm.sample_id =
            s.id + "_prefix_" + std::to_string(prefix);
        exm.group_id = s.id;
        exm.split = s.split;

        exm.features =
            prefix_fv.to_optional_vector(feat_cfg);

        if (cross_fit_oov && exm.features.size() > 7) {
            exm.features[7] = cross_fitted_oov[idx];
        }

        exm.is_correct = evaluate_answer_correctness(
            consensus, s.reference_answer, s.domain
        );

        multi_step_out.push_back(std::move(exm));
    }
}
}

}
} // namespace

BenchmarkResult BenchmarkEngine::run_benchmark(const DatasetSplits& splits,
                                               InferenceBackend& backend,
                                               const std::string& dataset_hash) const {
    if (!DatasetManager::verify_no_leakage(splits)) {
        throw std::logic_error("BenchmarkEngine aborted: test-set leakage detected in DatasetSplits");
    }

    UncertaintyExtractor extractor(config_.features);
    extractor.fit_reference_distribution(splits.calibration);

    // 1. Collect calibration and validation features (strictly zero test data)
    std::vector<CalibrationExample> cal_single, cal_multi;
    std::vector<CalibrationExample> val_single, val_multi;

     size_t calibration_calls = 0;
     size_t calibration_tokens = 0;
     size_t validation_calls = 0;
     size_t validation_tokens = 0;
  collect_calibration_examples(
    splits.calibration, backend, extractor, config_.features,
    config_.adaptive, config_.inference.top_p,
    config_.inference.max_tokens,
    config_.inference.seed,
    calibration_calls, calibration_tokens,
    cal_single, cal_multi, true);
  collect_calibration_examples(
    splits.validation, backend, extractor, config_.features,
    config_.adaptive, config_.inference.top_p,
    config_.inference.max_tokens,
    config_.inference.seed + 50000ULL,
    validation_calls, validation_tokens,
    val_single, val_multi, false);

    // 2. Fit reliability estimators
    ReliabilityEstimator entropy_est(config_.calibration);
    entropy_est.fit(cal_single, val_single, /*single_feature_index=*/0);

    ReliabilityEstimator single_multi_est(config_.calibration);
    single_multi_est.fit(cal_single, val_single);

    ReliabilityEstimator full_multi_est(config_.calibration);
    full_multi_est.fit(cal_multi, val_multi);

    // Persist trained multi-signal estimator if output directory exists
    if (!config_.calibration.model_save_path.empty()) {
        std::filesystem::path p(config_.calibration.model_save_path);
        if (p.has_parent_path()) {
            std::filesystem::create_directories(p.parent_path());
        }
        full_multi_est.save(config_.calibration.model_save_path);
    }

    // 3. Evaluate all 5 methods on identical test samples
        AdaptiveSamplingController controller(
        config_.adaptive, config_.selective, config_.features,
        config_.inference.top_p, config_.inference.max_tokens);

    // Select methods valid under the configured experiment budget.
        std::vector<InferenceMethod> methods;

    const int effective_call_budget = std::max(
        1, std::min(config_.adaptive.max_samples,
                    config_.adaptive.max_call_budget));

    // Verbalised confidence requires one answer call and one confidence call.
    if (config_.features.use_verbalised_confidence &&
        effective_call_budget >= 2) {
        methods.push_back(InferenceMethod::VERBALISED_CONFIDENCE);
    }

    methods.push_back(InferenceMethod::TOKEN_ENTROPY);

    // Self-consistency requires at least two generated answers.
    if (effective_call_budget >= 2) {
        methods.push_back(InferenceMethod::FIXED_SELF_CONSISTENCY);
    }

    methods.push_back(InferenceMethod::STATIC_MULTI_SIGNAL);
    methods.push_back(InferenceMethod::ADAPTIVE_MULTI_SIGNAL);
    BenchmarkResult result;
    result.experiment_id = config_.experiment_id;
    result.timestamp_utc = current_utc_iso8601();
    result.model_meta = backend.metadata();
    result.dataset_hash = dataset_hash;
    result.calibration_samples = splits.calibration.size();
    result.calibration_inference_calls = calibration_calls;
    result.calibration_generated_tokens = calibration_tokens;
    result.validation_samples = splits.validation.size();
    result.validation_inference_calls = validation_calls;
    result.validation_generated_tokens = validation_tokens;
        if (!config_.features.use_verbalised_confidence) {
        result.excluded_methods.push_back(
            "verbalised_confidence: feature disabled");
    } else if (effective_call_budget < 2) {
        result.excluded_methods.push_back(
            "verbalised_confidence: requires at least 2 inference calls");
    }

    if (effective_call_budget < 2) {
        result.excluded_methods.push_back(
            "fixed_self_consistency: requires at least 2 inference calls");
    }

    for (InferenceMethod m : methods) {
        std::string mname = to_string(m);
        std::vector<SampleEvaluationRecord> records;
        records.reserve(splits.test.size());

        for (size_t idx = 0; idx < splits.test.size(); ++idx) {
            uint64_t sample_seed = config_.inference.seed + 100000ULL + static_cast<uint64_t>(idx * 131);
            const ReliabilityEstimator* s_est = (m == InferenceMethod::TOKEN_ENTROPY)
                                                    ? &entropy_est
                                                    : &single_multi_est;
            const ReliabilityEstimator* m_est = &full_multi_est;
            records.push_back(controller.evaluate_sample(
                splits.test[idx], m, backend, extractor, s_est, m_est, sample_seed));
        }

        // Overall metrics
        result.overall_metrics.push_back(MetricsCalculator::compute_all(
            records, mname, "overall", config_.selective,
            config_.calibration.ece_bins, config_.bootstrap_samples, config_.inference.seed));

        // Per-shift condition metrics (FR-08)
        std::map<std::string, std::vector<SampleEvaluationRecord>> by_shift;
        for (const auto& r : records) {
            by_shift[r.shift_type].push_back(r);
        }
        for (const auto& [shift, sub_recs] : by_shift) {
            result.shifted_metrics.push_back(MetricsCalculator::compute_all(
                sub_recs, mname, shift, config_.selective,
                config_.calibration.ece_bins, config_.bootstrap_samples, config_.inference.seed));
        }

        result.per_method_records[mname] = std::move(records);
    }

    return result;
}

std::vector<AblationEntry> BenchmarkEngine::run_ablations(const DatasetSplits& splits,
                                                          InferenceBackend& backend,
                                                          const std::string& dataset_hash) const {
    struct AblationSpec {
        std::string name;
        std::string desc;
        ExperimentConfig cfg;
        InferenceMethod method;
    };

    std::vector<AblationSpec> specs;
    auto make_base = [&]() { return config_; };

    // Full CIPHER baseline for ablation comparison
    specs.push_back({"Full_CIPHER", "All signals + adaptive sampling", make_base(), InferenceMethod::ADAPTIVE_MULTI_SIGNAL});

    // A. Remove token entropy
    {
        auto c = make_base();
        c.features.use_token_entropy = false;
        specs.push_back({"Ablation_A_NoEntropy", "Remove token entropy features", c, InferenceMethod::ADAPTIVE_MULTI_SIGNAL});
    }
    // B. Remove verbalised confidence
    {
        auto c = make_base();
        c.features.use_verbalised_confidence = false;
        specs.push_back({"Ablation_B_NoVerbalised", "Remove verbalised confidence", c, InferenceMethod::ADAPTIVE_MULTI_SIGNAL});
    }
    // C. Remove semantic disagreement
    {
        auto c = make_base();
        c.features.use_semantic_disagreement = false;
        specs.push_back({"Ablation_C_NoDisagreement", "Remove semantic disagreement", c, InferenceMethod::ADAPTIVE_MULTI_SIGNAL});
    }
    // D. Remove distribution-shift indicators
    {
        auto c = make_base();
        c.features.use_shift_indicators = false;
        specs.push_back({"Ablation_D_NoShiftIndicators", "Remove distribution-shift indicators", c, InferenceMethod::ADAPTIVE_MULTI_SIGNAL});
    }
    // E. Disable adaptive sampling
    {
        auto c = make_base();
        c.adaptive.stopping_policy = "fixed";
        specs.push_back({"Ablation_E_NoAdaptive", "Disable adaptive sampling (fixed budget)", c, InferenceMethod::STATIC_MULTI_SIGNAL});
    }
    // F. Vary maximum sample budget (N=3)
    {
        auto c = make_base();
        c.adaptive.max_samples = 3;
        c.adaptive.max_call_budget = 3;
        specs.push_back({"Ablation_F_Budget3", "Reduce max sample budget to 3", c, InferenceMethod::ADAPTIVE_MULTI_SIGNAL});
    }
    // G. Vary confidence thresholds (tighter band)
    {
        auto c = make_base();
        c.adaptive.accept_confidence_threshold = 0.88;
        c.adaptive.abstain_confidence_threshold = 0.18;
        specs.push_back({"Ablation_G_TightBand", "Tighter adaptive confidence band [0.18, 0.88]", c, InferenceMethod::ADAPTIVE_MULTI_SIGNAL});
    }

    std::vector<AblationEntry> entries;
    for (const auto& spec : specs) {
        UncertaintyExtractor extractor(spec.cfg.features);
        extractor.fit_reference_distribution(splits.calibration);

        std::vector<CalibrationExample> cal_s, cal_m, val_s, val_m;

size_t ablation_calibration_calls = 0;
size_t ablation_calibration_tokens = 0;
size_t ablation_validation_calls = 0;
size_t ablation_validation_tokens = 0;

collect_calibration_examples(
    splits.calibration, backend, extractor, spec.cfg.features,
    spec.cfg.adaptive, spec.cfg.inference.top_p,
    spec.cfg.inference.max_tokens,
    spec.cfg.inference.seed,
    ablation_calibration_calls, ablation_calibration_tokens,
    cal_s, cal_m, true);

collect_calibration_examples(
    splits.validation, backend, extractor, spec.cfg.features,
    spec.cfg.adaptive, spec.cfg.inference.top_p,spec.cfg.inference.max_tokens,
    spec.cfg.inference.seed + 50000ULL,
    ablation_validation_calls, ablation_validation_tokens,
    val_s, val_m,false);

        ReliabilityEstimator s_est(spec.cfg.calibration);
        s_est.fit(cal_s, val_s);
        ReliabilityEstimator m_est(spec.cfg.calibration);
        m_est.fit(cal_m, val_m);

        AdaptiveSamplingController ctrl(
            spec.cfg.adaptive, spec.cfg.selective, spec.cfg.features,
            spec.cfg.inference.top_p,spec.cfg.inference.max_tokens);
        std::vector<SampleEvaluationRecord> recs;
        recs.reserve(splits.test.size());
        for (size_t idx = 0; idx < splits.test.size(); ++idx) {
            uint64_t sample_seed = spec.cfg.inference.seed + 100000ULL + static_cast<uint64_t>(idx * 131);
            recs.push_back(ctrl.evaluate_sample(
                splits.test[idx], spec.method, backend, extractor, &s_est, &m_est, sample_seed));
        }

        AblationEntry e;
        e.ablation_name = spec.name;
        e.description = spec.desc;
        e.overall = MetricsCalculator::compute_all(
            recs, spec.name, "overall", spec.cfg.selective,
            spec.cfg.calibration.ece_bins, spec.cfg.bootstrap_samples, spec.cfg.inference.seed);

        std::map<std::string, std::vector<SampleEvaluationRecord>> by_shift;
        for (const auto& r : recs) by_shift[r.shift_type].push_back(r);
        for (const auto& [sh, sub] : by_shift) {
            e.by_shift[sh] = MetricsCalculator::compute_all(
                sub, spec.name, sh, spec.cfg.selective,
                spec.cfg.calibration.ece_bins, spec.cfg.bootstrap_samples, spec.cfg.inference.seed);
        }
        entries.push_back(std::move(e));
    }

    (void)dataset_hash;
    return entries;
}

} // namespace cipher
