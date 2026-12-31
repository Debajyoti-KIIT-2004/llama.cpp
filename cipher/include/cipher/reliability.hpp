#pragma once

#include "cipher/config.hpp"
#include "cipher/json.hpp"
#include "cipher/uncertainty.hpp"
#include <optional>
#include <string>
#include <vector>

namespace cipher {

struct CalibrationExample {
    std::string sample_id;
std::string group_id;
std::string split; // Must NEVER be "test" when passed to fit()
    std::vector<std::optional<double>> features;
    bool is_correct = false;
};

// Z-score feature scaler with explicit missing-value imputation (mean from calibration set)
struct FeatureScaler {
    std::vector<double> means;
    std::vector<double> stds;
    std::vector<bool> active;
    bool fitted = false;

    //void fit(const std::vector<std::vector<std::optional<double>>>& X);
void fit(
    const std::vector<std::vector<std::optional<double>>>& X,
    const std::vector<double>& sample_weights = {}
);
std::vector<double> transform(const std::vector<std::optional<double>>& x) const;
    Json to_json() const;
    static FeatureScaler from_json(const Json& j);
};

// Pool Adjacent Violators Algorithm (PAVA) isotonic regression calibrator
struct IsotonicCalibrator {
    std::vector<double> x_thresholds;
    std::vector<double> y_values;
    bool fitted = false;

    void fit(const std::vector<double>& scores, const std::vector<double>& labels);
    double predict(double score) const;
    Json to_json() const;
    static IsotonicCalibrator from_json(const Json& j);
};

class ReliabilityEstimator {
public:
    explicit ReliabilityEstimator(const CalibrationConfig& config);

    // Fits parameters strictly on calibration_data, optionally selecting L2 via validation_data.
    // Throws std::logic_error if any example has split == "test" (NFR-05 / FR-04 leakage guard).
    void fit(const std::vector<CalibrationExample>& calibration_data,
             const std::vector<CalibrationExample>& validation_data = {},
             int single_feature_index = -1);

    // Returns calibrated P(correct | x) strictly in [0.0, 1.0]
    double predict_proba(const std::vector<std::optional<double>>& features) const;

    bool is_fitted() const { return fitted_; }
    double selected_l2() const { return selected_l2_; }
    const std::vector<double>& weights() const { return weights_; }
    double bias() const { return bias_; }

    Json to_json() const;
    void save(const std::string& path) const;
    static ReliabilityEstimator load(const std::string& path);

    static double sigmoid(double z);

private:
    CalibrationConfig config_;
    FeatureScaler scaler_;
    IsotonicCalibrator isotonic_;
    std::vector<double> weights_;
    double bias_ = 0.0;
    double selected_l2_ = 1.0;
    int single_feature_index_ = -1;
    bool fitted_ = false;

    void fit_logistic_with_l2(const std::vector<std::vector<double>>& X,
                          const std::vector<double>& y,
                          const std::vector<double>& sample_weights,
                          double l2_lambda,
                          std::vector<double>& out_w,
                          double& out_b) const;

static double compute_log_loss(const std::vector<std::vector<double>>& X,
                               const std::vector<double>& y,
                               const std::vector<double>& sample_weights,
                               const std::vector<double>& w,
                               double b);
};

} // namespace cipher
