#include "cipher/reliability.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace cipher {

// ============================================================================
// FeatureScaler
// ============================================================================
void FeatureScaler::fit(const std::vector<std::vector<std::optional<double>>>& X) {
    if (X.empty()) {
        throw std::invalid_argument("FeatureScaler::fit called on empty dataset");
    }
    size_t d = X.front().size();
    means.assign(d, 0.0);
    stds.assign(d, 1.0);
    active.assign(d, false);

    for (size_t j = 0; j < d; ++j) {
        double sum = 0.0;
        size_t count = 0;
        for (const auto& row : X) {
            if (j < row.size() && row[j].has_value() && std::isfinite(*row[j])) {
                sum += *row[j];
                count++;
            }
        }
        if (count == 0) {
            active[j] = false;
            means[j] = 0.0;
            stds[j] = 1.0;
            continue;
        }
        active[j] = true;
        double mean = sum / static_cast<double>(count);
        means[j] = mean;

        double sq = 0.0;
        for (const auto& row : X) {
            if (j < row.size() && row[j].has_value() && std::isfinite(*row[j])) {
                double diff = *row[j] - mean;
                sq += diff * diff;
            }
        }
        double sd = std::sqrt(sq / static_cast<double>(count));
        stds[j] = (sd > 1e-8) ? sd : 1.0;
    }
    fitted = true;
}

std::vector<double> FeatureScaler::transform(const std::vector<std::optional<double>>& x) const {
    if (!fitted) throw std::logic_error("FeatureScaler::transform called before fit");
    size_t d = means.size();
    std::vector<double> out(d, 0.0);
    for (size_t j = 0; j < d; ++j) {
        if (!active[j]) {
            out[j] = 0.0;
            continue;
        }
        if (j < x.size() && x[j].has_value() && std::isfinite(*x[j])) {
            out[j] = std::clamp((*x[j] - means[j]) / stds[j], -10.0, 10.0);
        } else {
            // Impute missing value with calibration mean -> standardized 0.0
            out[j] = 0.0;
        }
    }
    return out;
}

Json FeatureScaler::to_json() const {
    Json j = Json::object();
    j["fitted"] = fitted;
    Json m = Json::array(), s = Json::array(), a = Json::array();
    for (double v : means) m.push_back(v);
    for (double v : stds) s.push_back(v);
    for (bool v : active) a.push_back(v);
    j["means"] = std::move(m);
    j["stds"] = std::move(s);
    j["active"] = std::move(a);
    return j;
}

FeatureScaler FeatureScaler::from_json(const Json& j) {
    FeatureScaler sc;
    sc.fitted = j.value_or<bool>("fitted", false);
    if (j.contains("means")) {
        for (const auto& v : j.at("means").as_array()) sc.means.push_back(v.as_double());
    }
    if (j.contains("stds")) {
        for (const auto& v : j.at("stds").as_array()) sc.stds.push_back(v.as_double());
    }
    if (j.contains("active")) {
        for (const auto& v : j.at("active").as_array()) sc.active.push_back(v.as_bool());
    }
    return sc;
}

// ============================================================================
// IsotonicCalibrator (Pool Adjacent Violators Algorithm — PAVA)
// ============================================================================
void IsotonicCalibrator::fit(const std::vector<double>& scores, const std::vector<double>& labels) {
    if (scores.size() != labels.size() || scores.empty()) {
        throw std::invalid_argument("IsotonicCalibrator::fit invalid inputs");
    }

    std::vector<size_t> idx(scores.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return scores[a] < scores[b]; });

    struct Block {
        double sum_y;
        double weight;
        double max_x;
        double avg() const { return sum_y / weight; }
    };

    std::vector<Block> blocks;
    for (size_t i : idx) {
        blocks.push_back({labels[i], 1.0, scores[i]});
        while (blocks.size() >= 2 && blocks[blocks.size() - 2].avg() > blocks.back().avg()) {
            Block last = blocks.back();
            blocks.pop_back();
            blocks.back().sum_y += last.sum_y;
            blocks.back().weight += last.weight;
            blocks.back().max_x = last.max_x;
        }
    }

    x_thresholds.clear();
    y_values.clear();
    for (const auto& b : blocks) {
        x_thresholds.push_back(b.max_x);
        y_values.push_back(std::clamp(b.avg(), 0.0, 1.0));
    }
    fitted = true;
}

double IsotonicCalibrator::predict(double score) const {
    if (!fitted || x_thresholds.empty()) return std::clamp(score, 0.0, 1.0);
    auto it = std::lower_bound(x_thresholds.begin(), x_thresholds.end(), score);
    if (it == x_thresholds.begin()) return y_values.front();
    if (it == x_thresholds.end()) return y_values.back();
    size_t idx = static_cast<size_t>(std::distance(x_thresholds.begin(), it));
    return y_values[idx];
}

Json IsotonicCalibrator::to_json() const {
    Json j = Json::object();
    j["fitted"] = fitted;
    Json x = Json::array(), y = Json::array();
    for (double v : x_thresholds) x.push_back(v);
    for (double v : y_values) y.push_back(v);
    j["x_thresholds"] = std::move(x);
    j["y_values"] = std::move(y);
    return j;
}

IsotonicCalibrator IsotonicCalibrator::from_json(const Json& j) {
    IsotonicCalibrator iso;
    iso.fitted = j.value_or<bool>("fitted", false);
    if (j.contains("x_thresholds")) {
        for (const auto& v : j.at("x_thresholds").as_array()) iso.x_thresholds.push_back(v.as_double());
    }
    if (j.contains("y_values")) {
        for (const auto& v : j.at("y_values").as_array()) iso.y_values.push_back(v.as_double());
    }
    return iso;
}

// ============================================================================
// ReliabilityEstimator
// ============================================================================
ReliabilityEstimator::ReliabilityEstimator(const CalibrationConfig& config)
    : config_(config) {}

double ReliabilityEstimator::sigmoid(double z) {
    if (z >= 0.0) {
        double ez = std::exp(-z);
        return 1.0 / (1.0 + ez);
    }
    double ez = std::exp(z);
    return ez / (1.0 + ez);
}

double ReliabilityEstimator::compute_log_loss(const std::vector<std::vector<double>>& X,
                                              const std::vector<double>& y,
                                              const std::vector<double>& w,
                                              double b) {
    if (X.empty()) return 0.0;
    double loss = 0.0;
    constexpr double kEps = 1e-12;
    for (size_t i = 0; i < X.size(); ++i) {
        double z = b;
        for (size_t j = 0; j < w.size(); ++j) z += w[j] * X[i][j];
        double p = std::clamp(sigmoid(z), kEps, 1.0 - kEps);
        loss -= y[i] * std::log(p) + (1.0 - y[i]) * std::log(1.0 - p);
    }
    return loss / static_cast<double>(X.size());
}

void ReliabilityEstimator::fit_logistic_with_l2(const std::vector<std::vector<double>>& X,
                                                const std::vector<double>& y,
                                                double l2_lambda,
                                                std::vector<double>& out_w,
                                                double& out_b) const {
    size_t n = X.size();
    size_t d = X.front().size();
    out_w.assign(d, 0.0);

    // Initialize bias to log-odds of empirical base rate
    double pos = std::accumulate(y.begin(), y.end(), 0.0);
    double rate = std::clamp((pos + 0.5) / (static_cast<double>(n) + 1.0), 1e-4, 1.0 - 1e-4);
    out_b = std::log(rate / (1.0 - rate));

    double lr = config_.learning_rate;
    double inv_n = 1.0 / static_cast<double>(n);

    for (int iter = 0; iter < config_.max_iterations; ++iter) {
        std::vector<double> grad_w(d, 0.0);
        double grad_b = 0.0;

        for (size_t i = 0; i < n; ++i) {
            double z = out_b;
            for (size_t j = 0; j < d; ++j) z += out_w[j] * X[i][j];
            double err = sigmoid(z) - y[i];
            grad_b += err;
            for (size_t j = 0; j < d; ++j) {
                grad_w[j] += err * X[i][j];
            }
        }

        double max_step = std::abs(grad_b * inv_n);
        out_b -= lr * grad_b * inv_n;

        for (size_t j = 0; j < d; ++j) {
            double g = grad_w[j] * inv_n + l2_lambda * out_w[j] * inv_n;
            out_w[j] -= lr * g;
            max_step = std::max(max_step, std::abs(g));
        }

        if (max_step < config_.tolerance) break;
    }
}

void ReliabilityEstimator::fit(const std::vector<CalibrationExample>& calibration_data,
                               const std::vector<CalibrationExample>& validation_data,
                               int single_feature_index) {
    if (calibration_data.empty()) {
        throw std::invalid_argument("ReliabilityEstimator::fit requires non-empty calibration data");
    }

    // Strict scientific integrity guard: prevent test-set leakage (FR-04, NFR-05)
    for (const auto& ex : calibration_data) {
        if (ex.split == "test") {
            throw std::logic_error("Test-set leakage detected: sample '" + ex.sample_id +
                                   "' from 'test' split passed to ReliabilityEstimator::fit()");
        }
    }
    for (const auto& ex : validation_data) {
        if (ex.split == "test") {
            throw std::logic_error("Test-set leakage detected: validation sample '" + ex.sample_id +
                                   "' belongs to 'test' split");
        }
    }

    single_feature_index_ = single_feature_index;

    std::vector<std::vector<std::optional<double>>> raw_X;
    std::vector<double> y;
    raw_X.reserve(calibration_data.size());
    y.reserve(calibration_data.size());

    for (const auto& ex : calibration_data) {
        raw_X.push_back(ex.features);
        y.push_back(ex.is_correct ? 1.0 : 0.0);
    }

    scaler_.fit(raw_X);

    std::vector<std::vector<double>> X_cal;
    X_cal.reserve(raw_X.size());
    for (const auto& row : raw_X) {
        auto tr = scaler_.transform(row);
        if (single_feature_index_ >= 0) {
            for (size_t j = 0; j < tr.size(); ++j) {
                if (static_cast<int>(j) != single_feature_index_) tr[j] = 0.0;
            }
        }
        X_cal.push_back(std::move(tr));
    }

    std::vector<std::vector<double>> X_val;
    std::vector<double> y_val;
    for (const auto& ex : validation_data) {
        auto tr = scaler_.transform(ex.features);
        if (single_feature_index_ >= 0) {
            for (size_t j = 0; j < tr.size(); ++j) {
                if (static_cast<int>(j) != single_feature_index_) tr[j] = 0.0;
            }
        }
        X_val.push_back(std::move(tr));
        y_val.push_back(ex.is_correct ? 1.0 : 0.0);
    }

    if (config_.method == "average") {
        weights_.assign(X_cal.front().size(), 0.0);
        // Heuristic directional signs for standardized features:
        // entropy/disagreement/shift distance negatively correlate with correctness;
        // verbalised confidence & majority vote ratio positively correlate
        const std::vector<double> signs = {-1.0, -0.5, 1.0, -1.0, -0.8, 1.0, -0.2, -0.5, -0.5, -0.3};
        double active_cnt = 0.0;
        for (size_t j = 0; j < weights_.size() && j < signs.size(); ++j) {
            if (scaler_.active[j] && (single_feature_index_ < 0 || static_cast<int>(j) == single_feature_index_)) {
                weights_[j] = signs[j];
                active_cnt += 1.0;
            }
        }
        if (active_cnt > 0.0) {
            for (double& w : weights_) w /= active_cnt;
        }
        double pos = std::accumulate(y.begin(), y.end(), 0.0);
        double rate = std::clamp((pos + 0.5) / (static_cast<double>(y.size()) + 1.0), 1e-4, 1.0 - 1e-4);
        bias_ = std::log(rate / (1.0 - rate));
        fitted_ = true;
        return;
    }

    // Hyperparameter selection over L2 regularization grid using validation split if available
    std::vector<double> grid = config_.l2_grid.empty() ? std::vector<double>{1.0} : config_.l2_grid;
    double best_loss = std::numeric_limits<double>::infinity();
    std::vector<double> best_w;
    double best_b = 0.0;
    double best_l2 = grid.front();

    for (double l2 : grid) {
        std::vector<double> cand_w;
        double cand_b = 0.0;
        fit_logistic_with_l2(X_cal, y, l2, cand_w, cand_b);

        double eval_loss = X_val.empty()
                               ? compute_log_loss(X_cal, y, cand_w, cand_b)
                               : compute_log_loss(X_val, y_val, cand_w, cand_b);
        if (eval_loss < best_loss) {
            best_loss = eval_loss;
            best_w = std::move(cand_w);
            best_b = cand_b;
            best_l2 = l2;
        }
    }

    weights_ = std::move(best_w);
    bias_ = best_b;
    selected_l2_ = best_l2;

    if (config_.method == "isotonic") {
        // Fit PAVA isotonic layer on top of logistic scores using validation (or calibration if empty)
        const auto& iso_X = X_val.empty() ? X_cal : X_val;
        const auto& iso_y = y_val.empty() ? y : y_val;
        std::vector<double> raw_scores;
        raw_scores.reserve(iso_X.size());
        for (const auto& row : iso_X) {
            double z = bias_;
            for (size_t j = 0; j < weights_.size(); ++j) z += weights_[j] * row[j];
            raw_scores.push_back(sigmoid(z));
        }
        isotonic_.fit(raw_scores, iso_y);
    }

    fitted_ = true;
}

double ReliabilityEstimator::predict_proba(const std::vector<std::optional<double>>& features) const {
    if (!fitted_) {
        throw std::logic_error("ReliabilityEstimator::predict_proba called before fit");
    }
    auto x = scaler_.transform(features);
    double z = bias_;
    for (size_t j = 0; j < weights_.size() && j < x.size(); ++j) {
        if (single_feature_index_ >= 0 && static_cast<int>(j) != single_feature_index_) continue;
        z += weights_[j] * x[j];
    }
    double p = sigmoid(z);
    if (config_.method == "isotonic" && isotonic_.fitted) {
        p = isotonic_.predict(p);
    }
    return std::clamp(p, 0.0, 1.0);
}

Json ReliabilityEstimator::to_json() const {
    Json j = Json::object();
    j["method"] = config_.method;
    j["fitted"] = fitted_;
    j["bias"] = bias_;
    j["selected_l2"] = selected_l2_;
    j["single_feature_index"] = single_feature_index_;
    Json w = Json::array();
    for (double v : weights_) w.push_back(v);
    j["weights"] = std::move(w);
    j["scaler"] = scaler_.to_json();
    j["isotonic"] = isotonic_.to_json();
    return j;
}

void ReliabilityEstimator::save(const std::string& path) const {
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to save reliability model to: " + path);
    }
    ofs << to_json().dump(2) << '\n';
}

ReliabilityEstimator ReliabilityEstimator::load(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to load reliability model from: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    Json j = Json::parse(oss.str());

    CalibrationConfig cfg;
    cfg.method = j.value_or<std::string>("method", "logistic_regression");
    ReliabilityEstimator est(cfg);
    est.fitted_ = j.value_or<bool>("fitted", false);
    est.bias_ = j.value_or<double>("bias", 0.0);
    est.selected_l2_ = j.value_or<double>("selected_l2", 1.0);
    est.single_feature_index_ = j.value_or<int>("single_feature_index", -1);
    if (j.contains("weights")) {
        for (const auto& v : j.at("weights").as_array()) est.weights_.push_back(v.as_double());
    }
    if (j.contains("scaler")) est.scaler_ = FeatureScaler::from_json(j.at("scaler"));
    if (j.contains("isotonic")) est.isotonic_ = IsotonicCalibrator::from_json(j.at("isotonic"));
    return est;
}

} // namespace cipher
