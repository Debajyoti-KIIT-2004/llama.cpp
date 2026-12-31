#include "cipher/config.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace cipher {

ExperimentConfig ExperimentConfig::from_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open config file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    Json j = Json::parse(oss.str());
    return from_json(j);
}

ExperimentConfig ExperimentConfig::from_json(const Json& j) {
    ExperimentConfig cfg;
    cfg.experiment_id = j.value_or<std::string>("experiment_id", cfg.experiment_id);
    cfg.config_version = j.value_or<std::string>("config_version", cfg.config_version);
    cfg.calibration_ratio = j.value_or<double>("calibration_ratio", cfg.calibration_ratio);
    cfg.validation_ratio = j.value_or<double>("validation_ratio", cfg.validation_ratio);
    cfg.test_ratio = j.value_or<double>("test_ratio", cfg.test_ratio);
    cfg.split_seed = static_cast<uint64_t>(j.value_or<int64_t>("split_seed", static_cast<int64_t>(cfg.split_seed)));
cfg.explicit_splits = j.value_or<bool>(
    "explicit_splits", cfg.explicit_splits);
cfg.bootstrap_samples = j.value_or<int>("bootstrap_samples", cfg.bootstrap_samples);
    cfg.output_dir = j.value_or<std::string>("output_dir", cfg.output_dir);

    if (j.contains("dataset_paths") && j.at("dataset_paths").is_array()) {
        cfg.dataset_paths.clear();
        for (const auto& item : j.at("dataset_paths").as_array()) {
            cfg.dataset_paths.push_back(item.as_string());
        }
    }

    if (j.contains("inference") && j.at("inference").is_object()) {
        const auto& inf = j.at("inference");
        cfg.inference.backend = inf.value_or<std::string>("backend", cfg.inference.backend);
        cfg.inference.model_path = inf.value_or<std::string>("model_path", cfg.inference.model_path);
        cfg.inference.model_id = inf.value_or<std::string>("model_id", cfg.inference.model_id);
        cfg.inference.quantization = inf.value_or<std::string>("quantization", cfg.inference.quantization);
        cfg.inference.context_length = inf.value_or<int>("context_length", cfg.inference.context_length);
        cfg.inference.max_tokens = inf.value_or<int>("max_tokens", cfg.inference.max_tokens);
        cfg.inference.n_threads = inf.value_or<int>("n_threads", cfg.inference.n_threads);
        cfg.inference.temperature = inf.value_or<double>("temperature", cfg.inference.temperature);
        cfg.inference.top_p = inf.value_or<double>("top_p", cfg.inference.top_p);
        cfg.inference.seed = static_cast<uint64_t>(inf.value_or<int64_t>("seed", static_cast<int64_t>(cfg.inference.seed)));
        cfg.inference.deterministic = inf.value_or<bool>("deterministic", cfg.inference.deterministic);
        cfg.inference.top_k_probs = inf.value_or<int>("top_k_probs", cfg.inference.top_k_probs);
    }

    if (j.contains("adaptive") && j.at("adaptive").is_object()) {
        const auto& a = j.at("adaptive");
        cfg.adaptive.min_samples = a.value_or<int>("min_samples", cfg.adaptive.min_samples);
        cfg.adaptive.max_samples = a.value_or<int>("max_samples", cfg.adaptive.max_samples);
        cfg.adaptive.accept_confidence_threshold = a.value_or<double>("accept_confidence_threshold", cfg.adaptive.accept_confidence_threshold);
        cfg.adaptive.abstain_confidence_threshold = a.value_or<double>("abstain_confidence_threshold", cfg.adaptive.abstain_confidence_threshold);
        cfg.adaptive.uncertainty_threshold = a.value_or<double>("uncertainty_threshold", cfg.adaptive.uncertainty_threshold);
        cfg.adaptive.max_token_budget = a.value_or<int>("max_token_budget", cfg.adaptive.max_token_budget);
        cfg.adaptive.max_call_budget = a.value_or<int>("max_call_budget", cfg.adaptive.max_call_budget);
        cfg.adaptive.calibration_samples_per_question = a.value_or<int>("calibration_samples_per_question",
                    cfg.adaptive.calibration_samples_per_question);
        cfg.adaptive.sampling_temperature = a.value_or<double>("sampling_temperature", cfg.adaptive.sampling_temperature);
        cfg.adaptive.stopping_policy = a.value_or<std::string>("stopping_policy", cfg.adaptive.stopping_policy);
    }

    if (j.contains("selective") && j.at("selective").is_object()) {
        const auto& s = j.at("selective");
        cfg.selective.acceptance_threshold = s.value_or<double>("acceptance_threshold", cfg.selective.acceptance_threshold);
        if (s.contains("target_coverages") && s.at("target_coverages").is_array()) {
            cfg.selective.target_coverages.clear();
            for (const auto& c : s.at("target_coverages").as_array()) {
                cfg.selective.target_coverages.push_back(c.as_double());
            }
        }
    }

    if (j.contains("calibration") && j.at("calibration").is_object()) {
        const auto& c = j.at("calibration");
        cfg.calibration.method = c.value_or<std::string>("method", cfg.calibration.method);
        cfg.calibration.learning_rate = c.value_or<double>("learning_rate", cfg.calibration.learning_rate);
        cfg.calibration.max_iterations = c.value_or<int>("max_iterations", cfg.calibration.max_iterations);
        cfg.calibration.tolerance = c.value_or<double>("tolerance", cfg.calibration.tolerance);
        cfg.calibration.ece_bins = c.value_or<int>("ece_bins", cfg.calibration.ece_bins);
        cfg.calibration.model_save_path = c.value_or<std::string>("model_save_path", cfg.calibration.model_save_path);
        if (c.contains("l2_grid") && c.at("l2_grid").is_array()) {
            cfg.calibration.l2_grid.clear();
            for (const auto& v : c.at("l2_grid").as_array()) {
                cfg.calibration.l2_grid.push_back(v.as_double());
            }
        }
    }

    if (j.contains("features") && j.at("features").is_object()) {
        const auto& f = j.at("features");
        cfg.features.use_token_entropy = f.value_or<bool>("use_token_entropy", cfg.features.use_token_entropy);
        cfg.features.use_verbalised_confidence = f.value_or<bool>("use_verbalised_confidence", cfg.features.use_verbalised_confidence);
        cfg.features.use_semantic_disagreement = f.value_or<bool>("use_semantic_disagreement", cfg.features.use_semantic_disagreement);
        cfg.features.use_shift_indicators = f.value_or<bool>("use_shift_indicators", cfg.features.use_shift_indicators);
        cfg.features.semantic_similarity_threshold = f.value_or<double>("semantic_similarity_threshold", cfg.features.semantic_similarity_threshold);
        cfg.features.embedding_backend = f.value_or<std::string>("embedding_backend", cfg.features.embedding_backend);
        cfg.features.embedding_model_version = f.value_or<std::string>("embedding_model_version", cfg.features.embedding_model_version);
    }

   if (cfg.adaptive.max_samples < 1) {
        throw std::invalid_argument(
            "adaptive.max_samples must be >= 1");
    }

    if (cfg.adaptive.calibration_samples_per_question < 1) {
    throw std::invalid_argument(
        "adaptive.calibration_samples_per_question must be >= 1");
}

    return cfg;

}

Json ExperimentConfig::to_json() const {
    Json j = Json::object();
    j["experiment_id"] = experiment_id;
    j["config_version"] = config_version;
    Json ds = Json::array();
    for (const auto& p : dataset_paths) ds.push_back(p);
    j["dataset_paths"] = std::move(ds);
    j["calibration_ratio"] = calibration_ratio;
    j["validation_ratio"] = validation_ratio;
    j["test_ratio"] = test_ratio;
    j["split_seed"] = static_cast<int64_t>(split_seed);
j["explicit_splits"] = explicit_splits;
j["bootstrap_samples"] = bootstrap_samples;
    j["output_dir"] = output_dir;

    Json inf = Json::object();
    inf["backend"] = inference.backend;
    inf["model_path"] = inference.model_path;
    inf["model_id"] = inference.model_id;
    inf["quantization"] = inference.quantization;
    inf["context_length"] = inference.context_length;
    inf["max_tokens"] = inference.max_tokens;
    inf["n_threads"] = inference.n_threads;
    inf["temperature"] = inference.temperature;
    inf["top_p"] = inference.top_p;
    inf["seed"] = static_cast<int64_t>(inference.seed);
    inf["deterministic"] = inference.deterministic;
    inf["top_k_probs"] = inference.top_k_probs;
    j["inference"] = std::move(inf);

    Json a = Json::object();
    a["min_samples"] = adaptive.min_samples;
    a["max_samples"] = adaptive.max_samples;
    a["accept_confidence_threshold"] = adaptive.accept_confidence_threshold;
    a["abstain_confidence_threshold"] = adaptive.abstain_confidence_threshold;
    a["uncertainty_threshold"] = adaptive.uncertainty_threshold;
    a["max_token_budget"] = adaptive.max_token_budget;
    a["max_call_budget"] = adaptive.max_call_budget;
    a["calibration_samples_per_question"] =
    adaptive.calibration_samples_per_question;
    a["sampling_temperature"] = adaptive.sampling_temperature;
    a["stopping_policy"] = adaptive.stopping_policy;
    j["adaptive"] = std::move(a);

    Json s = Json::object();
    s["acceptance_threshold"] = selective.acceptance_threshold;
    Json cov = Json::array();
    for (double v : selective.target_coverages) cov.push_back(v);
    s["target_coverages"] = std::move(cov);
    j["selective"] = std::move(s);

    Json c = Json::object();
    c["method"] = calibration.method;
    Json l2 = Json::array();
    for (double v : calibration.l2_grid) l2.push_back(v);
    c["l2_grid"] = std::move(l2);
    c["learning_rate"] = calibration.learning_rate;
    c["max_iterations"] = calibration.max_iterations;
    c["tolerance"] = calibration.tolerance;
    c["ece_bins"] = calibration.ece_bins;
    c["model_save_path"] = calibration.model_save_path;
    j["calibration"] = std::move(c);

    Json f = Json::object();
    f["use_token_entropy"] = features.use_token_entropy;
    f["use_verbalised_confidence"] = features.use_verbalised_confidence;
    f["use_semantic_disagreement"] = features.use_semantic_disagreement;
    f["use_shift_indicators"] = features.use_shift_indicators;
    f["semantic_similarity_threshold"] = features.semantic_similarity_threshold;
    f["embedding_backend"] = features.embedding_backend;
    f["embedding_model_version"] = features.embedding_model_version;
    j["features"] = std::move(f);

    return j;
}

void ExperimentConfig::save(const std::string& path) const {
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to write config file: " + path);
    }
    ofs << to_json().dump(2) << '\n';
}

} // namespace cipher
