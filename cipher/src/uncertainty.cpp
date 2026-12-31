#include "cipher/uncertainty.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <regex>
#include <sstream>
#include <map>
namespace cipher {

namespace {

std::vector<std::string> tokenize_words(const std::string& text) {
    std::vector<std::string> tokens;
    std::string cur;
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            cur.push_back(static_cast<char>(std::tolower(c)));
        } else if (!cur.empty()) {
            tokens.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) tokens.push_back(std::move(cur));
    return tokens;
}

uint64_t fnv1a_hash(std::string_view s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

const std::vector<std::string>& UncertaintyFeatureVector::feature_names() {
    static const std::vector<std::string> names = {
        "mean_entropy",
        "max_entropy",
        "verbalised_confidence",
        "pairwise_disagreement",
        "cluster_entropy",
        "majority_vote_ratio",
        "question_token_count",
        "vocab_oov_rate",
        "embedding_distance",
        "structural_complexity"
    };
    return names;
}

std::vector<std::optional<double>> UncertaintyFeatureVector::to_optional_vector(const FeatureConfig& cfg) const {
    std::vector<std::optional<double>> v(kNumFeatures, std::nullopt);
    if (cfg.use_token_entropy) {
        v[0] = token_entropy.mean_entropy;
        v[1] = token_entropy.max_entropy;
    }
    if (cfg.use_verbalised_confidence) {
        v[2] = verbalised.score;
    }
    if (cfg.use_semantic_disagreement) {
        v[3] = disagreement.pairwise_disagreement;
        v[4] = disagreement.cluster_entropy;
        v[5] = disagreement.majority_vote_ratio;
    }
    if (cfg.use_shift_indicators) {
        v[6] = shift.question_token_count;
        v[7] = shift.vocab_oov_rate;
        v[8] = shift.embedding_distance;
        v[9] = shift.structural_complexity;
    }
    return v;
}

Json UncertaintyFeatureVector::to_json() const {
    auto opt_to_json = [](const std::optional<double>& opt) -> Json {
        return opt.has_value() ? Json(*opt) : Json(nullptr);
    };

    Json j = Json::object();
    Json te = Json::object();
    te["mean_entropy"] = opt_to_json(token_entropy.mean_entropy);
    te["max_entropy"] = opt_to_json(token_entropy.max_entropy);
    te["valid_token_count"] = static_cast<int64_t>(token_entropy.valid_token_count);
    j["token_entropy"] = std::move(te);

    Json vc = Json::object();
    vc["score"] = opt_to_json(verbalised.score);
    vc["parse_failed"] = verbalised.parse_failed;
    j["verbalised_confidence"] = std::move(vc);

    Json sd = Json::object();
    sd["pairwise_disagreement"] = opt_to_json(disagreement.pairwise_disagreement);
    sd["cluster_entropy"] = opt_to_json(disagreement.cluster_entropy);
    sd["majority_vote_ratio"] = opt_to_json(disagreement.majority_vote_ratio);
    sd["num_responses"] = static_cast<int64_t>(disagreement.num_responses);
    sd["num_clusters"] = static_cast<int64_t>(disagreement.num_clusters);
    sd["similarity_threshold"] = disagreement.similarity_threshold;
    sd["embedding_model_version"] = disagreement.embedding_model_version;
    j["semantic_disagreement"] = std::move(sd);

    Json sh = Json::object();
    sh["question_char_length"] = shift.question_char_length;
    sh["question_token_count"] = shift.question_token_count;
    sh["vocab_oov_rate"] = shift.vocab_oov_rate;
    sh["type_token_ratio"] = shift.type_token_ratio;
    sh["embedding_distance"] = shift.embedding_distance;
    sh["structural_complexity"] = shift.structural_complexity;
    sh["domain_label"] = shift.domain_label;
    j["shift_indicators"] = std::move(sh);

    return j;
}

// ============================================================================
// EmbeddingBackend & NgramTfidfEmbeddingBackend
// ============================================================================
double EmbeddingBackend::cosine_similarity(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.empty() || a.size() != b.size()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na <= 1e-12 || nb <= 1e-12) return 0.0;
    return std::clamp(dot / (std::sqrt(na) * std::sqrt(nb)), -1.0, 1.0);
}

NgramTfidfEmbeddingBackend::NgramTfidfEmbeddingBackend(size_t dim, std::string version_tag)
    : dim_(dim), version_(std::move(version_tag)) {}

std::vector<double> NgramTfidfEmbeddingBackend::embed(const std::string& text) const {
    std::vector<double> vec(dim_, 0.0);
    std::string norm = normalize_answer_text(text);
    if (norm.empty()) return vec;

    // Word unigrams + bigrams
    auto words = tokenize_words(norm);
    for (size_t i = 0; i < words.size(); ++i) {
        size_t idx = fnv1a_hash("w:" + words[i]) % dim_;
        vec[idx] += 2.0;
        if (i + 1 < words.size()) {
            size_t bidx = fnv1a_hash("b:" + words[i] + "_" + words[i + 1]) % dim_;
            vec[bidx] += 1.5;
        }
    }

    // Character 3-grams for morphological/numeric sensitivity
    std::string padded = " " + norm + " ";
    for (size_t i = 0; i + 3 <= padded.size(); ++i) {
        size_t cidx = fnv1a_hash(std::string_view(padded).substr(i, 3)) % dim_;
        vec[cidx] += 1.0;
    }

    // L2 normalize
    double norm2 = 0.0;
    for (double v : vec) norm2 += v * v;
    if (norm2 > 1e-12) {
        double inv = 1.0 / std::sqrt(norm2);
        for (double& v : vec) v *= inv;
    }
    return vec;
}

// ============================================================================
// UncertaintyExtractor
// ============================================================================
UncertaintyExtractor::UncertaintyExtractor(const FeatureConfig& config,
                                           std::shared_ptr<EmbeddingBackend> embedder)
    : config_(config),
      embedder_(embedder ? std::move(embedder)
                         : std::make_shared<NgramTfidfEmbeddingBackend>(256, config.embedding_model_version)) {}

void UncertaintyExtractor::fit_reference_distribution(const std::vector<Sample>& calibration_samples) {
    calibration_vocab_.clear();
    calibration_centroid_.clear();
    if (calibration_samples.empty()) {
        reference_fitted_ = false;
        return;
    }

    for (const auto& s : calibration_samples) {
        auto words = tokenize_words(s.question);
        for (const auto& w : words) calibration_vocab_.insert(w);

        auto emb = embedder_->embed(s.question);
        if (calibration_centroid_.empty()) {
            calibration_centroid_.assign(emb.size(), 0.0);
        }
        for (size_t i = 0; i < emb.size(); ++i) {
            calibration_centroid_[i] += emb[i];
        }
    }

    double n = static_cast<double>(calibration_samples.size());
    for (double& v : calibration_centroid_) v /= n;
    reference_fitted_ = true;
}

double UncertaintyExtractor::compute_shannon_entropy(const std::vector<double>& probs) {
    if (probs.empty()) return 0.0;
    double sum = 0.0;
    for (double p : probs) {
        if (p > 0.0) sum += p;
    }
    if (sum <= 0.0) return 0.0;

    double h = 0.0;
    for (double p : probs) {
        if (p > 0.0) {
            double pn = p / sum;
            h -= pn * std::log(pn);
        }
    }
    return std::max(0.0, h);
}

TokenEntropyFeatures UncertaintyExtractor::extract_token_entropy(
    const GenerationResult& result) {

    TokenEntropyFeatures out;

    if (!result.has_token_probs || result.token_distributions.empty()) {
        return out;
    }

    double sum_h = 0.0;
    double max_h = -std::numeric_limits<double>::infinity();
    size_t valid = 0;

    for (const auto& td : result.token_distributions) {
        double h = 0.0;

        if (td.full_entropy.has_value() &&
            std::isfinite(*td.full_entropy) &&
            *td.full_entropy >= 0.0) {

            // Prefer full-vocabulary entropy from native model logits.
            h = *td.full_entropy;

        } else if (!td.top_probs.empty()) {

            // Backward-compatible fallback for mock and older replay data.
            h = compute_shannon_entropy(td.top_probs);

        } else {
            continue;
        }

        if (!std::isfinite(h) || h < 0.0) {
            continue;
        }

        sum_h += h;
        max_h = std::max(max_h, h);
        valid++;
    }

    if (valid > 0) {
        out.mean_entropy = sum_h / static_cast<double>(valid);
        out.max_entropy = max_h;
        out.valid_token_count = valid;
    }

    return out;
}

VerbalisedConfidenceResult UncertaintyExtractor::parse_verbalised_confidence(const std::string& raw_text) {
    VerbalisedConfidenceResult res;
    res.raw_response = raw_text;

    if (raw_text.empty()) {
        res.parse_failed = true;
        res.error_reason = "Empty response";
        return res;
    }

    // Match percentage (e.g., "85%" or "85.5%") or decimal probability ("0.85", "1.0")
    static const std::regex pct_re(R"(([-+]?\d+(?:\.\d+)?)\s*%)");
    static const std::regex num_re(R"(([-+]?\d+(?:\.\d+)?))");

    std::smatch match;
    if (std::regex_search(raw_text, match, pct_re)) {
        try {
            double val = std::stod(match[1].str());
            if (val < 0.0 || val > 100.0) {
                res.parse_failed = true;
                res.error_reason = "Percentage outside [0, 100]";
                return res;
            }
            res.score = val / 100.0;
            return res;
        } catch (...) {
            res.parse_failed = true;
            res.error_reason = "Malformed percentage";
            return res;
        }
    }

    if (std::regex_search(raw_text, match, num_re)) {
        try {
            double val = std::stod(match[1].str());
            if (val >= 0.0 && val <= 1.0) {
                res.score = val;
                return res;
            }
            res.parse_failed = true;
            res.error_reason = "Confidence score outside [0, 1]";
            return res;
        } catch (...) {
            res.parse_failed = true;
            res.error_reason = "Malformed numeric value";
            return res;
        }
    }

    res.parse_failed = true;
    res.error_reason = "No numeric confidence found";
    return res;
}

SemanticDisagreementFeatures UncertaintyExtractor::extract_semantic_disagreement(
    const std::vector<std::string>& responses,
    const std::string& domain) const {
    SemanticDisagreementFeatures out;
    out.num_responses = responses.size();
    out.similarity_threshold = config_.semantic_similarity_threshold;
    out.embedding_model_version = embedder_->version();

    if (responses.size() < 2) {
        // Explicit missingness when only 1 response exists
        return out;
    }

    if (domain == "mathematics") {
        std::vector<std::optional<double>> values;
        values.reserve(responses.size());

        for (const auto& response : responses) {
            const std::string answer = extract_math_answer(response);
            try {
                size_t used = 0;
                const double value = std::stod(answer, &used);
                if (answer.empty() || used != answer.size() ||
                    !std::isfinite(value)) {
                    values.push_back(std::nullopt);
                } else {
                    values.push_back(value);
                }
            } catch (...) {
                values.push_back(std::nullopt);
            }
        }

        double agreement_sum = 0.0;
        size_t pair_count = 0;
        std::vector<double> cluster_values;

        for (size_t i = 0; i < values.size(); ++i) {
            for (size_t j = i + 1; j < values.size(); ++j) {
                const bool same =
                    values[i].has_value() && values[j].has_value() &&
                    *values[i] == *values[j];
                agreement_sum += same ? 1.0 : 0.0;
                ++pair_count;
            }
        }

        for (const auto& value : values) {
            if (!value.has_value()) continue;

            if (std::find(cluster_values.begin(), cluster_values.end(),
                          *value) == cluster_values.end()) {
                cluster_values.push_back(*value);
            }
        }

        std::vector<size_t> counts(cluster_values.size(), 0);
        for (const auto& value : values) {
            if (!value.has_value()) continue;
            auto it = std::find(cluster_values.begin(), cluster_values.end(),
                                *value);
            if (it != cluster_values.end()) {
                ++counts[static_cast<size_t>(
                    std::distance(cluster_values.begin(), it))];
            }
        }

        const size_t invalid_count =
            static_cast<size_t>(std::count_if(
                values.begin(), values.end(),
                [](const auto& v) { return !v.has_value(); }));

        if (invalid_count > 0) {
            cluster_values.push_back(
                std::numeric_limits<double>::quiet_NaN());
            counts.push_back(invalid_count);
        }

        const size_t max_cluster = counts.empty()
            ? 0
            : *std::max_element(counts.begin(), counts.end());

        std::vector<double> probabilities;
        for (size_t count : counts) {
            probabilities.push_back(
                static_cast<double>(count) /
                static_cast<double>(responses.size()));
        }

        out.pairwise_disagreement =
            pair_count == 0 ? std::nullopt
                            : std::optional<double>(
                                  1.0 - agreement_sum /
                                      static_cast<double>(pair_count));
        out.num_clusters = counts.size();
        out.cluster_entropy = compute_shannon_entropy(probabilities);
        out.majority_vote_ratio =
            static_cast<double>(max_cluster) /
            static_cast<double>(responses.size());

        return out;
    }

    std::vector<std::string> normalized;
    std::vector<std::vector<double>> embeddings;
    normalized.reserve(responses.size());
    embeddings.reserve(responses.size());

    for (const auto& r : responses) {
        std::string n = normalize_answer_text(r);
        normalized.push_back(n);
        embeddings.push_back(embedder_->embed(n));
    }

    // Pairwise semantic similarity and greedy equivalence clustering
    double sim_sum = 0.0;
    size_t pair_count = 0;
    std::vector<std::vector<size_t>> clusters;

    for (size_t i = 0; i < responses.size(); ++i) {
        for (size_t j = i + 1; j < responses.size(); ++j) {
            double sim = (normalized[i] == normalized[j])
                             ? 1.0
                             : EmbeddingBackend::cosine_similarity(embeddings[i], embeddings[j]);
            sim = std::clamp(sim, 0.0, 1.0);
            sim_sum += sim;
            pair_count++;
        }

        // Assign response i to first semantically equivalent cluster
        bool placed = false;
        for (auto& cluster : clusters) {
            size_t rep = cluster.front();
            double sim = (normalized[i] == normalized[rep])
                             ? 1.0
                             : EmbeddingBackend::cosine_similarity(embeddings[i], embeddings[rep]);
            if (sim >= config_.semantic_similarity_threshold) {
                cluster.push_back(i);
                placed = true;
                break;
            }
        }
        if (!placed) {
            clusters.push_back({i});
        }
    }

    out.pairwise_disagreement = 1.0 - (sim_sum / static_cast<double>(pair_count));
    out.num_clusters = clusters.size();

    size_t max_cluster = 0;
    std::vector<double> cluster_probs;
    cluster_probs.reserve(clusters.size());
    for (const auto& c : clusters) {
        if (c.size() > max_cluster) max_cluster = c.size();
        cluster_probs.push_back(static_cast<double>(c.size()) / static_cast<double>(responses.size()));
    }
    out.cluster_entropy = compute_shannon_entropy(cluster_probs);
    out.majority_vote_ratio = static_cast<double>(max_cluster) / static_cast<double>(responses.size());
    return out;
}

ShiftIndicatorFeatures UncertaintyExtractor::extract_shift_indicators(const Sample& sample) const {
    ShiftIndicatorFeatures out;
    out.domain_label = sample.domain;
    out.question_char_length = static_cast<double>(sample.question.size());

    auto words = tokenize_words(sample.question);
    out.question_token_count = static_cast<double>(words.size());

    if (!words.empty()) {
        std::unordered_set<std::string> uniq(words.begin(), words.end());
        out.type_token_ratio = static_cast<double>(uniq.size()) / static_cast<double>(words.size());

        if (reference_fitted_ && !calibration_vocab_.empty()) {
            size_t oov = 0;
            for (const auto& w : words) {
                if (calibration_vocab_.count(w) == 0) oov++;
            }
            out.vocab_oov_rate = static_cast<double>(oov) / static_cast<double>(words.size());
        }
    }

    if (reference_fitted_ && !calibration_centroid_.empty()) {
        auto emb = embedder_->embed(sample.question);
        double sim = EmbeddingBackend::cosine_similarity(emb, calibration_centroid_);
        out.embedding_distance = std::clamp(1.0 - sim, 0.0, 2.0);
    }

    // Structural complexity: clauses, numeric literals, parentheses, multi-step indicators
    int clauses = 1;
    int digits = 0;
    int nesting = 0;
    for (char c : sample.question) {
        if (c == ',' || c == ';' || c == ':' || c == '?') clauses++;
        if (std::isdigit(static_cast<unsigned char>(c))) digits++;
        if (c == '(' || c == '[' || c == '{') nesting++;
    }
    out.structural_complexity =
        static_cast<double>(clauses) + 0.25 * static_cast<double>(digits) + 0.5 * static_cast<double>(nesting);

    return out;
}


std::optional<double> UncertaintyExtractor::compute_oov_rate(
    const std::string& question,
    const std::vector<Sample>& reference_samples) {

    std::unordered_set<std::string> vocabulary;

    for (const auto& sample : reference_samples) {
        auto words = tokenize_words(sample.question);
        vocabulary.insert(words.begin(), words.end());
    }

    auto words = tokenize_words(question);

    if (words.empty() || vocabulary.empty()) {
        return std::nullopt;
    }

    size_t oov = 0;

    for (const auto& word : words) {
        if (vocabulary.count(word) == 0) {
            ++oov;
        }
    }

    return static_cast<double>(oov) /
           static_cast<double>(words.size());
}

std::vector<std::optional<double>>
UncertaintyExtractor::compute_group_cross_fitted_oov(
    const std::vector<Sample>& samples,
    size_t max_folds) {

    std::map<std::string, std::vector<size_t>> groups;

    for (size_t i = 0; i < samples.size(); ++i) {
        const std::string key = samples[i].base_id.empty()
            ? samples[i].id
            : samples[i].base_id;

        groups[key].push_back(i);
    }

    std::vector<std::optional<double>> result(samples.size());

    if (groups.size() < 2 || max_folds < 2) {
        return result;
    }

    const size_t fold_count = std::min(max_folds, groups.size());

    std::vector<size_t> fold_for_sample(samples.size(), 0);

    size_t group_index = 0;

    for (const auto& [key, indices] : groups) {
        const size_t fold = group_index++ % fold_count;

        for (size_t index : indices) {
            fold_for_sample[index] = fold;
        }
    }

    for (size_t fold = 0; fold < fold_count; ++fold) {
        std::vector<Sample> reference_samples;

        for (size_t i = 0; i < samples.size(); ++i) {
            if (fold_for_sample[i] != fold) {
                reference_samples.push_back(samples[i]);
            }
        }

        for (size_t i = 0; i < samples.size(); ++i) {
            if (fold_for_sample[i] == fold) {
                result[i] = compute_oov_rate(
                    samples[i].question, reference_samples);
            }
        }
    }

    return result;
}

std::string UncertaintyExtractor::select_consensus_answer(
    const std::vector<std::string>& answers,
    const std::string& domain) const {
    if (answers.empty()) return "";

    if (domain == "mathematics") {
        std::vector<double> values;
        std::vector<size_t> counts;

        for (const auto& answer : answers) {
            const std::string extracted = extract_math_answer(answer);
            if (extracted.empty()) continue;

            double value;
            try {
                size_t used = 0;
                value = std::stod(extracted, &used);
                if (used != extracted.size() || !std::isfinite(value)) {
                    continue;
                }
            } catch (...) {
                continue;
            }

            auto it = std::find(values.begin(), values.end(), value);
            if (it == values.end()) {
                values.push_back(value);
                counts.push_back(1);
            } else {
                ++counts[static_cast<size_t>(
                    std::distance(values.begin(), it))];
            }
        }

        if (values.empty()) return "";

        const size_t max_count =
            *std::max_element(counts.begin(), counts.end());

        size_t winner = values.size();
        size_t winners = 0;

        for (size_t i = 0; i < counts.size(); ++i) {
            if (counts[i] == max_count) {
                winner = i;
                ++winners;
            }
        }

        // Tied numerical modes are ambiguous: abstain.
        if (winners != 1) return "";

        std::ostringstream result;
        result << std::setprecision(15) << values[winner];
        return result.str();
    }

    if (answers.size() == 1) return answers.front();

    std::vector<std::string> norms;
    std::vector<std::vector<double>> embs;
    for (const auto& a : answers) {
        norms.push_back(normalize_answer_text(a));
        embs.push_back(embedder_->embed(norms.back()));
    }

    std::vector<std::vector<size_t>> clusters;
    for (size_t i = 0; i < answers.size(); ++i) {
        bool placed = false;
        for (auto& c : clusters) {
            size_t rep = c.front();
            double sim = (norms[i] == norms[rep])
                             ? 1.0
                             : EmbeddingBackend::cosine_similarity(embs[i], embs[rep]);
            if (sim >= config_.semantic_similarity_threshold) {
                c.push_back(i);
                placed = true;
                break;
            }
        }
        if (!placed) clusters.push_back({i});
    }

    auto best = std::max_element(clusters.begin(), clusters.end(),
                                 [](const auto& a, const auto& b) { return a.size() < b.size(); });
    return answers[best->front()];
}

} // namespace cipher
