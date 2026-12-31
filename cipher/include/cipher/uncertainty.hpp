#pragma once

#include "cipher/config.hpp"
#include "cipher/dataset.hpp"
#include "cipher/inference.hpp"
#include "cipher/json.hpp"
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cipher {

// FR-03.1: Token Entropy Result
struct TokenEntropyFeatures {
    std::optional<double> mean_entropy;
    std::optional<double> max_entropy;
    size_t valid_token_count = 0;
};

// FR-03.2: Verbalised Confidence Result
struct VerbalisedConfidenceResult {
    std::optional<double> score; // Strictly in [0.0, 1.0] if parsed
    bool parse_failed = false;
    std::string raw_response;
    std::string error_reason;
};

// FR-03.3: Semantic Disagreement Result
struct SemanticDisagreementFeatures {
    std::optional<double> pairwise_disagreement; // 1.0 - mean pairwise cosine similarity
    std::optional<double> cluster_entropy;       // Entropy over semantic equivalence clusters
    std::optional<double> majority_vote_ratio;   // Fraction of responses in largest cluster
    size_t num_responses = 0;
    size_t num_clusters = 0;
    double similarity_threshold = 0.72;
    std::string embedding_model_version;
};

// FR-03.4: Distribution-Shift Indicators (indicators only, not definitive OOD detectors)
struct ShiftIndicatorFeatures {
    double question_char_length = 0.0;
    double question_token_count = 0.0;
    double vocab_oov_rate = 0.0;        // Fraction of tokens unseen in calibration set
    double type_token_ratio = 0.0;      // Lexical diversity
    double embedding_distance = 0.0;    // Cosine distance to calibration centroid
    double structural_complexity = 0.0; // Clauses, numbers, punctuation, nesting proxy
    std::string domain_label;
};

// Unified feature bundle for a sample (explicit std::optional preserves missingness)
struct UncertaintyFeatureVector {
    TokenEntropyFeatures token_entropy;
    VerbalisedConfidenceResult verbalised;
    SemanticDisagreementFeatures disagreement;
    ShiftIndicatorFeatures shift;

    // Converts enabled features to fixed-length numeric vector with missingness mask
    // Feature order:
    //   0: mean_entropy
    //   1: max_entropy
    //   2: verbalised_confidence
    //   3: pairwise_disagreement
    //   4: cluster_entropy
    //   5: majority_vote_ratio
    //   6: question_token_count
    //   7: vocab_oov_rate
    //   8: embedding_distance
    //   9: structural_complexity
    static constexpr size_t kNumFeatures = 10;
    static const std::vector<std::string>& feature_names();

    std::vector<std::optional<double>> to_optional_vector(const FeatureConfig& cfg) const;
    Json to_json() const;
};

// Pluggable embedding backend for semantic similarity and shift centroid distance
class EmbeddingBackend {
public:
    virtual ~EmbeddingBackend() = default;
    virtual std::string version() const = 0;
    virtual std::vector<double> embed(const std::string& text) const = 0;
    static double cosine_similarity(const std::vector<double>& a, const std::vector<double>& b);
};

// Deterministic local character/word n-gram hashing TF-IDF embedding backend (CPU-only, zero external deps)
class NgramTfidfEmbeddingBackend : public EmbeddingBackend {
public:
    explicit NgramTfidfEmbeddingBackend(size_t dim = 256, std::string version_tag = "ngram_tfidf_v1");
    std::string version() const override { return version_; }
    std::vector<double> embed(const std::string& text) const override;

private:
    size_t dim_;
    std::string version_;
};

class UncertaintyExtractor {
public:
    explicit UncertaintyExtractor(const FeatureConfig& config,
                                  std::shared_ptr<EmbeddingBackend> embedder = nullptr);

    // Fits reference vocabulary and centroid strictly on calibration split (never test)
    void fit_reference_distribution(const std::vector<Sample>& calibration_samples);

    // FR-03.1: H(X) = -sum p(x) log p(x)
    static double compute_shannon_entropy(const std::vector<double>& probs);
    static TokenEntropyFeatures extract_token_entropy(const GenerationResult& result);

    // FR-03.2: Parse model's verbalised confidence string
    static VerbalisedConfidenceResult parse_verbalised_confidence(const std::string& raw_text);

    // FR-03.3: Compute semantic disagreement across multiple candidate responses
    SemanticDisagreementFeatures extract_semantic_disagreement(
        const std::vector<std::string>& responses,
        const std::string& domain = "") const;

    // FR-03.4: Compute shift indicator features relative to fitted calibration distribution
    ShiftIndicatorFeatures extract_shift_indicators(const Sample& sample) const;
   
   // Computes OOV rate against an explicitly supplied reference set.
static std::optional<double> compute_oov_rate(
    const std::string& question,
    const std::vector<Sample>& reference_samples);

// Computes group-aware cross-fitted OOV scores.
// Samples sharing a base_id are always assigned to the same fold.
static std::vector<std::optional<double>> compute_group_cross_fitted_oov(
    const std::vector<Sample>& samples,
    size_t max_folds = 5);
    // Convenience: majority answer selection among semantic clusters
    std::string select_consensus_answer(
        const std::vector<std::string>& answers,
        const std::string& domain = "") const;

private:
    FeatureConfig config_;
    std::shared_ptr<EmbeddingBackend> embedder_;
    std::unordered_set<std::string> calibration_vocab_;
    std::vector<double> calibration_centroid_;
    bool reference_fitted_ = false;
};

} // namespace cipher
