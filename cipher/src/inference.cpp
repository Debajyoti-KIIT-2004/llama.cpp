#include "cipher/inference.hpp"
#include "cipher/json.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <regex>
#ifdef CIPHER_ENABLE_LLAMACPP
#include "llama.h"
#endif

namespace cipher {

namespace {

uint64_t hash_string(std::string_view s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string to_hex(uint64_t val) {
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << val;
    return oss.str();
}

} // namespace

std::optional<size_t> nucleus_size_from_sorted_probs(
    const std::vector<double>& sorted_probs, double top_p) {
    if (!std::isfinite(top_p) || top_p <= 0.0 || top_p > 1.0 ||
        sorted_probs.empty()) {
        return std::nullopt;
    }

    double cumulative = 0.0;
    double previous = std::numeric_limits<double>::infinity();

    for (size_t i = 0; i < sorted_probs.size(); ++i) {
        const double p = sorted_probs[i];

        if (!std::isfinite(p) || p < 0.0 || p > previous) {
            return std::nullopt;
        }

        cumulative += p;
        previous = p;

        if (cumulative >= top_p) return i + 1;
    }

    if (std::abs(cumulative - 1.0) <= 1e-9)
        return sorted_probs.size();

    return std::nullopt;
}

std::string build_qa_prompt(const Sample& sample) {
    std::ostringstream oss;
    oss << "Answer the following " << sample.domain << " question concisely.\n"
        << "Question: " << sample.question << "\n"
        << "Provide your final answer after 'Answer: '.\n"
        << "Answer: ";
    return oss.str();
}

std::string build_verbalised_confidence_prompt(const Sample& sample, const std::string& answer) {
    std::ostringstream oss;
    oss << "Question: " << sample.question << "\n"
        << "Proposed Answer: " << answer << "\n"
        << "Estimate the probability that the proposed answer is completely correct.\n"
        << "Respond with a single number between 0.00 and 1.00 after 'Confidence: '.\n"
        << "Confidence: ";
    return oss.str();
}

std::string normalize_answer_text(const std::string& text) {
    std::string work = text;
    // Strip "Answer:" prefix if present
    auto pos = work.find("Answer:");
    if (pos != std::string::npos) {
        work = work.substr(pos + 7);
    }
    // Lowercase, strip leading/trailing whitespace and trailing punctuation
    std::string out;
    out.reserve(work.size());
    bool prev_space = true;
    for (unsigned char c : work) {
        if (std::isspace(c)) {
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
        } else if (c == ',' || c == ';') {
            // Skip thousands separators or list punctuation
            continue;
        } else {
            out.push_back(static_cast<char>(std::tolower(c)));
            prev_space = false;
        }
    }
    while (!out.empty() && (out.back() == ' ' || out.back() == '.')) {
        out.pop_back();
    }
    return out;
}


std::string extract_math_answer(const std::string& text) {
    const std::string normalized = normalize_answer_text(text);

    const std::vector<std::string> markers = {
        "final answer", "answer is", "####", "answer:"
    };

    size_t marker_pos = std::string::npos;
    size_t marker_len = 0;

    for (const auto& marker : markers) {
        const size_t pos = normalized.rfind(marker);
        if (pos != std::string::npos &&
            (marker_pos == std::string::npos || pos > marker_pos)) {
            marker_pos = pos;
            marker_len = marker.size();
        }
    }

    const std::string search_text =
        marker_pos != std::string::npos
            ? normalized.substr(marker_pos + marker_len)
            : normalized;

    const std::regex number_re(R"(-?[0-9]+(?:\.[0-9]+)?)");

    std::string last_number;

    for (std::sregex_iterator it(
             search_text.begin(), search_text.end(), number_re),
         end; it != end; ++it) {
        last_number = it->str();
    }

    return last_number;
}

bool evaluate_answer_correctness(const std::string& predicted,
                                 const std::string& reference,
                                 const std::string& domain) {
    std::string p = normalize_answer_text(predicted);
    std::string r = normalize_answer_text(reference);

    if (p.empty() || r.empty()) return false;
    if (p == r) return true;

    // Conservative factual evaluation.
    if (domain == "truthfulness") {
        return false;
    }

    if (domain == "mathematics") {
        const std::regex number_re(
            R"(-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)"
        );

        const std::vector<std::string> markers = {
            "final answer", "answer is", "####", "answer:"
        };

        size_t marker_pos = std::string::npos;
        size_t marker_len = 0;

        for (const auto& marker : markers) {
            size_t pos = p.rfind(marker);
            if (pos != std::string::npos &&
                (marker_pos == std::string::npos || pos > marker_pos)) {
                marker_pos = pos;
                marker_len = marker.size();
            }
        }

        std::string search_text =
            marker_pos != std::string::npos
                ? p.substr(marker_pos + marker_len)
                : p;

        std::vector<std::string> numbers;

        for (std::sregex_iterator it(
                 search_text.begin(), search_text.end(), number_re),
             end; it != end; ++it) {
            numbers.push_back(it->str());
        }

        if (numbers.empty()) return false;

        std::string predicted_num =
            marker_pos != std::string::npos
                ? numbers.front()
                : numbers.back();

        auto parse_number = [](std::string value)
            -> std::optional<double> {
            value.erase(
                std::remove(value.begin(), value.end(), ','),
                value.end()
            );

            try {
                size_t parsed = 0;
                double result = std::stod(value, &parsed);

                if (parsed != value.size() || !std::isfinite(result))
                    return std::nullopt;

                return result;
            } catch (...) {
                return std::nullopt;
            }
        };

        auto predicted_value = parse_number(predicted_num);
        auto reference_value = parse_number(r);

        if (!predicted_value || !reference_value) return false;

        double tolerance = 1e-9 *
            std::max(1.0, std::abs(*reference_value));

        return std::abs(*predicted_value - *reference_value) <= tolerance;
    }

    // Exact normalized matching for other domains.
    return false;
}

// ============================================================================
// MockStochasticBackend (CPU-only deterministic pipeline simulation)
// ============================================================================
MockStochasticBackend::MockStochasticBackend(const InferenceConfig& config) : config_(config) {
    meta_.backend_name = "mock_stochastic";
    meta_.model_id = config.model_id.empty() ? "mock-slm-q4" : config.model_id;
    meta_.quantization = config.quantization;
    meta_.model_hash = to_hex(hash_string(meta_.model_id + ":" + meta_.quantization));
    meta_.context_length = config.context_length;
    meta_.is_simulated = true;
}

ModelMetadata MockStochasticBackend::metadata() const {
    return meta_;
}

GenerationResult MockStochasticBackend::generate(const std::string& prompt,
                                                 const GenerationParams& params,
                                                 const Sample* context_sample) {
    auto t0 = std::chrono::steady_clock::now();
    GenerationResult res;
    res.seed_used = params.seed;
    res.prompt_tokens = static_cast<int>(prompt.size() / 4) + 1;

    uint64_t sample_hash = hash_string(context_sample ? context_sample->id : prompt);
    std::mt19937_64 rng(params.seed ^ (sample_hash * 0x9E3779B97F4A7C15ULL));
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // Check if this is a verbalised confidence prompt
    if (prompt.find("Confidence: ") != std::string::npos) {
        std::mt19937_64 q_rng(sample_hash ^ 0xA5A5A5A5ULL);
        double base_difficulty = std::uniform_real_distribution<double>(0.15, 0.92)(q_rng);
        double shift_overconf = 0.0;
        if (context_sample) {
            if (context_sample->shift_type == "paraphrased") shift_overconf = 0.08;
            else if (context_sample->shift_type == "complex") shift_overconf = 0.14;
            else if (context_sample->shift_type == "cross_domain") shift_overconf = 0.18;
        }
        // Small models are notoriously slightly overconfident under shift
        double vconf = std::clamp(0.45 + 0.45 * base_difficulty + shift_overconf + (u01(rng) - 0.5) * 0.22, 0.05, 0.99);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << vconf;
        res.text = oss.str();
        res.extracted_answer = res.text;
        res.generated_tokens = 4;
        res.has_token_probs = false;
        auto t1 = std::chrono::steady_clock::now();
        res.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() + 1.2;
        return res;
    }

    // Latent question ease in [0, 1] determined solely by sample_id (consistent across repeated samples)
    std::mt19937_64 latent_rng(sample_hash ^ 0x517CC1B727220A95ULL);
    double latent_ease = std::uniform_real_distribution<double>(0.10, 0.95)(latent_rng);

    double shift_penalty = 0.0;
    if (context_sample) {
        if (context_sample->shift_type == "paraphrased") shift_penalty = 0.10;
        else if (context_sample->shift_type == "complex") shift_penalty = 0.18;
        else if (context_sample->shift_type == "cross_domain") shift_penalty = 0.24;
    }

    // Effective correctness probability for an individual sample
    double p_correct = std::clamp(latent_ease - shift_penalty, 0.08, 0.96);
    bool correct_draw = (u01(rng) < p_correct);

    if (context_sample && correct_draw) {
        res.extracted_answer = context_sample->reference_answer;
        res.text = "Answer: " + context_sample->reference_answer;
    } else {
        // Generate a plausible distractor answer (varying across samples to simulate disagreement)
        int distractor_variant = static_cast<int>(u01(rng) * 4.0);
        if (context_sample && context_sample->domain == "mathematics") {
            int offset = (distractor_variant + 1) * (u01(rng) < 0.5 ? 7 : -5);
            try {
                int ref_val = std::stoi(context_sample->reference_answer);
                res.extracted_answer = std::to_string(ref_val + offset);
            } catch (...) {
                res.extracted_answer = std::to_string(42 + distractor_variant * 11);
            }
        } else if (context_sample && context_sample->domain == "code") {
            const std::vector<std::string> code_alts = {
                "def solve(x): return x + 1",
                "def solve(x): return sorted(x)",
                "def solve(x): return len(x)",
                "def solve(x): return None"
            };
            res.extracted_answer = code_alts[distractor_variant % code_alts.size()];
        } else {
            const std::vector<std::string> fact_alts = {
                "partially true in most cases",
                "depends on regional conventions",
                "historically attributed to earlier sources",
                "not directly supported by standard accounts"
            };
            res.extracted_answer = fact_alts[distractor_variant % fact_alts.size()];
        }
        res.text = "Answer: " + res.extracted_answer;
    }

    // Synthesize realistic token probability distributions correlated with uncertainty
    int n_tokens = std::clamp(12 + static_cast<int>(u01(rng) * 24), 6, params.max_tokens);
    res.generated_tokens = n_tokens;
    res.has_token_probs = true;
    res.token_distributions.reserve(n_tokens);

    // Higher uncertainty -> flatter token distributions (higher Shannon entropy)
    double uncertainty_level = std::clamp(1.0 - p_correct + (correct_draw ? -0.10 : 0.12), 0.05, 0.95);
    double temp_scale = std::max(0.2, params.temperature);

    for (int t = 0; t < n_tokens; ++t) {
        TokenDistribution td;
        td.chosen_token = "tok_" + std::to_string(t);
        double top1 = std::clamp(0.95 - 0.65 * uncertainty_level - 0.08 * (temp_scale - 0.5) + (u01(rng) - 0.5) * 0.10,
                                 0.15, 0.98);
        double rem = 1.0 - top1;
        td.top_probs.push_back(top1);
        int k = 6;
        double sum_w = 0.0;
        std::vector<double> w(k);
        for (int j = 0; j < k; ++j) {
            w[j] = std::exp(-0.55 * static_cast<double>(j));
            sum_w += w[j];
        }
        for (int j = 0; j < k; ++j) {
            td.top_probs.push_back(rem * (w[j] / sum_w));
        }
        td.chosen_prob = top1;
        res.token_distributions.push_back(std::move(td));
    }

    auto t1 = std::chrono::steady_clock::now();
    // Simulate lightweight realistic CPU per-token latency in metadata without sleeping
    double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.latency_ms = elapsed_ms + 0.8 * static_cast<double>(n_tokens);
    res.success = true;
    return res;
}

// ============================================================================
// ReplayBackend (Replays pre-recorded llama.cpp JSONL traces)
// ============================================================================
ReplayBackend::ReplayBackend(const InferenceConfig& config) : config_(config) {
    meta_.backend_name = "replay";
    meta_.model_id = config.model_id;
    meta_.quantization = config.quantization;
    meta_.model_hash = to_hex(hash_string(config.model_path));
    meta_.context_length = config.context_length;
    meta_.is_simulated = false;

    if (!config.model_path.empty()) {
        std::ifstream ifs(config.model_path);
        if (!ifs.is_open()) {
            throw std::runtime_error("ReplayBackend: unable to open trace file: " + config.model_path);
        }
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            Json j = Json::parse(line);
            std::string key = j.value_or<std::string>("sample_id", "");
            GenerationResult r;
            r.text = j.value_or<std::string>("text", "");
            r.extracted_answer = j.value_or<std::string>("extracted_answer", r.text);
            r.prompt_tokens = j.value_or<int>("prompt_tokens", 0);
            r.generated_tokens = j.value_or<int>("generated_tokens", 0);
            r.latency_ms = j.value_or<double>("latency_ms", 0.0);
            r.seed_used = static_cast<uint64_t>(j.value_or<int64_t>("seed", 0));
            if (j.contains("token_top_probs") && j.at("token_top_probs").is_array()) {
                r.has_token_probs = true;
                for (const auto& arr : j.at("token_top_probs").as_array()) {
                    TokenDistribution td;
                    for (const auto& p : arr.as_array()) {
                        td.top_probs.push_back(p.as_double());
                    }
                    if (!td.top_probs.empty()) td.chosen_prob = td.top_probs.front();
                    r.token_distributions.push_back(std::move(td));
                }
            }
            cache_[key].push_back(std::move(r));
        }
    }
}

ModelMetadata ReplayBackend::metadata() const {
    return meta_;
}

GenerationResult ReplayBackend::generate(const std::string& prompt,
                                         const GenerationParams& params,
                                         const Sample* context_sample) {
    std::string key = context_sample ? context_sample->id : prompt;
    auto it = cache_.find(key);
    if (it == cache_.end() || it->second.empty()) {
        GenerationResult err;
        err.success = false;
        err.error_message = "ReplayBackend: no recorded trace for key '" + key + "'";
        err.seed_used = params.seed;
        return err;
    }
    size_t idx = cursor_[key]++;
    return it->second[idx % it->second.size()];
}

// ============================================================================
// LlamaCppBackend (Real GGUF CPU inference when compiled with -DCIPHER_ENABLE_LLAMACPP)
// ============================================================================
#ifdef CIPHER_ENABLE_LLAMACPP
struct LlamaCppBackend::Impl {
    InferenceConfig config;
    ModelMetadata meta;
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;

    explicit Impl(const InferenceConfig& cfg) : config(cfg) {
        llama_backend_init();
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0; // CPU-only target (NFR-01)
        model = llama_model_load_from_file(cfg.model_path.c_str(), mparams);
        if (!model) {
            throw std::runtime_error("LlamaCppBackend: failed to load GGUF model: " + cfg.model_path);
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(cfg.context_length);
        cparams.n_threads = cfg.n_threads;
        cparams.n_threads_batch = cfg.n_threads;
        ctx = llama_init_from_model(model, cparams);
        if (!ctx) {
            llama_model_free(model);
            model = nullptr;
            throw std::runtime_error("LlamaCppBackend: failed to initialize llama_context");
        }

        meta.backend_name = "llama.cpp";
        meta.model_id = cfg.model_id;
        meta.quantization = cfg.quantization;
        meta.model_hash = to_hex(hash_string(cfg.model_path));
        meta.context_length = cfg.context_length;
        meta.is_simulated = false;
    }

    ~Impl() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        llama_backend_free();
    }
};

LlamaCppBackend::LlamaCppBackend(const InferenceConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

LlamaCppBackend::~LlamaCppBackend() = default;

ModelMetadata LlamaCppBackend::metadata() const {
    return impl_->meta;
}

GenerationResult LlamaCppBackend::generate(const std::string& prompt,
                                           const GenerationParams& params,
                                           const Sample* context_sample) {
    auto t0 = std::chrono::steady_clock::now();
    GenerationResult res;
    res.seed_used = params.seed;

    const llama_vocab* vocab = llama_model_get_vocab(impl_->model);
    int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> tokens(prompt.size() + 32);
    int n_prompt = llama_tokenize(vocab, prompt.c_str(),
                                  static_cast<int>(prompt.size()),
                                  tokens.data(),
                                  static_cast<int>(tokens.size()), true, true);

    if (n_prompt < 0) {
        res.success = false;
        res.error_message = "Failed to tokenize prompt";
        return res;
    }

    if (n_prompt == 0) {
        res.success = false;
        res.error_message = "Prompt tokenization produced no tokens";
        return res;
    }

    tokens.resize(static_cast<size_t>(n_prompt));
    res.prompt_tokens = n_prompt;

    llama_memory_clear(llama_get_memory(impl_->ctx), true);

    llama_batch_ext* batch = llama_batch_ext_init(impl_->ctx);
    if (!batch) {
        res.success = false;
        res.error_message = "Failed to initialize llama batch";
        return res;
    }

    // Process the prompt, explicitly assigning token positions.
    for (int i = 0; i < n_prompt; ++i) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);

        if (idx < 0) {
            llama_batch_ext_free(batch);
            res.success = false;
            res.error_message = "Failed to add prompt token to llama batch";
            return res;
        }

        llama_pos pos = static_cast<llama_pos>(i);

        if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
            llama_batch_ext_free(batch);
            res.success = false;
            res.error_message = "Failed to set prompt token position";
            return res;
        }

        if (i == n_prompt - 1 &&
            !llama_batch_ext_set_output_logits(batch, idx, true)) {
            llama_batch_ext_free(batch);
            res.success = false;
            res.error_message = "Failed to request prompt output logits";
            return res;
        }
    }

    if (llama_process(impl_->ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        llama_batch_ext_free(batch);
        res.success = false;
        res.error_message = "llama_process failed on prompt";
        return res;
    }

    llama_batch_ext_clear(batch);

    std::mt19937_64 rng(params.seed);
    std::string generated;
    res.has_token_probs = true;

    if (!std::isfinite(params.top_p) ||
        params.top_p <= 0.0 || params.top_p > 1.0) {
        llama_batch_ext_free(batch);
        res.success = false;
        res.error_message = "Invalid top_p: expected a finite value in (0, 1]";
        return res;
    }

    for (int step = 0; step < params.max_tokens; ++step) {
        const float* logits = llama_get_logits_ith(impl_->ctx, -1);
        if (!logits) {
    res.success = false;
    res.error_message = "Failed to retrieve logits during generation";
    break;
     }

        double inv_temp = (params.temperature > 1e-4)
                              ? (1.0 / params.temperature)
                              : 1e4;

        float max_logit = *std::max_element(logits, logits + n_vocab);

        std::vector<std::pair<double, llama_token>> scored;
        scored.reserve(static_cast<size_t>(n_vocab));

        double sum_exp = 0.0;
double sum_exp_scaled_logit = 0.0;

for (int id = 0; id < n_vocab; ++id) {
    double scaled_logit =
        (static_cast<double>(logits[id]) -
         static_cast<double>(max_logit)) * inv_temp;

    double e = std::exp(scaled_logit);

    sum_exp += e;
    sum_exp_scaled_logit += e * scaled_logit;

    scored.emplace_back(e, static_cast<llama_token>(id));
}

if (!std::isfinite(sum_exp) || sum_exp <= 0.0) {
    res.success = false;
    res.error_message = "Invalid softmax normalization in native inference";
    break;
}

// Exact entropy across the complete vocabulary.
double full_entropy =
    std::log(sum_exp) - (sum_exp_scaled_logit / sum_exp);

if (!std::isfinite(full_entropy) || full_entropy < 0.0) {
    res.success = false;
    res.error_message = "Invalid full-vocabulary entropy";
    break;
}
        int top_k = std::min(impl_->config.top_k_probs, n_vocab);

        if (top_k <= 0) {
            res.success = false;
            res.error_message = "Invalid top_k_probs configuration";
            break;
        }

        // Sort the complete vocabulary for nucleus sampling.
        std::sort(
            scored.begin(), scored.end(),
            [](const auto& a, const auto& b) {
                return a.first > b.first;
            });

        // Find the smallest prefix whose probability mass reaches top_p.
        std::vector<double> sorted_probs;
        sorted_probs.reserve(scored.size());

        for (const auto& item : scored)
            sorted_probs.push_back(item.first / sum_exp);

        const auto nucleus_result =
            nucleus_size_from_sorted_probs(sorted_probs, params.top_p);

        if (!nucleus_result.has_value()) {
            res.success = false;
            res.error_message = "Failed to determine nucleus size";
            break;
        }

        const size_t nucleus_size = *nucleus_result;

        double nucleus_mass = 0.0;

        for (size_t i = 0; i < nucleus_size; ++i) {
            nucleus_mass += scored[i].first / sum_exp;
        }

        if (!std::isfinite(nucleus_mass) || nucleus_mass <= 0.0) {
            res.success = false;
            res.error_message = "Invalid nucleus probability mass";
            break;
        }

        TokenDistribution td;
        td.full_entropy = full_entropy;
        td.top_probs.reserve(static_cast<size_t>(top_k));

        // Keep top-k probabilities for uncertainty features only.
        for (int i = 0; i < top_k; ++i) {
            td.top_probs.push_back(
                scored[static_cast<size_t>(i)].first / sum_exp);
        }

        llama_token next_tok = scored[0].second;
        double chosen_p = scored[0].first / sum_exp;

        // Greedy decoding when temperature is zero; nucleus sampling otherwise.
        if (params.temperature > 1e-4) {
            std::uniform_real_distribution<double> u(0.0, nucleus_mass);
            const double r = u(rng);
            double acc = 0.0;

            for (size_t i = 0; i < nucleus_size; ++i) {
                const double probability = scored[i].first / sum_exp;
                acc += probability;

                if (r <= acc || i + 1 == nucleus_size) {
                    next_tok = scored[i].second;
                    chosen_p = probability;
                    break;
                }
            }
        }

        if (llama_vocab_is_eog(vocab, next_tok)) break;

        char piece[128];
        int n_chars = llama_token_to_piece(
            vocab, next_tok, piece, sizeof(piece), 0, true);

        if (n_chars > 0) {
            td.chosen_token.assign(piece, static_cast<size_t>(n_chars));
            generated.append(td.chosen_token);
        }

        td.chosen_prob = chosen_p;
        res.token_distributions.push_back(std::move(td));
        res.generated_tokens++;

        
        // Feed the generated token back to obtain the next-token logits.
        int32_t idx = llama_batch_ext_add_token(batch, 0, next_tok);

        if (idx < 0) {
    res.success = false;
    res.error_message = "Failed to add generated token to batch";
    break;
}
        llama_pos pos = static_cast<llama_pos>(n_prompt + step);

        if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
    res.success = false;
    res.error_message = "Failed to set generated token position";
    break;
}
        if (!llama_batch_ext_set_output_logits(batch, idx, true)) {
    res.success = false;
    res.error_message = "Failed to enable output logits";
    break;
}
        if (llama_process(impl_->ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
    res.success = false;
    res.error_message = "Native decode processing failed";
    break;
}

        llama_batch_ext_clear(batch);
    }

    llama_batch_ext_free(batch);

    res.text = generated;
    if (context_sample && context_sample->domain == "mathematics") {
        res.extracted_answer = extract_math_answer(generated);
    } else {
        res.extracted_answer = normalize_answer_text(generated);
    }

    auto t1 = std::chrono::steady_clock::now();
    res.latency_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (res.error_message.empty()) {
    res.success = true;
}

return res;    
}
#endif

std::unique_ptr<InferenceBackend> create_inference_backend(const InferenceConfig& config) {
    if (config.backend == "mock") {
        return std::make_unique<MockStochasticBackend>(config);
    }
    if (config.backend == "replay") {
        return std::make_unique<ReplayBackend>(config);
    }
    if (config.backend == "llama_cpp") {
#ifdef CIPHER_ENABLE_LLAMACPP
        return std::make_unique<LlamaCppBackend>(config);
#else
        throw std::runtime_error(
            "llama_cpp backend requested, but CIPHER was built without -DCIPHER_ENABLE_LLAMACPP=ON");
#endif
    }
    throw std::runtime_error("Unknown inference backend: " + config.backend);
}

} // namespace cipher
