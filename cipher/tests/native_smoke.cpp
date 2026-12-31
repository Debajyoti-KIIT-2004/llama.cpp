#include "cipher/inference.hpp"

#include <cmath>
#include <iostream>
#include <numeric>

int main() {
    cipher::InferenceConfig config;
    config.backend = "llama_cpp";
    config.model_path =
        "/home/kiit/llama.cpp/models/qwen2.5-1.5b-instruct-q4_k_m.gguf";
    config.model_id = "Qwen2.5-1.5B-Instruct";
    config.quantization = "Q4_K_M";
    config.context_length = 2048;
    config.max_tokens = 12;
    config.n_threads = 4;
    config.temperature = 0.7;
    config.top_p = 0.95;
    config.seed = 42;
    config.deterministic = true;
    config.top_k_probs = 32;

    try {
        auto backend = cipher::create_inference_backend(config);

        cipher::GenerationParams params;
        params.temperature = 0.7;
        params.top_p = 0.95;
        params.max_tokens = 12;
        params.seed = 42;

        const std::string prompt =
             "What is 19 multiplied by 5? Answer with only the number.";
        auto result = backend->generate(prompt, params);

        std::cout << "\n--- CIPHER Native Smoke Test ---\n";
        std::cout << "Backend: " << backend->metadata().backend_name << '\n';
        std::cout << "Success: " << std::boolalpha << result.success << '\n';
        std::cout << "Error: " << result.error_message << '\n';
        std::cout << "Answer: " << result.text << '\n';
        std::cout << "Prompt tokens: " << result.prompt_tokens << '\n';
        std::cout << "Generated tokens: " << result.generated_tokens << '\n';
        std::cout << "Latency (ms): " << result.latency_ms << '\n';
        std::cout << "Token distributions: "
                  << result.token_distributions.size() << '\n';

        std::size_t valid_entropy = 0;
        double entropy_sum = 0.0;

        for (const auto& td : result.token_distributions) {
            if (td.full_entropy.has_value() &&
                std::isfinite(*td.full_entropy) &&
                *td.full_entropy >= 0.0) {
                ++valid_entropy;
                entropy_sum += *td.full_entropy;
            }
        }

        std::cout << "Valid full-entropy values: "
                  << valid_entropy << '\n';

        if (valid_entropy > 0) {
            std::cout << "Mean full-vocabulary entropy: "
                      << entropy_sum / valid_entropy << '\n';
        }

        return result.success && valid_entropy > 0 ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << "Smoke test exception: " << e.what() << '\n';
        return 1;
    }
}
