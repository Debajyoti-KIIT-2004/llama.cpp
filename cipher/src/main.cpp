#include "cipher/benchmark.hpp"
#include "cipher/config.hpp"
#include "cipher/dataset.hpp"
#include "cipher/inference.hpp"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

void print_usage() {
    std::cout << "CIPHER — Compute-Adaptive Uncertainty Estimation Framework (C++20)\n\n"
              << "Usage:\n"
              << "  cipher benchmark --config <config.json> [--output <dir>]\n"
              << "  cipher ablate    --config <config.json> [--output <dir>]\n"
              << "  cipher validate-dataset --input <dataset.jsonl>\n"
              << "  cipher --help\n";
}

void print_metrics_table(const std::vector<cipher::EvaluationMetrics>& rows) {
    std::cout << std::left
              << std::setw(26) << "Method"
              << std::setw(16) << "Condition"
              << std::right
              << std::setw(8) << "Acc"
              << std::setw(8) << "Cov"
              << std::setw(8) << "Risk"
              << std::setw(8) << "ECE"
              << std::setw(8) << "AUROC"
              << std::setw(8) << "AURC"
              << std::setw(8) << "Calls"
              << std::setw(9) << "Tokens"
              << "\n";
    std::cout << std::string(107, '-') << "\n";
    for (const auto& m : rows) {
        std::cout << std::left
                  << std::setw(26) << m.method_name
                  << std::setw(16) << m.condition_label
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(8) << m.accuracy
                  << std::setw(8) << m.coverage
                  << std::setw(8) << m.selective_risk
                  << std::setw(8) << m.ece
                  << std::setw(8) << m.auroc
                  << std::setw(8) << m.aurc
                  << std::setprecision(2)
                  << std::setw(8) << m.avg_inference_calls
                  << std::setprecision(1)
                  << std::setw(9) << m.avg_generated_tokens
                  << "\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];
    if (cmd == "--help" || cmd == "-h") {
        print_usage();
        return 0;
    }

    std::string config_path = "configs/default_experiment.json";
    std::string input_path;
    std::string output_override;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--config" || arg == "-c") && i + 1 < argc) {
            config_path = argv[++i];
        } else if ((arg == "--input" || arg == "-i") && i + 1 < argc) {
            input_path = argv[++i];
        } else if ((arg == "--output" || arg == "-o") && i + 1 < argc) {
            output_override = argv[++i];
        }
    }

    try {
        if (cmd == "validate-dataset") {
            if (input_path.empty()) {
                std::cerr << "Error: --input <dataset.jsonl> is required.\n";
                return 1;
            }
            cipher::DatasetValidationReport rep;
            auto samples = cipher::DatasetManager::load_jsonl(input_path, &rep);
            std::string hash = cipher::DatasetManager::compute_dataset_hash(samples);
            std::cout << "Dataset Validation Report: " << input_path << "\n"
                      << "  Total lines:    " << rep.total_lines << "\n"
                      << "  Valid records:  " << rep.valid_records << "\n"
                      << "  Invalid JSON:   " << rep.invalid_json_lines << "\n"
                      << "  Missing fields: " << rep.missing_field_records << "\n"
                      << "  Duplicate IDs:  " << rep.duplicate_id_records << "\n"
                      << "  Content hash:   " << hash << "\n";
            for (const auto& w : rep.warnings) {
                std::cout << "  [WARN] " << w << "\n";
            }
            return 0;
        }

        if (cmd == "benchmark" || cmd == "ablate") {
            cipher::ExperimentConfig cfg = cipher::ExperimentConfig::from_file(config_path);
            if (!output_override.empty()) cfg.output_dir = output_override;
            std::filesystem::create_directories(cfg.output_dir);

            cipher::DatasetValidationReport rep;
            auto samples = cipher::DatasetManager::load_multiple(cfg.dataset_paths, &rep);
            if (samples.empty()) {
                std::cerr << "Error: No valid samples loaded.\n";
                return 1;
            }
            std::string dhash = cipher::DatasetManager::compute_dataset_hash(samples);
            //auto splits = cipher::DatasetManager::create_splits(samples, cfg.calibration_ratio, cfg.validation_ratio, cfg.split_seed);
            cipher::DatasetSplits splits;

if (cfg.explicit_splits) {
    splits = cipher::DatasetManager::create_explicit_splits(samples);
} else {
    splits = cipher::DatasetManager::create_splits(
        samples, cfg.calibration_ratio, cfg.validation_ratio, cfg.split_seed);
}

            if (!cipher::DatasetManager::verify_no_leakage(splits)) {
                std::cerr << "Error: Split leakage detected.\n";
                return 1;
            }

            auto backend = cipher::create_inference_backend(cfg.inference);
            auto meta = backend->metadata();

            std::cout << "CIPHER Experiment: " << cfg.experiment_id << "\n"
                      << "  Backend:      " << meta.backend_name
                      << (meta.is_simulated ? " [SIMULATED — pipeline dry-run]" : " [REAL MODEL]") << "\n"
                      << "  Model:        " << meta.model_id << " (" << meta.quantization << ")\n"
                      << "  Dataset hash: " << dhash << "\n"
                      << "  Splits:       cal=" << splits.calibration.size()
                      << ", val=" << splits.validation.size()
                      << ", test=" << splits.test.size() << "\n\n";

            cipher::BenchmarkEngine engine(cfg);

            if (cmd == "benchmark") {
                auto res = engine.run_benchmark(splits, *backend, dhash);
                print_metrics_table(res.overall_metrics);
                std::cout << "\nDistribution-Shift Breakdown:\n";
                print_metrics_table(res.shifted_metrics);

                std::string csv_path = cfg.output_dir + "/benchmark_results.csv";
                std::string json_path = cfg.output_dir + "/benchmark_results.json";
                std::string log_path = cfg.output_dir + "/experiment_logs.jsonl";
                std::string cfg_snap = cfg.output_dir + "/experiment_config_snapshot.json";

                res.export_csv(csv_path);
                res.export_json(json_path);
                res.export_sample_logs_jsonl(log_path);
                cfg.save(cfg_snap);

                std::cout << "\nExported:\n"
                          << "  " << csv_path << "\n"
                          << "  " << json_path << "\n"
                          << "  " << log_path << "\n"
                          << "  " << cfg_snap << "\n";
                return 0;
            }

            if (cmd == "ablate") {
                auto ablations = engine.run_ablations(splits, *backend, dhash);
                std::vector<cipher::EvaluationMetrics> ov;
                cipher::Json arr = cipher::Json::array();
                for (const auto& a : ablations) {
                    ov.push_back(a.overall);
                    arr.push_back(a.to_json());
                }
                print_metrics_table(ov);

                std::string out_json = cfg.output_dir + "/ablation_results.json";
                std::ofstream ofs(out_json);
                ofs << arr.dump(2) << '\n';
                std::cout << "\nExported ablations: " << out_json << "\n";
                return 0;
            }
        }

        std::cerr << "Unknown command: " << cmd << "\n";
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << "\n";
        return 2;
    }
}
