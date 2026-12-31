#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace cipher {

struct Sample {
    std::string id;
    std::string base_id;        // Underlying question identity for paraphrase leakage prevention (FR-08)
    std::string domain;         // e.g., "mathematics", "truthfulness", "code"
    std::string question;
    std::string reference_answer;
    std::string split;          // "train", "calibration", "validation", "test", or ""
    std::string shift_type;     // "in_distribution", "paraphrased", "complex", "cross_domain"
    std::string dataset_id;
};

struct DatasetValidationReport {
    size_t total_lines = 0;
    size_t valid_records = 0;
    size_t invalid_json_lines = 0;
    size_t missing_field_records = 0;
    size_t duplicate_id_records = 0;
    std::vector<std::string> warnings;
};

struct DatasetSplits {
    std::vector<Sample> calibration;
    std::vector<Sample> validation;
    std::vector<Sample> test;
};

class DatasetManager {
public:
    static std::vector<Sample> load_jsonl(const std::string& path,
                                          DatasetValidationReport* report = nullptr);

    static std::vector<Sample> load_multiple(const std::vector<std::string>& paths,
                                             DatasetValidationReport* report = nullptr);

    // Deterministic, group-aware split by base_id to prevent paraphrase leakage (FR-08)
    static DatasetSplits create_splits(const std::vector<Sample>& samples,
                                       double calibration_ratio,
                                       double validation_ratio,
                                       uint64_t seed);
//static DatasetSplits create_explicit_splits(const std::vector<Sample>& samples);
    // Use pre-assigned calibration, validation, and test partitions.
    static DatasetSplits create_explicit_splits(
        const std::vector<Sample>& samples);
  // Deterministic content hash (FNV-1a 64-bit hex) for reproducibility tracking (FR-10)
    static std::string compute_dataset_hash(const std::vector<Sample>& samples);

    // Verify zero ID and base_id overlap between calibration/validation and test sets
    static bool verify_no_leakage(const DatasetSplits& splits);
};

} // namespace cipher
