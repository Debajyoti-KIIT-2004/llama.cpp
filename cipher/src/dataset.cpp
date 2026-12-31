#include "cipher/dataset.hpp"
#include "cipher/json.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace cipher {

namespace {

uint64_t fnv1a_update(uint64_t hash, std::string_view data) {
    constexpr uint64_t kPrime = 1099511628211ULL;
    for (unsigned char c : data) {
        hash ^= static_cast<uint64_t>(c);
        hash *= kPrime;
    }
    return hash;
}

} // namespace

std::vector<Sample> DatasetManager::load_jsonl(const std::string& path,
                                               DatasetValidationReport* report) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Unable to open dataset file: " + path);
    }

    DatasetValidationReport local_report;
    DatasetValidationReport* rep = report ? report : &local_report;

    std::vector<Sample> samples;
    std::unordered_set<std::string> seen_ids;
    std::string dataset_id = std::filesystem::path(path).stem().string();

    std::string line;
    size_t line_no = 0;
    while (std::getline(ifs, line)) {
        ++line_no;
        bool all_ws = std::all_of(line.begin(), line.end(), [](unsigned char c) { return std::isspace(c); });
        if (all_ws) continue;

        rep->total_lines++;
        Json obj;
        try {
            obj = Json::parse(line);
        } catch (const std::exception& e) {
            rep->invalid_json_lines++;
            rep->warnings.push_back(path + ":" + std::to_string(line_no) + " invalid JSON: " + e.what());
            continue;
        }

        if (!obj.is_object()) {
            rep->invalid_json_lines++;
            rep->warnings.push_back(path + ":" + std::to_string(line_no) + " record is not a JSON object");
            continue;
        }

        const std::vector<std::string> required = {"id", "domain", "question", "reference_answer"};
        bool missing = false;
        for (const auto& field : required) {
            if (!obj.contains(field) || !obj.at(field).is_string() || obj.at(field).as_string().empty()) {
                missing = true;
                rep->warnings.push_back(path + ":" + std::to_string(line_no) + " missing or empty field: " + field);
                break;
            }
        }
        if (missing) {
            rep->missing_field_records++;
            continue;
        }

        std::string id = obj.at("id").as_string();
        if (seen_ids.count(id) > 0) {
            rep->duplicate_id_records++;
            rep->warnings.push_back(path + ":" + std::to_string(line_no) + " duplicate sample id: " + id);
            continue;
        }
        seen_ids.insert(id);

        Sample s;
        s.id = std::move(id);
        s.base_id = obj.value_or<std::string>("base_id", s.id);
        s.domain = obj.at("domain").as_string();
        s.question = obj.at("question").as_string();
        s.reference_answer = obj.at("reference_answer").as_string();
        s.split = obj.value_or<std::string>("split", "");
        s.shift_type = obj.value_or<std::string>("shift_type", "in_distribution");
        s.dataset_id = obj.value_or<std::string>("dataset_id", dataset_id);

        samples.push_back(std::move(s));
        rep->valid_records++;
    }

    return samples;
}

std::vector<Sample> DatasetManager::load_multiple(const std::vector<std::string>& paths,
                                                  DatasetValidationReport* report) {
    std::vector<Sample> all;
    std::unordered_set<std::string> global_ids;

    for (const auto& path : paths) {
        auto subset = load_jsonl(path, report);
        for (auto& s : subset) {
            if (global_ids.count(s.id) > 0) {
                if (report) {
                    report->duplicate_id_records++;
                    report->warnings.push_back("Cross-file duplicate sample id skipped: " + s.id);
                }
                continue;
            }
            global_ids.insert(s.id);
            all.push_back(std::move(s));
        }
    }
    return all;
}

DatasetSplits DatasetManager::create_splits(const std::vector<Sample>& samples,
                                            double calibration_ratio,
                                            double validation_ratio,
                                            uint64_t seed) {
    if (calibration_ratio <= 0.0 || validation_ratio < 0.0 ||
        calibration_ratio + validation_ratio >= 1.0) {
        throw std::invalid_argument("Invalid split ratios: calibration + validation must be in (0, 1)");
    }

    // Group samples by base_id so paraphrases/shifted variants never leak across calibration and test
    std::map<std::string, std::vector<Sample>> groups;
    for (const auto& s : samples) {
        std::string key = s.base_id.empty() ? s.id : s.base_id;
        groups[key].push_back(s);
    }

    std::vector<std::string> group_keys;
    group_keys.reserve(groups.size());
    for (const auto& [k, _] : groups) {
        group_keys.push_back(k);
    }

    std::mt19937_64 rng(seed);
    std::shuffle(group_keys.begin(), group_keys.end(), rng);

    size_t n_groups = group_keys.size();
    size_t n_cal = static_cast<size_t>(std::round(calibration_ratio * static_cast<double>(n_groups)));
    size_t n_val = static_cast<size_t>(std::round(validation_ratio * static_cast<double>(n_groups)));
    if (n_cal == 0 && n_groups >= 3) n_cal = 1;
    if (n_cal + n_val >= n_groups && n_groups >= 2) {
        n_val = (n_groups > n_cal + 1) ? (n_groups - n_cal - 1) : 0;
    }

    DatasetSplits splits;
    for (size_t i = 0; i < n_groups; ++i) {
        const auto& grp = groups[group_keys[i]];
        if (i < n_cal) {
            for (auto s : grp) {
                s.split = "calibration";
                splits.calibration.push_back(std::move(s));
            }
        } else if (i < n_cal + n_val) {
            for (auto s : grp) {
                s.split = "validation";
                splits.validation.push_back(std::move(s));
            }
        } else {
            for (auto s : grp) {
                s.split = "test";
                splits.test.push_back(std::move(s));
            }
        }
    }

    return splits;
}
DatasetSplits DatasetManager::create_explicit_splits(
    const std::vector<Sample>& samples) {

    DatasetSplits splits;

    for (const auto& sample : samples) {
        if (sample.id.empty() || sample.base_id.empty()) {
            throw std::invalid_argument(
                "Explicit split requires non-empty id and base_id");
        }

        if (sample.split == "calibration") {
            splits.calibration.push_back(sample);
        } else if (sample.split == "validation") {
            splits.validation.push_back(sample);
        } else if (sample.split == "test") {
            splits.test.push_back(sample);
        } else {
            throw std::invalid_argument(
                "Invalid or missing explicit split label for sample: " +
                sample.id);
        }
    }

    if (splits.calibration.empty() ||
        splits.validation.empty() ||
        splits.test.empty()) {
        throw std::invalid_argument(
            "Explicit splits must contain calibration, validation, and test samples");
    }

    if (!verify_no_leakage(splits)) {
        throw std::invalid_argument(
            "Explicit dataset splits contain ID or base_id leakage");
    }

    return splits;
}

std::string DatasetManager::compute_dataset_hash(const std::vector<Sample>& samples) {
    uint64_t hash = 14695981039346656037ULL;
    for (const auto& s : samples) {
        hash = fnv1a_update(hash, s.id);
        hash = fnv1a_update(hash, "|");
        hash = fnv1a_update(hash, s.base_id);
        hash = fnv1a_update(hash, "|");
        hash = fnv1a_update(hash, s.question);
        hash = fnv1a_update(hash, "|");
        hash = fnv1a_update(hash, s.reference_answer);
        hash = fnv1a_update(hash, "|");
        hash = fnv1a_update(hash, s.shift_type);
        hash = fnv1a_update(hash, "\n");
    }
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << hash;
    return oss.str();
}

bool DatasetManager::verify_no_leakage(const DatasetSplits& splits) {
    auto has_overlap = [](
        const std::vector<Sample>& a,
        const std::vector<Sample>& b) {

        std::unordered_set<std::string> ids;
        std::unordered_set<std::string> base_ids;

        for (const auto& s : a) {
            ids.insert(s.id);
            base_ids.insert(s.base_id.empty() ? s.id : s.base_id);
        }

        for (const auto& s : b) {
            const std::string base_id =
                s.base_id.empty() ? s.id : s.base_id;

            if (ids.count(s.id) > 0 ||
                base_ids.count(base_id) > 0) {
                return true;
            }
        }

        return false;
    };

    return !has_overlap(splits.calibration, splits.validation) &&
           !has_overlap(splits.calibration, splits.test) &&
           !has_overlap(splits.validation, splits.test);
}

} // namespace cipher
