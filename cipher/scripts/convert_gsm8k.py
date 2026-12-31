import hashlib
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data/authentic/gsm8k/source"
OUTPUT = ROOT / "data/authentic/gsm8k/gsm8k_cipher.jsonl"
MANIFEST = ROOT / "data/authentic/gsm8k/manifest.json"

SEED = 42
CALIBRATION_RATIO = 0.80

EXPECTED = {
    "gsm8k_train.parquet": 7473,
    "gsm8k_test.parquet": 1319,
}

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def extract_final_answer(answer):
    matches = re.findall(
        r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)",
        answer
    )
    if not matches:
        raise ValueError(f"Could not extract final answer: {answer[-100:]}")
    return matches[-1].replace(",", "")

def load_records(filename, prefix, split):
    path = SOURCE / filename
    table = pq.read_table(path)
    records = table.to_pylist()

    if len(records) != EXPECTED[filename]:
        raise ValueError(
            f"{filename}: expected {EXPECTED[filename]} rows, "
            f"found {len(records)}"
        )

    output = []

    for index, row in enumerate(records):
        question = row["question"].strip()
        answer = extract_final_answer(row["answer"])

        output.append({
            "id": f"{prefix}_{index:05d}",
            "base_id": f"{prefix}_{index:05d}",
            "domain": "mathematics",
            "question": question,
            "reference_answer": answer,
            "split": split,
            "shift_type": "in_distribution",
            "dataset_id": "gsm8k_official"
        })

    return output

def main():
    train = load_records(
        "gsm8k_train.parquet", "gsm8k_train", "train"
    )
    test = load_records(
        "gsm8k_test.parquet", "gsm8k_test", "test"
    )

    rng = random.Random(SEED)
    indices = list(range(len(train)))
    rng.shuffle(indices)

    calibration_count = int(len(train) * CALIBRATION_RATIO)
    calibration_indices = set(indices[:calibration_count])

    for index, record in enumerate(train):
        record["split"] = (
            "calibration"
            if index in calibration_indices
            else "validation"
        )

    all_records = train + test

    if len({r["id"] for r in all_records}) != len(all_records):
        raise ValueError("Duplicate IDs detected")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    counts = {
        split: sum(r["split"] == split for r in all_records)
        for split in ("calibration", "validation", "test")
    }

    manifest = {
        "dataset": "GSM8K",
        "source": "openai/gsm8k",
        "seed": SEED,
        "calibration_ratio": CALIBRATION_RATIO,
        "source_sha256": {
            name: sha256(SOURCE / name)
            for name in EXPECTED
        },
        "source_rows": {
            "train": len(train),
            "test": len(test)
        },
        "output_records": len(all_records),
        "split_counts": counts,
        "answer_extraction": "Numeric value following ####",
        "output_file": str(OUTPUT.relative_to(ROOT))
    }

    MANIFEST.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8"
    )

    print("GSM8K conversion successful")
    print(f"Total records: {len(all_records)}")
    for split, count in counts.items():
        print(f"{split}: {count}")
    print(f"Output: {OUTPUT}")
    print(f"Manifest: {MANIFEST}")

if __name__ == "__main__":
    main()
