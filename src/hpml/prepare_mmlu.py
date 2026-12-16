"""Create reproducible, subject-balanced project splits from CAIS MMLU."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from . import PROJECT_ROOT
import random

from datasets import load_dataset


DATASET_ID = "cais/mmlu"
REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
SEED = 42
OUTPUT_DIR = PROJECT_ROOT / "data"


def question_key(row):
    """Identify the same question even if whitespace or case differs."""
    question = " ".join(row["question"].split()).casefold()
    choices = tuple(
        " ".join(choice.split()).casefold()
        for choice in row["choices"]
    )
    return question, choices


def load_rows(source_split):
    dataset = load_dataset(
        DATASET_ID, "all", split=source_split, revision=REVISION
    )
    rows = []

    for index, item in enumerate(dataset):
        if len(item["choices"]) != 4 or item["answer"] not in range(4):
            raise ValueError(f"Invalid MMLU row: {source_split}/{index}")

        rows.append({
            "id": f"mmlu_{source_split}_{index:05d}",
            "question": item["question"],
            "choices": item["choices"],
            "correct_answer": "ABCD"[item["answer"]],
            "subject": item["subject"],
            "source_split": source_split,
            "source_index": index,
        })

    return rows


def unique_rows(rows, blocked_keys=()):
    """Drop duplicate questions and questions with conflicting answers."""
    blocked_keys = set(blocked_keys)
    by_key = {}
    ambiguous = set()

    for row in rows:
        key = question_key(row)
        if key in blocked_keys:
            continue

        previous = by_key.get(key)
        if previous is None:
            by_key[key] = row
        elif previous["correct_answer"] != row["correct_answer"]:
            ambiguous.add(key)

    unique = [
        row for key, row in by_key.items()
        if key not in ambiguous
    ]
    return unique, len(ambiguous)


def balanced_sample(rows, count, rng):
    """Take turns sampling from subjects with questions remaining."""
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["subject"]].append(row)

    subjects = sorted(buckets)
    rng.shuffle(subjects)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected = []
    while len(selected) < count:
        made_progress = False

        for subject in subjects:
            if len(selected) == count:
                break
            if buckets[subject]:
                selected.append(buckets[subject].pop())
                made_progress = True

        if not made_progress:
            raise ValueError(f"Only {len(selected)} eligible rows; need {count}")

    return selected


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return sha256(path.read_bytes()).hexdigest()


def main():
    rng = random.Random(SEED)

    raw_pool = load_rows("dev") + load_rows("validation")
    source_pool_keys = {question_key(row) for row in raw_pool}
    pool, pool_ambiguous = unique_rows(raw_pool)

    raw_test = load_rows("test")
    eligible_test, test_ambiguous = unique_rows(
        raw_test, blocked_keys=source_pool_keys
    )

    selected_pool = balanced_sample(pool, 700, rng)
    train = balanced_sample(selected_pool, 500, rng)
    train_keys = {question_key(row) for row in train}
    validation = [
        row for row in selected_pool
        if question_key(row) not in train_keys
    ]
    test = balanced_sample(eligible_test, 500, rng)

    splits = {
        "train": train,
        "validation": validation,
        "test": test,
    }
    expected = {"train": 500, "validation": 200, "test": 500}

    all_keys = set()
    for name, rows in splits.items():
        keys = {question_key(row) for row in rows}
        if len(rows) != expected[name] or len(keys) != len(rows):
            raise ValueError(f"{name}: wrong size or duplicate questions")
        if all_keys & keys:
            raise ValueError(f"{name}: overlaps another project split")
        all_keys.update(keys)

    OUTPUT_DIR.mkdir(exist_ok=True)
    manifest = {
        "dataset": DATASET_ID,
        "config": "all",
        "revision": REVISION,
        "seed": SEED,
        "source_for_train_validation": ["dev", "validation"],
        "source_for_test": "test",
        "source_pool_unique": len(pool),
        "eligible_test_unique": len(eligible_test),
        "ambiguous_keys_removed": {
            "train_validation_pool": pool_ambiguous,
            "test_pool": test_ambiguous,
        },
        "splits": {},
    }

    for name, rows in splits.items():
        filename = f"mmlu_{name}.json"
        digest = write_json(OUTPUT_DIR / filename, rows)
        counts = dict(sorted(Counter(row["subject"] for row in rows).items()))
        manifest["splits"][name] = {
            "file": filename,
            "count": len(rows),
            "subjects": counts,
            "sha256": digest,
        }
        print(
            f"{name}: {len(rows)} questions, "
            f"{len(counts)} subjects, "
            f"{min(counts.values())}–{max(counts.values())} per subject"
        )

    write_json(OUTPUT_DIR / "mmlu_manifest.json", manifest)
    print(f"Saved four files in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()