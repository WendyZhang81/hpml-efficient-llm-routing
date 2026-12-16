"""TRAIN-only small-model correctness labels; no validation/test inference."""
import argparse
import hashlib
import json
from pathlib import Path
from . import PROJECT_ROOT

import model_api
from evaluation import evaluate_accuracy

DATA_DIR = PROJECT_ROOT / "data"


def load_train():
    """Read only the manifest's train entry and verify the committed train bytes."""
    manifest = json.loads((DATA_DIR / "mmlu_manifest.json").read_text())
    entry = manifest["splits"]["train"]
    if entry["file"] != "mmlu_train.json":
        raise ValueError("Only the official mmlu_train.json is accepted")
    raw = (DATA_DIR / "mmlu_train.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError("Train split hash mismatch")
    questions = json.loads(raw)
    if not questions or len(questions) != entry["count"]:
        raise ValueError("Train split count mismatch")
    ids = [q["id"] for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate training question IDs")
    metadata = {"split": "train", "split_file": entry["file"], "split_sha256": digest,
                "dataset": manifest["dataset"], "dataset_revision": manifest["revision"],
                "split_seed": manifest["seed"], "question_count": len(questions),
                "small_model_id": model_api.MODEL_IDS["small"],
                "generation_settings": dict(model_api.GENERATION_SETTINGS),
                "model_source_sha256": model_api.NOTEBOOK_SHA256}
    return questions, metadata


def generate_training_labels(generate):
    """Inject the existing small generator (or a CPU fake); split is not configurable."""
    questions, metadata = load_train()
    predictions = []
    token_counts = {}
    for item in questions:
        response = generate(item)
        predictions.append({"question_id": item["id"], "raw_output": response["raw_answer"]})
        token_counts[item["id"]] = {k: response[k] for k in ("input_tokens", "output_tokens") if k in response}
    # The shared evaluator invokes the canonical parser and derives correctness.
    scored = evaluate_accuracy(questions, predictions)
    by_id = {r["question_id"]: r for r in scored["records"]}
    records = []
    for item in questions:
        row = by_id[item["id"]]
        records.append({"question_id": item["id"], "subject": item["subject"],
                        "router_text": model_api.format_question(item),
                        "raw_output": row["raw_answer"], "small_prediction": row["parsed_answer"],
                        "reference_answer": row["correct_answer"], "small_correct": int(row["correct"]),
                        **token_counts[item["id"]]})
    return {"metadata": metadata, "records": records}


def validate_training_labels(payload):
    """Reject non-train rows, mixed splits, altered features/references and stale hashes."""
    questions, expected = load_train()
    metadata = payload["metadata"]
    if any(metadata.get(k) != value for k, value in expected.items()):
        raise ValueError("Label metadata must match the official TRAIN split and model configuration")
    records = payload["records"]
    # Evaluator rejects missing, extra, duplicate IDs and reference mismatches.
    predictions = [{"question_id": r["question_id"], "raw_output": r["raw_output"],
                    "reference_answer": r["reference_answer"]} for r in records]
    scored = evaluate_accuracy(questions, predictions)
    checked = {r["question_id"]: r for r in scored["records"]}
    by_id = {r["question_id"]: r for r in records}
    ordered = []
    for item in questions:
        record = by_id[item["id"]]
        row = checked[item["id"]]
        if (record["router_text"] != model_api.format_question(item)
                or record["subject"] != item["subject"]
                or record["small_prediction"] != row["parsed_answer"]
                or type(record["small_correct"]) is not int
                or record["small_correct"] != int(row["correct"])):
            raise ValueError("Label/features do not match authoritative train data and shared parsing")
        ordered.append(record)
    return ordered, expected


def save_labels(payload, path):
    """JSON envelope, or JSONL records plus a .metadata.json sidecar; never overwrite."""
    validate_training_labels(payload)
    path = Path(path)
    if path.suffix not in {".json", ".jsonl"}:
        raise ValueError("Labels require .json or .jsonl")
    sidecar = path.with_suffix(path.suffix + ".metadata.json")
    if path.exists() or (path.suffix == ".jsonl" and sidecar.exists()):
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".json":
        with path.open("x", encoding="utf-8") as out:
            json.dump(payload, out, indent=2, ensure_ascii=False)
    else:
        with path.open("x", encoding="utf-8") as out:
            for row in payload["records"]:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        with sidecar.open("x", encoding="utf-8") as out:
            json.dump(payload["metadata"], out, indent=2)


def load_labels(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        payload = {"metadata": json.loads(path.with_suffix(path.suffix + ".metadata.json").read_text()),
                   "records": [json.loads(line) for line in path.read_text().splitlines() if line.strip()]}
    elif path.suffix == ".json":
        payload = json.loads(path.read_text())
    else:
        raise ValueError("Labels require .json or .jsonl")
    validate_training_labels(payload)
    return payload


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    # Verify the train file and destination before any CUDA/model work.
    load_train()
    if args.output.suffix not in {".json", ".jsonl"}:
        cli.error("--output must end with .json or .jsonl")
    if args.output.exists() or args.output.with_suffix(args.output.suffix + ".metadata.json").exists():
        cli.error("Use a new output path")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for real TRAIN label generation")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    tokenizer, model = model_api.load_model("small")  # Once, outside the request loop.
    payload = generate_training_labels(lambda item: model_api.generate_answer(item, tokenizer, model))
    payload["metadata"].update(generation_seed=args.seed,
                               small_model_revision=getattr(model.config, "_commit_hash", None),
                               dtype=str(model.dtype), batch_size=1)
    save_labels(payload, args.output)
    print(f"Saved {len(payload['records'])} TRAIN labels to {args.output}")


if __name__ == "__main__":
    main()
