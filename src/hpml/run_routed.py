"""CUDA runner reusing Chenyan's unchanged model functions."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from model_api import (MODEL_IDS, GENERATION_SETTINGS, SYSTEM_PROMPT,
                               TEST_QUESTIONS, load_model, generate_answer,
                               format_question, check_environment)
from model_api import NOTEBOOK_PATH, NOTEBOOK_SHA256
from routing import RandomRouter, PromptLengthRouter, RoutedPipeline


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--router", choices=["random", "length", "learned"], required=True)
    cli.add_argument("--router-artifact", type=Path, help="Trained local LearnedRouter artifact")
    cli.add_argument("--small-probability", type=float, default=0.5)
    cli.add_argument("--threshold", type=float)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--questions", type=Path, help="JSON list in Chenyan's question schema")
    cli.add_argument("--output", type=Path, required=True, help="New run directory")
    args = cli.parse_args()
    if args.router == "length" and args.threshold is None:
        cli.error("--threshold is required for length routing")
    if args.router == "learned":
        if args.router_artifact is None:
            cli.error("--router-artifact is required for learned routing")
        if args.threshold is not None:
            cli.error("Learned threshold comes from its artifact; no override or sweep here")
        from learned_router import LearnedRouter
        router = LearnedRouter.load(args.router_artifact)
    else:
        router = (RandomRouter(args.small_probability, args.seed) if args.router == "random"
                  else PromptLengthRouter(args.threshold))
    questions = json.loads(args.questions.read_text()) if args.questions else TEST_QUESTIONS
    ids = set()
    for item in questions:
        format_question(item)
        if item["id"] in ids:
            raise ValueError("duplicate question ID")
        ids.add(item["id"])
        if item.get("correct_answer") not in {"A", "B", "C", "D"}:
            raise ValueError("correct_answer must be A-D")
    import torch
    args.output.mkdir(parents=True, exist_ok=False)
    environment = check_environment(args.output)
    if not environment["cuda_available"]:
        raise RuntimeError("CUDA GPU required; no model results were produced")
    models = {}
    loading_ms = {}
    for key in ("small", "large"):
        torch.cuda.synchronize(0)
        start = perf_counter()
        models[key] = load_model(key)
        torch.cuda.synchronize(0)
        loading_ms[key] = (perf_counter() - start) * 1000
    # Both models stay loaded. Loading is entirely outside the request loop.
    generators = {key: (lambda item, key=key: generate_answer(item, *models[key]))
                  for key in models}
    pipeline = RoutedPipeline(router, generators, format_question,
                              synchronize=lambda key: torch.cuda.synchronize(models[key][1].device))
    manifest = {
        "status": "running", "model_ids": MODEL_IDS,
        "model_source": NOTEBOOK_PATH.name, "model_source_sha256": NOTEBOOK_SHA256,
        "generation_settings": GENERATION_SETTINGS, "system_prompt": SYSTEM_PROMPT,
        "dtype": "float16", "batch_size": 1, "model_loading_ms": loading_ms,
        "router": args.router, "threshold": getattr(router, "threshold", args.threshold),
        "router_artifact": str(args.router_artifact) if args.router_artifact else None,
        "router_training_metadata": getattr(router, "training_metadata", None),
        "small_probability": args.small_probability, "seed": args.seed,
        "dataset": str(args.questions) if args.questions else "manual_smoke_test",
        "question_count": len(questions), "warmup_requests": 0, "repetitions": 1,
        "timing_scope": "generation includes chat formatting, tokenization, generation, decoding and CUDA synchronization",
        "environment": environment,
        "model_revisions": {k: getattr(m.config, "_commit_hash", None) for k, (t, m) in models.items()},
    }
    manifest_path = args.output / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    try:
        with (args.output / "requests.jsonl").open("w") as output:
            for item in questions:
                output.write(json.dumps(pipeline.run(item), ensure_ascii=False) + "\n")
                output.flush()
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    else:
        manifest["status"] = "completed"
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
