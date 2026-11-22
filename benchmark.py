"""Measure inference speed and GPU memory for the HPML project."""
import argparse
import hashlib
import json
import platform
import random
import statistics
import subprocess
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from time import perf_counter

from model_api import (MODEL_IDS, GENERATION_SETTINGS, SYSTEM_PROMPT, TEST_QUESTIONS,
                       NOTEBOOK_SHA256, load_model, generate_answer, format_question)
from evaluation import build_prompt, parse_answer, evaluate_accuracy
from routing import RandomRouter, PromptLengthRouter


def make_router(args):
    if args.router == "random":
        return RandomRouter(args.small_probability, args.seed)
    if args.router == "length":
        return PromptLengthRouter(args.threshold)
    from learned_router import LearnedRouter
    return LearnedRouter.load(args.router_artifact)


def routed_generate(item, router, generators):
    prompt = build_prompt(item)
    decision = router.route(prompt)
    response = generators[decision.selected_model](item)
    return dict(response, selected_model=decision.selected_model,
                router_latency_ms=decision.router_latency_ms,
                router_score=decision.score, router_metadata=decision.metadata)


def percentile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (index - lower)


def summarize(records):
    if not records:
        raise ValueError("No measured requests")
    latencies = [r["e2e_ms"] for r in records]
    seconds = sum(latencies) / 1000
    total_tokens = sum(r["output_tokens"] for r in records)
    correct_count = sum(r["correct"] for r in records)
    invalid_count = sum(r["parsed_answer"] is None for r in records)

    return {
        "requests": len(records),
        "measured_seconds": seconds,
        "latency_mean_ms": statistics.mean(latencies),
        "latency_p50_ms": percentile(latencies, 0.5),
        "latency_p95_ms": percentile(latencies, 0.95),
        "requests_per_second": len(records) / seconds,
        "output_tokens_per_second": total_tokens / seconds,
        "provisional_accuracy": correct_count / len(records),
        "invalid_answers": invalid_count,
    }


def measure(item, generate, sync, parser=parse_answer, clock=perf_counter):
    sync()  # Wait for previous GPU work before timing this question.
    start = clock()
    response = generate(item)
    sync()
    parsed = parser(response["raw_answer"])
    elapsed = (clock() - start) * 1000
    record = {
        "question_id": item["id"],
        "e2e_ms": elapsed,
        "raw_output": response["raw_answer"],
        "parsed_answer": parsed,
        "reference_answer": item["correct_answer"],
        "correct": parsed == item["correct_answer"],
        "input_tokens": response["input_tokens"],
        "output_tokens": response["output_tokens"],
    }
    for key in ("selected_model", "router_latency_ms", "router_score", "router_metadata"):
        if key in response:
            record[key] = response[key]
    return record


def validate(questions):
    if not isinstance(questions, list) or not questions:
        raise ValueError("Expected nonempty JSON question list")
    ids = set()
    for item in questions:
        if not isinstance(item.get("id"), str) or not item["id"] or item["id"] in ids:
            raise ValueError("Question IDs must be unique nonempty strings")
        ids.add(item["id"])
        if item.get("correct_answer") not in {"A", "B", "C", "D"}:
            raise ValueError("correct_answer must be A-D")
        build_prompt(item)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def git_output(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=Path(__file__).parent,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", choices=["small", "large"])
    mode.add_argument("--router", choices=["random", "length", "learned"])
    cli.add_argument("--small-probability", type=float, default=0.5)
    cli.add_argument("--threshold", type=float)
    cli.add_argument("--router-artifact", type=Path)
    cli.add_argument("--residency", choices=["single", "both"], default="single")
    cli.add_argument("--questions", type=Path)
    cli.add_argument("--warmup", type=int, default=10)
    cli.add_argument("--repetitions", type=int, default=3)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--wandb-mode", choices=["disabled", "offline", "online"], default="disabled")
    cli.add_argument("--wandb-project", default="hpml-efficient-llm-routing")
    cli.add_argument("--wandb-entity")
    args = cli.parse_args()
    if args.router_artifact and args.router != "learned":
        cli.error("--router-artifact is only for learned routing")
    if args.router == "length" and args.threshold is None:
        cli.error("Length router requires --threshold")
    if args.router == "learned" and args.router_artifact is None:
        cli.error("Learned router requires --router-artifact")
    if args.router != "length" and args.threshold is not None:
        cli.error("--threshold is only for length; learned threshold comes from artifact")
    if args.router:
        args.residency = "both"
        router = make_router(args)
    if args.warmup < 1 or args.repetitions != 3:
        cli.error("Use at least one warm-up and exactly 3 repetitions")
    if args.questions:
        questions = json.loads(args.questions.read_text(encoding="utf-8"))
    else:
        questions = TEST_QUESTIONS
    # Manual smoke questions do not carry a subject field.
    if not args.questions:
        questions = [dict(item, subject="smoke") for item in questions]
    validate(questions)
    if build_prompt is not format_question:
        raise RuntimeError("Benchmark and model must use the same prompt builder")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "formal_benchmark": False,
                "evaluation_status": "shared evaluation integrated; development run",
                "protocol": "sirun-development-v1", "model": args.model,
                "model_ids": MODEL_IDS, "residency": args.residency,
                "dtype": "float16", "batch_size": 1, "seed": args.seed,
                "warmup_per_loaded_model": args.warmup, "repetitions": args.repetitions,
                "generation_settings": GENERATION_SETTINGS, "system_prompt": SYSTEM_PROMPT,
                "notebook_sha256": NOTEBOOK_SHA256,
                "dataset": str(args.questions) if args.questions else "manual_smoke",
                "dataset_sha256": hashlib.sha256(json.dumps(questions, sort_keys=True).encode()).hexdigest(),
                "question_count": len(questions), "git_commit": git_output("rev-parse", "HEAD"),
                "git_status": git_output("status", "--porcelain"),
                "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                  for name in ("benchmark.py", "model_api.py", "routing.py", "evaluation.py")},
                "hardware": {}, "software": {"python": platform.python_version(), "platform": platform.platform()},
                "wandb_mode": args.wandb_mode}
    manifest.update(router=args.router, small_probability=args.small_probability,
                    threshold=getattr(router, "threshold", args.threshold) if args.router else None,
                    router_rng="reset to seed before each measured pass; warm-up uses separate instance",
                    timing_scope="CPU wall time: prompt/features/routing when enabled, generation, trailing CUDA sync and parsing; loading/logging excluded")
    if args.router_artifact:
        manifest["router_artifact_sha256"] = hashlib.sha256(args.router_artifact.read_bytes()).hexdigest()
        manifest["router_training_metadata"] = router.training_metadata
    if args.router:
        manifest["source_sha256"]["learned_router.py" if args.router == "learned" else "routing.py"] = hashlib.sha256(
            Path(__file__).with_name("learned_router.py" if args.router == "learned" else "routing.py").read_bytes()).hexdigest()
    manifest_path = args.output / "manifest.json"
    write_json(manifest_path, manifest)
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required; no performance results produced")
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        manifest["hardware"] = {"gpu": torch.cuda.get_device_name(0),
                                "total_vram_bytes": torch.cuda.get_device_properties(0).total_memory}
        manifest["software"]["cuda"] = torch.version.cuda
        for package in ("torch", "transformers", "accelerate", "wandb"):
            try:
                manifest["software"][package] = version(package)
            except PackageNotFoundError:
                manifest["software"][package] = None
        models = {}
        manifest["loading_ms"] = {}
        manifest["model_revisions"] = {}
        def sync():
            torch.cuda.synchronize(0)

        if args.residency == "single":
            model_names = [args.model]
        else:
            model_names = ["small", "large"]

        for key in model_names:
            sync()
            start = perf_counter()
            models[key] = load_model(key)
            sync()
            manifest["loading_ms"][key] = (perf_counter() - start) * 1000
            model = models[key][1]
            if not all(p.dtype == torch.float16 and p.device.type == "cuda" and p.device.index == 0
                       for p in model.parameters()):
                raise RuntimeError("Expected all parameters FP16 on CUDA:0")
            manifest["model_revisions"][key] = getattr(model.config, "_commit_hash", None)
        # Warm-up requests are not included in the results.
        for key in models:
            for index in range(args.warmup):
                generate_answer(questions[index % len(questions)], *models[key])
        generators = {}
        for key in models:
            def call_model(item, key=key):
                return generate_answer(item, *models[key])
            generators[key] = call_model
        if args.router:
            # Prime feature extraction without consuming the measured router's RNG.
            warmup_router = make_router(args)
            for index in range(args.warmup):
                warmup_router.route(build_prompt(questions[index % len(questions)]))
        sync()
        write_json(manifest_path, manifest)
        repetitions = []
        def generate(item):
            if args.router:
                return routed_generate(item, router, generators)
            return generate_answer(item, *models[args.model])

        for repetition in range(1, args.repetitions + 1):
            if args.router:
                router = make_router(args)
            sync()
            torch.cuda.reset_peak_memory_stats(0)
            records = []
            for item in questions:
                record = measure(item, generate, sync)
                records.append(record)
            metrics = summarize(records)
            accuracy_report = evaluate_accuracy(questions, records)
            metrics["accuracy"] = accuracy_report["accuracy"]
            metrics["parse_rate"] = accuracy_report["parse_rate"]
            if args.router:
                metrics["small_fraction"] = sum(r["selected_model"] == "small" for r in records) / len(records)
                metrics["router_latency_mean_ms"] = statistics.mean(r["router_latency_ms"] for r in records)
            metrics.update(repetition=repetition,
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
            repetitions.append(metrics)
            write_json(args.output / f"evaluation_rep{repetition}.json", accuracy_report)
            # Save after each pass so file writing is outside the timing.
            with (args.output / f"requests_rep{repetition}.jsonl").open("w", encoding="utf-8") as file:
                for record in records:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
            write_json(args.output / "repetitions.json", repetitions)
        summary = {}
        for name in ("latency_mean_ms", "latency_p50_ms", "latency_p95_ms", "requests_per_second",
                     "output_tokens_per_second", "peak_allocated_bytes", "peak_reserved_bytes", "provisional_accuracy",
                     "accuracy", "parse_rate"):
            values = [r[name] for r in repetitions]
            summary[name + "_mean"] = statistics.mean(values)
            summary[name + "_std"] = statistics.stdev(values)
        summary["peak_allocated_bytes_max"] = max(r["peak_allocated_bytes"] for r in repetitions)
        if args.router:
            for name in ("small_fraction", "router_latency_mean_ms"):
                summary[name + "_mean"] = statistics.mean(r[name] for r in repetitions)
                summary[name + "_std"] = statistics.stdev(r[name] for r in repetitions)
        summary["peak_reserved_bytes_max"] = max(r["peak_reserved_bytes"] for r in repetitions)
        write_json(args.output / "summary.json", summary)
        manifest["status"] = "completed"
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(manifest_path, manifest)
    # Log to W&B after benchmarking to avoid affecting the measurements.
    if args.wandb_mode != "disabled":
        run = None
        try:
            import wandb
            run = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                             mode=args.wandb_mode, dir=str(args.output.resolve()),
                             name=args.output.name, config=manifest)
            for metrics in repetitions:
                run.log(metrics, step=metrics["repetition"])
            run.summary.update(summary)
            manifest["tracking_status"] = "logged"
        except Exception as error:
            manifest["tracking_status"] = "failed"
            manifest["tracking_error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            write_json(manifest_path, manifest)
            if run is not None:
                run.finish()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
