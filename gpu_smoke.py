"""SMOKE TEST only: two examples, two routers, both FP16 models resident on CUDA:0."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from time import perf_counter

from model_api import MODEL_IDS, GENERATION_SETTINGS, load_model, generate_answer, format_question
from model_api import NOTEBOOK_PATH, NOTEBOOK_SHA256
from routing import RandomRouter, PromptLengthRouter, RoutedPipeline, word_count

SMOKE_QUESTIONS = [
    {"id": "gpu_smoke_short", "question": "What is 2 + 3?",
     "choices": ["4", "5", "6", "7"], "correct_answer": "B"},
    {"id": "gpu_smoke_long", "question": (
        "This is background context for a simple multiple choice smoke test. " * 12
        + "Ignore that background. Which planet is known as the Red Planet?"),
     "choices": ["Earth", "Venus", "Jupiter", "Mars"], "correct_answer": "D"},
]
SMOKE_THRESHOLD = 40  # Fixture separation only; NOT a validation-selected threshold.


def validate_dependencies():
    """Fail before weight downloads if the text-model stack cannot import."""
    import accelerate
    import safetensors
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, Qwen2ForCausalLM
    from packaging.version import Version
    return {"accelerate": accelerate.__version__, "safetensors": safetensors.__version__}


def memory_snapshot(torch):
    """Process allocator values; free/total are device-wide. All values are bytes."""
    free, total = torch.cuda.mem_get_info(0)
    return {"allocated_bytes": torch.cuda.memory_allocated(0),
            "reserved_bytes": torch.cuda.memory_reserved(0),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "device_free_bytes": free, "device_total_bytes": total}


def run_smoke(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = {"label": "SMOKE TEST", "status": "running", "stage": "preflight",
              "formal_benchmark": False, "model_ids": MODEL_IDS,
              "model_source": NOTEBOOK_PATH.name, "model_source_sha256": NOTEBOOK_SHA256,
              "generation_settings": GENERATION_SETTINGS, "dtype": "float16",
              "batch_size": 1, "warmup_requests": 0, "repetitions": 1,
              "threshold": SMOKE_THRESHOLD, "threshold_scope": "smoke fixture only",
              "random_seed": 42, "small_probability": 0.5,
              "environment": {"platform": platform.platform(), "python": platform.python_version()},
              "memory": {}, "load_counts": {"small": 0, "large": 0},
              "generation_counts": {"small": 0, "large": 0}, "requests": [],
              "timing_scope": "E2E includes formatting, features, routing, tokenization, generation, decoding, CUDA sync, parsing; excludes loading and log writing",
              "generation_latency_scope": "whole existing generate_answer plus CUDA synchronization; includes chat formatting, tokenization and decoding"}
    manifest = output / "smoke_report.json"
    def save():
        manifest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    save()
    torch = None
    try:
        for package in ("torch", "transformers", "accelerate"):
            try:
                report["environment"][package] = version(package)
            except PackageNotFoundError:
                report["environment"][package] = "not installed"
        import torch
        report["environment"].update(pytorch=str(torch.__version__), cuda=torch.version.cuda,
                                      cuda_available=torch.cuda.is_available())
        if not torch.cuda.is_available():
            raise RuntimeError("BLOCKED BY: no CUDA GPU available; no models loaded or generated")
        report["environment"].update(gpu=torch.cuda.get_device_name(0),
                                      total_vram_bytes=torch.cuda.get_device_properties(0).total_memory)
        report["environment"].update(validate_dependencies())
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
        report["memory"]["before_loading"] = memory_snapshot(torch)
        models = {}
        for key in ("small", "large"):
            report["stage"] = "load_" + key
            save()
            torch.cuda.synchronize(0)
            start = perf_counter()
            report["load_counts"][key] += 1
            tokenizer, model = load_model(key)  # Chenyan's existing function, once.
            models[key] = (tokenizer, model)
            torch.cuda.synchronize(0)
            snapshot = memory_snapshot(torch)
            snapshot["loading_ms"] = (perf_counter() - start) * 1000
            previous = report["memory"]["before_loading" if key == "small" else "after_small"]
            snapshot["incremental_allocated_bytes"] = snapshot["allocated_bytes"] - previous["allocated_bytes"]
            report["memory"]["after_" + key] = snapshot
            if not all(p.device.type == "cuda" and p.device.index == 0 and p.dtype == torch.float16
                       for p in model.parameters()):
                raise RuntimeError("Model parameters must all remain FP16 on CUDA:0")
            save()
        report["memory"]["both_resident"] = memory_snapshot(torch)
        report["model_revisions"] = {k: getattr(m.config, "_commit_hash", None) for k, (t, m) in models.items()}
        report["stage"] = "requests"
        save()
        def generate(key, item):
            report["generation_counts"][key] += 1
            return generate_answer(item, *models[key])
        generators = {key: (lambda item, key=key: generate(key, item)) for key in models}
        class CountedRouter:
            def __init__(self, router):
                self.router = router
                self.calls = 0
            def route(self, prompt):
                self.calls += 1
                return self.router.route(prompt)
        routers = {"random": RandomRouter(0.5, seed=42),
                   "length": PromptLengthRouter(SMOKE_THRESHOLD)}
        # Seed 42's first two draws select large then small, without extra route calls.
        with (output / "requests.jsonl").open("w") as log:
            for name, router in routers.items():
                counted = CountedRouter(router)
                pipeline = RoutedPipeline(counted, generators, format_question,
                                          synchronize=lambda key: torch.cuda.synchronize(models[key][1].device))
                for item in SMOKE_QUESTIONS:
                    before = dict(report["generation_counts"])
                    route_before = counted.calls
                    record = pipeline.run(item)
                    delta = {k: report["generation_counts"][k] - before[k] for k in before}
                    record.update(label="SMOKE TEST", router=name, generation_call_delta=delta,
                                  route_calls=counted.calls - route_before)
                    report["requests"].append(record)
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log.flush()
                    save()
                    if record["route_calls"] != 1 or sum(delta.values()) != 1 or delta[record["selected_model"]] != 1:
                        raise RuntimeError("Single routing/model-call invariant failed")
                    if record["parsed_answer"] not in {"A", "B", "C", "D"}:
                        raise RuntimeError("Output could not be parsed; inspect raw_output")
                    if name == "length":
                        expected = "small" if item["id"] == "gpu_smoke_short" else "large"
                        if record["selected_model"] != expected:
                            raise RuntimeError("Length fixture did not select expected model")
                selected = {r["selected_model"] for r in report["requests"] if r["router"] == name}
                if selected != {"small", "large"}:
                    raise RuntimeError("Both branches must be exercised for each router")
        report["memory"]["after_requests"] = memory_snapshot(torch)
        report.update(status="passed", stage="completed",
                      checks={"loaded_once_each": report["load_counts"] == {"small": 1, "large": 1},
                              "both_resident_fp16_cuda": True, "single_model_per_request": True,
                              "both_routers_exercised_both_models": True, "cuda_synchronized": True})
    except Exception as error:
        report.update(status="blocked" if report["stage"] == "preflight" else "failed",
                      error=f"{type(error).__name__}: {error}")
        if torch is not None and torch.cuda.is_available():
            report["oom"] = isinstance(error, torch.cuda.OutOfMemoryError)
            try:
                report["memory"]["at_failure"] = memory_snapshot(torch)
            except Exception as snapshot_error:
                report["memory_snapshot_error"] = str(snapshot_error)
        # Stop here. No quantization, offload, retry or unload/reload fallback.
    finally:
        save()
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True, help="New local output directory")
    args = cli.parse_args()
    report = run_smoke(args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
