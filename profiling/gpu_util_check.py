"""Sample GPU utilization during inference and optionally log offline W&B runs."""
import argparse
import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path
import pandas as pd
import torch
import model_api as api
from learned_router import LearnedRouter


def poll_nvidia_smi(stop_event, samples, policy, interval=0.2):
    cmd = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,utilization.memory,memory.used",
        "--format=csv,noheader,nounits",
    ]
    t0 = time.perf_counter()
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
            gpu_u, mem_u, mem_mb = [float(x.strip()) for x in out.split(",")]
            samples.append({
                "policy": policy,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "gpu_util_pct": gpu_u,
                "mem_util_pct": mem_u,
                "mem_used_mb": mem_mb,
            })
        except Exception:
            pass
        stop_event.wait(interval)


def run_policy(policy, sample, models, router, args):
    out_dir = Path(args.output)
    run = None
    if args.wandb_mode != "disabled":
        import wandb
        tag = "baseline" if policy in ("small", "large") else "optimized"
        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            mode=args.wandb_mode,
            dir=str(out_dir.resolve()),
            name=f"gpu_util_{policy}",
            tags=[tag, "gpu-utilization", "t4-diagnostic"],
            config={"policy": policy, "questions": len(sample), "batch_size": 1, "dtype": "float16"},
            reinit=True,
        )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)
    samples = []
    stop_event = threading.Event()
    worker = threading.Thread(target=poll_nvidia_smi, args=(stop_event, samples, policy), daemon=True)
    worker.start()

    t_start = time.perf_counter()
    for item in sample:
        if policy == "learned":
            key = router.route(api.format_question(item)).selected_model
        else:
            key = policy
        api.generate_answer(item, *models[key])
    torch.cuda.synchronize()
    total_s = time.perf_counter() - t_start

    stop_event.set()
    worker.join(timeout=2.0)

    peak_alloc_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    gpu_vals = [s["gpu_util_pct"] for s in samples]
    mem_vals = [s["mem_util_pct"] for s in samples]
    summary = {
        "policy": policy,
        "questions": len(sample),
        "total_s": round(total_s, 3),
        "mean_latency_ms": round((total_s / len(sample)) * 1000, 3),
        "throughput_req_s": round(len(sample) / total_s, 3),
        "peak_allocated_gb": round(peak_alloc_gb, 3),
        "samples": len(samples),
        "gpu_util_mean_pct": round(sum(gpu_vals) / len(gpu_vals), 2) if gpu_vals else None,
        "gpu_util_max_pct": round(max(gpu_vals), 2) if gpu_vals else None,
        "mem_util_mean_pct": round(sum(mem_vals) / len(mem_vals), 2) if mem_vals else None,
    }

    if run is not None:
        run.log(summary)
        run.summary.update(summary)
        run.finish()

    return summary, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("runs/gpu_util_results"))
    parser.add_argument("--wandb-mode", choices=["disabled", "offline", "online"], default="offline")
    parser.add_argument("--wandb-project", default="hpml-efficient-llm-routing")
    parser.add_argument("--wandb-entity", default=None)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=False)
    assert hashlib.sha256(args.artifact.read_bytes()).hexdigest() == "857d36bdf7166a9d79ab4b93bcc1e23991eca15b82fa65732ddce3ea027b1864"
    router = LearnedRouter.load(args.artifact)
    items = json.loads(Path("data/mmlu_test.json").read_text(encoding="utf-8"))
    sample = items[:args.limit]

    models = {}
    for key in ("small", "large"):
        print("Loading", key)
        models[key] = api.load_model(key)
        for item in sample[:10]:
            api.generate_answer(item, *models[key])
    for item in sample[:10]:
        router.route(api.format_question(item))

    summaries = []
    all_samples = []
    for policy in ("large", "learned", "small"):
        print("Running", policy)
        summary, samples = run_policy(policy, sample, models, router, args)
        summaries.append(summary)
        all_samples.extend(samples)

    df_summary = pd.DataFrame(summaries)
    df_samples = pd.DataFrame(all_samples)
    df_summary.to_csv(args.output / "gpu_util_summary.csv", index=False)
    df_samples.to_csv(args.output / "gpu_util_samples.csv", index=False)
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()
