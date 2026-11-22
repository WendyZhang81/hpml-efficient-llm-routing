# Sirun: profiling protocol v1 (development)

## Routed profiling

The same benchmark.py now accepts --router random, length or learned instead of
--model. Routed runs force both models to remain resident. It reuses the existing
router classes and unchanged model generator; each request routes once and calls
one selected model. The outer request timer includes prompt building, feature
extraction, routing, generation, trailing CUDA synchronization and shared parsing.
router_latency_ms is the router's own feature/prediction timer; it excludes prompt
building. No standalone generation-only timer is claimed.

Each loaded model gets ten LLM warm-ups. Router feature extraction gets ten
separate untimed warm-ups without extra LLM calls. A fresh router is created before
each measured pass, resetting random routing to the same seed and ordered route
sequence. Loading the learned artifact is outside request timing. This isolates
timing variation across repeats; three passes are not three random-policy seeds.
For random-policy uncertainty, run separate experiments with explicit seeds.

```bash
python benchmark.py --router random --small-probability 0.5 --seed 42 --questions train_check_20.json --output runs/random_train_check_001 --wandb-mode offline
python benchmark.py --router length --threshold 40 --questions train_check_20.json --output runs/length_train_check_001 --wandb-mode offline
python benchmark.py --router learned --router-artifact runs/learned_router/router.joblib --questions train_check_20.json --output runs/learned_train_check_001 --wandb-mode offline
```

Install requirements-profiling.txt for random/length; also install
requirements-learned.txt for learned mode. Artifact thresholds cannot be
overridden here. Dingwen retains ownership of validation selection/freezing.
The example length threshold and random probability are development settings,
not validation-selected or matched controls. Keep held-out test unused until
settings are frozen. Random/length GPU integration checks passed on 20 train
questions. Learned-artifact loading and profiling also passed on the same TRAIN
subset at the initial threshold 0.5; threshold selection remains pending.

Request logs retain selected model, router score/metadata and router latency.
Pass/aggregate metrics add small_fraction and router_latency_mean_ms.
W&B logs only after measured passes. Existing run_routed.py remains a smoke
runner, with zero warm-ups and one pass; use benchmark.py for profiling.

## Status and ownership

The shared evaluation interface is now integrated and has passed GPU checks
on 20 training questions with both models. Results remain development checks.
Mingyang owns the 500/200/500 split and shared prompt/parser/evaluator.
Sirun owns timing, memory, aggregation and tracking. Chenyan runs the formal
baselines using the accepted shared protocol. Dingwen integrates routers later.
No final test or threshold selection is performed here.

The existing notebook remains the model implementation; model_api is reused.
The benchmark imports build_prompt, parse_answer and evaluate_accuracy from
evaluation.py. The shared prompt is the same function used inside the official
generator; this identity is checked before running. Each pass saves an
evaluation_repN.json with accuracy, parse rate and per-subject results.
All runs currently carry
formal_benchmark=false, even with a custom question file. Formal mode must wait
for completion of integration validation and protocol review; do not relabel
previous smoke results.

For the next GPU check, create a small JSON subset from mmlu_train.json and pass
it with --questions. Do not use held-out test data for integration debugging.
The old provisional_accuracy metric is retained for compatibility; accuracy
and parse_rate now come from the shared evaluator.

## Measurement contract

- FP16, CUDA:0, batch size 1, greedy decoding, max_new_tokens=8.
- Load outside timing. Verify parameter dtype/device. Record load time separately.
- Warm up each loaded model with 10 requests, cycling through the supplied
  development questions if necessary. Warm-up outputs are excluded.
- Run the identical ordered question list three complete times. Warm-up happens
  once before these three steady-state passes. Seed defaults to 42; this alone
  does not guarantee bitwise reproducibility across devices/software versions.
- Synchronize CUDA before starting the CPU clock and after generation returns.
  The measured interval includes prompt/chat formatting, tokenization, transfer,
  generation, decoding, trailing synchronization and parsing. It excludes loading,
  the initial drain, correctness bookkeeping, result writing and W&B.
- Baselines do not include a router. Future router timing must wrap feature
  extraction and the route decision inside the same E2E interval.
- Reset CUDA peak statistics after warm-up and before each pass. Do not empty
  the allocator cache between requests/passes. Peaks include resident weights.
  Allocated/reserved values describe the PyTorch allocator, not whole-device usage.
- Each pass reports mean/p50/p95 request latency (linear-interpolated quantiles),
  requests/s = N / sum(request seconds), and output tokens/s using the same
  denominator. These are serial service rates, not concurrent load-test throughput
  or decode-only token rates. Report the mean and sample standard deviation across
  the three pass statistics; report maximum memory peaks too.
- Accuracy is per pass, invalid answers count as wrong. Three repeats do not
  triple the number of independent evaluation examples. Never treat smoke
  accuracy as MMLU accuracy.
- Run each baseline in a fresh Python process on the same GPU/software/data.
  Single residency loads only the selected model; both residency loads both models
  and always selects the requested one. Label these separately. Router comparisons
  should include both-resident fixed-model controls as well as standalone baselines.
- No OOM fallback, quantization or CPU offloading. A failed run is not a result.

## Local / Colab usage

Run from the repository root. Colab must have a GPU runtime. Use your team's
existing authenticated workflow to bring this branch into Colab; never put a
GitHub token or W&B API key in a notebook, source file or command committed to Git.

```bash
python -m pip install -r requirements-profiling.txt
python -m unittest discover -s tests -v
python benchmark.py --model small --output runs/small_dev_001
python benchmark.py --model large --output runs/large_dev_001
```

No questions argument uses three existing manual smoke questions. This validates
the measurement plumbing only. Every attempt needs a new output directory.
For a development dataset use --questions path/to/development.json with a JSON
list of {id, question, choices: [four strings], correct_answer: "A".."D"}.
Do not pass the held-out test set while developing the harness.

For a fixed-model control with both models loaded:

```bash
python benchmark.py --model small --residency both --output runs/small_both_dev_001
```

For W&B, first validate without tracking. Then use --wandb-mode offline to
record locally, or authenticate interactively with wandb login and use
--wandb-mode online --wandb-entity YOUR_TEAM. The default project is
hpml-efficient-llm-routing. W&B initializes only after all measured passes.
The installed SDK version is recorded; the allowed dependency range is not a
reproducible lockfile. Freeze the validated environment before formal experiments.

Outputs: manifest.json (hardware/software/configuration, Git state, model/code/data
hashes), requests_rep1/2/3.jsonl, repetitions.json and summary.json. Keep raw results
under ignored runs/. Review and commit a compact result table plus artifact hashes
after a real GPU run. W&B tracking failures preserve completed local measurements.
An interrupted pass may have no request log; earlier complete passes remain saved.

## Handoff before formal evaluation

1. Agree on shared data schema and importable prompt/parser/evaluator with Mingyang.
2. Ensure the actual notebook generator uses the shared prompt, not just the router.
3. Check split counts, seed, disjointness and subject counts using Mingyang's manifest.
4. Validate GPU behavior and W&B tracking on development data, freeze protocol.
5. Chenyan runs official baselines with identical hardware and settings.
6. Dingwen adds feature/routing time, freezes thresholds on validation, then runs
   held-out test and matched random controls using the same protocol.

References:
- https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html
- https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.reset_peak_memory_stats.html
- https://docs.wandb.ai/models/ref/python/functions/init
