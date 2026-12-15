# Efficient LLM Routing Between Small and Large Models

## Submission Links

- [Experiment-tracking dashboard (public)](https://forge.coreweave.com/wandb/ml5554-columbia-university/hpml-efficient-llm-routing/reports/HPML-Final-Evaluation-Efficient-LLM-Routing--VmlldzoxODQ0MzUzOA)

## Project goal and current status

Reduce mean end-to-end inference latency relative to Always-Large while keeping
accuracy drop within 3 percentage points. This is an experimental target, not
a guarantee across datasets or hardware.

The fixed MMLU subsets contain 500 train, 200 validation and 500 held-out test
questions, cover 57 subjects and use seed 42. Fixed splits, shared evaluation,
router integration, learned-router training and validation threshold selection
are complete. The validation-selected threshold is frozen at **0.70**. Held-out
final evaluation is complete; see [final results](results/final_test_002.md) for
measurements, provenance and limitations.

TRAIN alone fits the router; VALIDATION selects the threshold. Held-out TEST
never changes the frozen threshold or fitted model. Raw `runs/` and large
experiment artifacts are intentionally not tracked.

## Documentation navigation

- [Baseline/model source](llm_routing_baselines.ipynb) and [GPU smoke validation](GPU_SMOKE.md).
- [MMLU splits and shared evaluation](MMLU_EVALUATION.md).
- [Learned-router training and persistence](LEARNED_ROUTER.md).
- [Benchmark protocol](BENCHMARK_PROTOCOL.md), [profiling validation](PROFILING_VALIDATION.md), and [T4 stage latency breakdown](profiling/README.md).
- [Validation selection and freezing](THRESHOLD_SWEEP.md).
- [Held-out final results](results/final_test_002.md).
- [Colab smoke instructions](COLAB.md).

For the full CPU suite and learned/profiling workflows, install:

```bash
python3 -m pip install -r requirements-learned.txt -r requirements-profiling.txt
```

## Profiling (Sirun)

See [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) for the shared
measurement contract and `benchmark.py` usage. This adds three-pass profiling
and optional W&B logging; shared MMLU evaluation and routed profiling are integrated.
See [PROFILING_VALIDATION.md](PROFILING_VALIDATION.md) for the checked Colab T4
development validation and provenance, and [profiling/README.md](profiling/README.md)
for the 100-question T4 stage-level latency breakdown (generation accounts for
97.7% of learned-policy request time, with 1.050 ms routing including prompt formatting).
W&B offline logging is documented; no online dashboard URL is provided here.

Router Design & Integration (Dingwen Zhang), integrated with Chenyan Zhao's
tracked team model notebook from origin/main commit `0f7eb4f`.

## Single source of model code

`llm_routing_baselines.ipynb` in the repository root is the official model
implementation. `model_api.py` is a thin import bridge: it reads that notebook
and loads only named literal configuration values and function definitions.
It never runs notebook dependency installation, baseline loops, result export,
or model loading at import. A missing or changed API fails explicitly; there
is no fallback to `artifacts/chenyan/` or copied model source.

The selected official APIs are `load_model`, `generate_answer`, `format_question`
and `check_environment`; configuration is `MODEL_IDS`, `GENERATION_SETTINGS`,
`SYSTEM_PROMPT`, `TEST_QUESTIONS`. Functions execute their actual notebook bodies.
If the team later publishes an importable model module, replace this bridge
with normal imports. Both runners import `model_api` directly; the obsolete
compatibility shim has been removed. Smoke and routed manifests record
the official notebook filename and SHA256 used in that run.

## Routing path

`load_model("small")` and `load_model("large")` each run once before the request
loop. Each returns `(tokenizer, model)`. Both pairs remain resident. Each request
calls `router.route(format_question(item))` once, then calls
`generate_answer(item, tokenizer, model)` with exactly the selected pair.
There is no fallback second LLM call, quantization or per-request model reload.

Official model IDs remain Qwen/Qwen2.5-1.5B-Instruct and
Qwen/Qwen2.5-3B-Instruct. The official loader sets FP16 and CUDA:0 with
`device_map={"": 0}` and `model.eval()`. It uses `dtype` with Transformers >=4.56
and `torch_dtype` otherwise. Tokenizers are loaded with
`AutoTokenizer.from_pretrained(model_id)`. The generator uses the shared system
message, `format_question`, and `apply_chat_template`. It processes one item at
a time (batch size 1), uses greedy decoding (`do_sample=False`, `num_beams=1`)
and `max_new_tokens=8`. No model setting was modified during integration.
The official notebook supplies model inference; shared evaluation is in
`evaluation.py`, which reuses the canonical `routing.parse_answer`.

## Files and commands

- `routing.py`: RouteDecision, Router protocol, seeded RandomRouter,
  configurable PromptLengthRouter, parser and RoutedPipeline.
- `run_routed.py`: existing routed CLI, now connected to the official API.
- `gpu_smoke.py`: two examples, two routers, four real-model requests on CUDA.
- `requirements.txt`: Colab dependencies; retains a supported preinstalled torch.
- `tests/`: CPU tests with fake model calls, including the notebook bridge.
- [COLAB.md](COLAB.md): upload, extract, install and run the integrated zip.

```bash
python3 -m unittest discover -s tests -v
python3 gpu_smoke.py --output smoke_results/t4_smoke_001
```

Only the second command needs a CUDA runtime and model downloads. The local
Stage 1 originally passed 29 CPU tests, no skips; the current full suite also
includes shared evaluation and the new learned-router tests.

A real Google Colab Tesla T4 smoke run passed with both FP16 models resident,
each loaded once, one model call per request, both branches of both routers
exercised, and synchronized CUDA timing. The downloaded report and request logs
have been checked for consistency and against the uploaded notebook source hash.
See [GPU_SMOKE.md](GPU_SMOKE.md) for the environment, checks and artifact hashes.
The run used zero warm-ups and one pass: its latency is not a formal benchmark,
and no speedup or formal accuracy is claimed.

For the general runner:

```bash
python3 run_routed.py --router length --threshold 40 --output runs/length_smoke
python3 run_routed.py --router random --small-probability 0.5 --seed 42 --output runs/random_smoke
```

These are smoke settings, not selected evaluation thresholds or a matched random
control. `--questions path.json` accepts the existing question schema, without
creating any dataset split. Use a new output directory for each run.

## Router and timing contracts

RandomRouter selects small with configurable `small_probability` in [0, 1]
and a private seeded RNG. PromptLengthRouter selects small when measured prompt
length is less than or equal to the configurable threshold, and large otherwise.

`router.route(prompt)` returns selected_model, router_latency_ms, score and
metadata. Random score is the configured small probability. Length score is
length, not probability. Default length is whitespace-separated words of
`format_question(item)` including choices and Answer:, excluding system/chat
messages. `length_fn` and `length_unit` can replace that measurement explicitly.
Random reproducibility requires the same seed and request order.

Each request log contains question ID, prompt, selected model, score/metadata,
router/generation/parsing/E2E timings, raw and parsed output, reference,
correctness and input/output token counts. No reference enters the prompt.
E2E starts before formatting and includes features, routing, tokenization,
generation, decoding, synchronization and parsing. Model loading and log writing
are outside request E2E. CUDA synchronization occurs before and after the
selected existing generation function. `generation_latency_ms` covers that
whole function, including chat formatting, tokenization and decoding plus sync;
there is no fabricated independent tokenization timing. Loading times are
reported separately. The original notebook still runs its own baselines
sequentially; routed runners maintain both models resident.

## Scope and local materials

`artifacts/chenyan/` retains ignored historical references only, is not used by
code or tests, and is excluded from the new upload zip. `smoke_results/` and
`runs/` are also ignored and excluded. The official root notebook is required
and included. Its saved outputs are cleared only in the distributable zip;
its source cells are unchanged and the local tracked notebook remains untouched.

The fixed splits, shared evaluation and profiling are integrated. Training labels,
validation selection artifacts and the frozen router remain outside Git; their
absence from the tracked tree is intentional, not a pending implementation.

## Dingwen Stage 2: learned routing code

[LEARNED_ROUTER.md](LEARNED_ROUTER.md) documents the TRAIN-only label generator,
TF-IDF + Logistic Regression router, provenance checks and persistence. Install
`requirements-learned.txt` before running the expanded CPU suite. The existing
routed CLI supports `--router learned --router-artifact PATH` without a second
inference pipeline. Real 500-question TRAIN label generation and router training
are complete. Threshold 0.70 was selected using validation only and frozen before
the held-out evaluation. The six final evaluation runs were logged offline during measurement and are available in the public dashboard linked above.
