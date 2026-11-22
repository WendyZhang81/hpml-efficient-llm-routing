# Efficient LLM Routing Between Small and Large Models

## Development profiling (Sirun)

See [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) for the proposed shared
measurement contract and `benchmark.py` usage. This adds three-pass profiling
and optional W&B logging; formal MMLU evaluation integration is still pending.
See [PROFILING_VALIDATION.md](PROFILING_VALIDATION.md) for the checked Colab T4
development runs and remaining integration work.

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
The official notebook has no answer parser or formal MMLU evaluation module;
`routing.parse_answer` remains the conservative provisional parser.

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

No learned router, formal split, accuracy aggregate, speedup or plot was added.
Stage 1 integration and T4 smoke validation are complete. Await Mingyang's
official split/evaluation interface and Sirun's profiling protocol. No next-stage
experiments are part of this closeout.

## Dingwen Stage 2: learned routing code

[LEARNED_ROUTER.md](LEARNED_ROUTER.md) documents the TRAIN-only label generator,
TF-IDF + Logistic Regression router, provenance checks and persistence. Install
`requirements-learned.txt` before running the expanded CPU suite. The existing
routed CLI supports `--router learned --router-artifact PATH` without a second
inference pipeline. No real labels, final threshold, held-out scoring or formal
performance results have been produced by this code change.
