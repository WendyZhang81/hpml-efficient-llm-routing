# HPML Final Project: Efficient LLM Routing Between Small and Large Models

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

## Team Information

- **Team ID:** 31
- **Members:**
 - Chenyan Zhao (cz3000, GitHub: [@Celinovaya](https://github.com/Celinovaya)) — Qwen model setup, shared inference infrastructure, baseline evaluation, and performance analysis.
  - Sirun Wang (sw4249, GitHub: [@wangsirun2000-cyber](https://github.com/wangsirun2000-cyber)) — benchmark protocol, profiling, T4 stage-level latency breakdown, and GPU utilization checks.
  - Dingwen Zhang (dz2616, GitHub: [@WendyZhang81](https://github.com/WendyZhang81)) — router design, integration, and validation threshold selection
  - Mingyang Li (ml5554, GitHub: [@limingy233](https://github.com/limingy233)): Prepared the reproducible MMLU splits, implemented the shared evaluation pipeline, consolidated the final benchmark results, and organized the W&B evaluation report.


### Contribution Statements

- **Mingyang Li:** I prepared the fixed MMLU splits (500 training, 200 validation, and 500 test questions) with seed 42 and verified that the splits cover all 57 subjects without overlapping questions (`prepare_mmlu.py`, `data/`). I implemented the shared prompt, answer parser, and accuracy evaluator, and tested consistent scoring across baseline JSON and routed JSONL, including checks for missing or duplicate predictions (`evaluation.py`, `tests/test_evaluation.py`). I consolidated the six held-out runs, checked correct-answer counts and exact McNemar p-values, and produced comparison tables and a paired-accuracy plot (`results/evaluation/`). I also organized the W&B report for the final evaluation and added its link to the README.

- **Dingwen Zhang:** I implemented and integrated the TF-IDF logistic regression router with the team’s model APIs, including TRAIN-only label generation, artifact persistence, and routing provenance checks (`learned_router.py`, `training_labels.py`, `routing.py`). I implemented the validation threshold sweep and documented the validation-selected threshold of 0.70 and the frozen-router handoff (`threshold_sweep.py`, `THRESHOLD_SWEEP.md`). I analyzed routing decisions, validation-matched random-policy comparisons, paired accuracy statistics, and subject-level results using the archived experiment outputs (`results/router_analysis/`). I prepared the corresponding figures, reproducible offline analysis scripts, and checksum-verified experiment archives for team reuse (`documents/experiment_artifacts/`).

- **Chenyan Zhao:** I implemented the core Qwen2.5-1.5B and Qwen2.5-3B model infrastructure, including FP16 GPU loading, tokenizer configuration, prompt formatting, deterministic generation, and environment validation (`llm_routing_baselines.ipynb`). My notebook provides the official model implementation reused through `model_api.py`, supporting both fixed-model baselines and the team's routed inference pipeline. I conducted controlled baseline experiments on 200 MMLU validation questions using a Tesla T4, with 10 warm-up requests and three measured passes per model, recording accuracy, inference latency, and peak allocated GPU memory (`results/validation_baselines.md`, PR #5). I quantified the accuracy–latency–memory trade-offs, cross-checked the final benchmark results, and contributed to the model methodology and baseline performance analysis in the final report.

- **Sirun Wang:** I designed the shared measurement and profiling protocol (`BENCHMARK_PROTOCOL.md`, `PROFILING_VALIDATION.md`) and implemented `benchmark.py` with CUDA-synchronized latency timers, warm-up passes, peak GPU memory tracking, and W&B logging. I ran and verified the supplemental 100-question Tesla T4 stage-level profiling (`profiling/stage_profile.py`, `profiling/verify_stages.py`, `profiling/README.md`), showing that generation accounts for 97.7% of learned-policy request time, and added T4 GPU utilization sampling (`profiling/gpu_util_check.py`, `profiling/gpu_util_summary.csv`). I also wrote the profiling, performance breakdown, and profiling-limits sections of the final report and prepared the baseline and profiling slides.

## Submission Links

| Item | Link or status |
| --- | --- |
| GitHub repository | [Project repository](https://github.com/WendyZhang81/hpml-efficient-llm-routing) |
| Experiment-tracking dashboard (public) | [W&B final evaluation report](https://forge.coreweave.com/wandb/ml5554-columbia-university/hpml-efficient-llm-routing/reports/HPML-Final-Evaluation-Efficient-LLM-Routing--VmlldzoxODQ0MzUzOA) |
| Final report | `deliverables/Team31_HPML_Final_Report.pdf` — add the submitted PDF here |
| Final presentation | `deliverables/Team31_HPML_Final_Presentation.pptx` — add the submitted presentation here |

The report and presentation added to `deliverables/` should match the files uploaded to CourseWorks.

## 1. Problem Statement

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
never changes the frozen threshold or fitted model. Extracted `runs/` directories
remain ignored. The verified experiment ZIPs, frozen router, training lineage,
and raw evaluation handoff are tracked on public `main` under
[`documents/experiment_artifacts/`](documents/experiment_artifacts/README.md);
curated tables, figures, and offline analysis scripts are in
[`results/router_analysis/`](results/router_analysis/README.md).

## 2. Model and Setup

| Item | Final test setting |
| --- | --- |
| Models | Qwen/Qwen2.5-1.5B-Instruct and Qwen/Qwen2.5-3B-Instruct |
| Framework | PyTorch 2.14.1+cu130, Transformers 4.57.6, Accelerate 1.12.0 |
| Runtime | Google Colab, NVIDIA Tesla T4, Python 3.13.16 |
| Workload | [CAIS MMLU](https://huggingface.co/datasets/cais/mmlu), pinned revision and subsets in [the manifest](data/mmlu_manifest.json). Consult the linked dataset card for licensing. |
| Inference | FP16, both models resident, batch size 1, greedy decoding, at most 8 new tokens |
| Integration | Added runtime model selection and shared evaluation around the team's existing model generator |

Run configuration and provenance are recorded in [the final-test report](results/final_test_002.md).

Router Design & Integration (Dingwen Zhang), integrated with Chenyan Zhao's
tracked team model notebook from origin/main commit `0f7eb4f`.

### Single source of model code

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

### Model configuration and shared evaluator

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

## 3. Baseline, Bottleneck and Optimizations

- **Measured baseline:** Always-Large averaged **114.403 ms** per request and answered **333 of 500** held-out questions correctly. Both models were resident. See [the final-test report](results/final_test_002.md).
- **Measured stage bottleneck:** In a separate **100-question** T4 profile, generation accounted for **97.7%** of learned-policy request time. The stage profile establishes where the time went at the request level. See [Sirun's T4 stage breakdown](profiling/README.md).

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Route requests the small model is likely to answer correctly to reduce generation time. | TF-IDF and logistic-regression correctness router, with the threshold frozen at 0.70 on validation. | Lower mean end-to-end latency, with at most a 3 percentage-point drop against Always-Large on validation. | In the held-out test, mean end-to-end latency was 5.35% lower and accuracy was 66.8% vs. 66.6%. In validation, the selected router was slower than its same-protocol Always-Large control. |

### Routing path

`load_model("small")` and `load_model("large")` each run once before the request
loop. Each returns `(tokenizer, model)`. Both pairs remain resident. Each request
calls `router.route(format_question(item))` once, then calls
`generate_answer(item, tokenizer, model)` with exactly the selected pair.
There is no fallback second LLM call, quantization or per-request model reload.

### Router and timing contracts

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

### Learned router (Dingwen)

[LEARNED_ROUTER.md](LEARNED_ROUTER.md) documents the TRAIN-only label generator,
TF-IDF + Logistic Regression router, provenance checks and persistence. Install
`requirements-learned.txt` before running the expanded CPU suite. The existing
routed CLI supports `--router learned --router-artifact PATH` without a second
inference pipeline. Real 500-question TRAIN label generation and router training
are complete. Threshold 0.70 was selected using validation only and frozen before
the held-out evaluation. The six final evaluation runs were logged offline during measurement and are available in the public dashboard linked above.

## 4. Results Summary

These results compare Always-Large and the frozen learned router on the same 500 held-out questions. The full comparison includes Always-Small and three Random seeds in [the final results](results/final_test_002.md).

| Metric | Always-Large | Learned router | Observed change | Source |
| --- | ---: | ---: | ---: | --- |
| Accuracy | 333/500 (66.6%) | 334/500 (66.8%) | +0.20 percentage points | [Final results](results/final_test_002.md) |
| Mean end-to-end latency | 114.403 ms | 108.279 ms | 5.35% lower | [Final results](results/final_test_002.md) |
| Latency (p50) | 103.820 ms | 100.676 ms | 3.144 ms lower | [Final metrics](results/evaluation/data/final_test_metrics.csv) |
| Latency (p95) | 178.094 ms | 147.984 ms | 30.110 ms lower | [Final metrics](results/evaluation/data/final_test_metrics.csv) |
| Throughput | 8.749 requests/s | 9.249 requests/s | +0.500 requests/s | [Final results](results/final_test_002.md) |
| Peak allocated GPU memory | 8.748 GiB | 8.724 GiB | −0.024 GiB | [Final results](results/final_test_002.md) |
| Requests routed to Small | 0/500 (0.0%) | 41/500 (8.2%) | +8.2 percentage points | [Final metrics](results/evaluation/data/final_test_metrics.csv) |

**Measurement method.** Tesla T4, both models resident, 10 warm-up requests per loaded model, CUDA synchronization, and three measured passes over the same 500 test questions. The [benchmark protocol](BENCHMARK_PROTOCOL.md) defines the measurement boundaries. The [final-test report](results/final_test_002.md) records the run settings and limitations.

**Headline result.** On the held-out MMLU subset, the learned router had **5.35% lower observed mean latency** than Always-Large and answered **334 of 500** questions correctly versus **333 of 500**.

### Supplemental GPU Utilization
| Policy | Questions | Mean GPU Utilization | Peak GPU Utilization |
| --- | ---: | ---: | ---: |
| Always-Small | 100 | 57.44% | 79% |
| Always-Large | 100 | 76.19% | 92% |
| Learned Router | 100 | 75.69% | 95% |

These GPU utilization measurements were collected separately on an NVIDIA Tesla T4 using 100 questions per policy. They are not part of the 500-question held-out evaluation.

## 5. Repository Structure

```text
.
├── README.md
├── llm_routing_baselines.ipynb   # shared model implementation
├── model_api.py                 # model notebook import bridge
├── routing.py                   # router interfaces and pipeline
├── learned_router.py            # correctness router and persistence
├── training_labels.py           # compatible entry point into src/hpml/
├── threshold_sweep.py           # compatible entry point into src/hpml/
├── benchmark.py                 # baseline and routed benchmark
├── prepare_mmlu.py              # compatible data-preparation entry point
├── run_routed.py                # compatible routed-inference entry point
├── gpu_smoke.py                 # compatible CUDA smoke entry point
├── evaluation.py                # shared scoring
├── configs/final_test.json      # recorded settings for all six final policies
├── scripts/                     # CPU checks, saved-result reproduction, benchmark commands
├── src/hpml/                    # data, training-label, threshold and runner implementations
├── requirements*.txt           # dependency files
├── data/                        # fixed MMLU subsets and manifest
├── profiling/                   # stage profiler, results, and figures
├── results/                     # benchmark and evaluation summaries
└── tests/                       # CPU test suite
```

### Files and commands

- `routing.py`: RouteDecision, Router protocol, seeded RandomRouter,
  configurable PromptLengthRouter, parser and RoutedPipeline.
- `run_routed.py`: existing routed CLI, now connected to the official API.
- `gpu_smoke.py`: two examples, two routers, four real-model requests on CUDA.
- `requirements.txt`: Colab dependencies; retains a supported preinstalled torch.
- `tests/`: CPU tests with fake model calls, including the notebook bridge.
- [COLAB.md](COLAB.md): upload, extract, install and run the integrated zip.

### Organized entry points

The five root entry points `prepare_mmlu.py`, `training_labels.py`,
`threshold_sweep.py`, `run_routed.py` and `gpu_smoke.py` retain their existing
commands and imports; their implementations now live in `src/hpml/`. The official
notebook and the root `model_api.py`, `routing.py`, `evaluation.py`,
`learned_router.py` and `benchmark.py` stay in place, preserving the source hashes
checked by the archived final-run audit. Fixed data paths still resolve to the
repository's `data/` directory.

From the repository root:

```bash
python3 scripts/test_cpu.py
python3 scripts/reproduce_results.py --output runs/reproduced_results_001
python3 scripts/run_final_test.py --router-artifact "$frozen_router_path"
```

The first command runs CPU tests with mocked model calls. The second delegates
to the existing saved-result scripts to regenerate evaluation tables, report
text and all seven router figure pairs in a fresh directory, without GPU work
or changes to committed results. Plotting uses the environment already documented
in [the router-analysis README](results/router_analysis/README.md).

The last command reads `configs/final_test.json` and **prints only** the six
benchmark commands by default. Prepare `frozen_router_path` in the same shell
using [Section 6.3](#63-baseline-and-optimized-runs). Add `--execute` only when
intentionally running a new GPU evaluation; it is not needed to reproduce saved
tables and figures. The config supplies dataset, residency, warm-up, repetitions,
logging mode, seeds and routing probability. Its model, precision and decoding
fields record the existing notebook settings; they do not override the notebook.
Original root commands and the existing per-figure scripts remain available.

### Documentation navigation

- [Baseline/model source](llm_routing_baselines.ipynb) and [GPU smoke validation](GPU_SMOKE.md).
- [MMLU splits and shared evaluation](MMLU_EVALUATION.md).
- [Learned-router training and persistence](LEARNED_ROUTER.md).
- [Benchmark protocol](BENCHMARK_PROTOCOL.md), [profiling validation](PROFILING_VALIDATION.md), and [T4 stage latency breakdown](profiling/README.md).
- [Validation selection and freezing](THRESHOLD_SWEEP.md).
- [Held-out final results](results/final_test_002.md).
- [Colab smoke instructions](COLAB.md).

### Scope and local materials

`artifacts/chenyan/` retains ignored historical references only, is not used by
code or tests, and is excluded from the new upload zip. `smoke_results/` and
`runs/` are also ignored and excluded. The official root notebook is required
and included. Its saved outputs are cleared only in the distributable zip;
its source cells are unchanged and the local tracked notebook remains untouched.

The fixed splits, shared evaluation and profiling are integrated. Training labels,
validation selection records, the frozen router and raw evaluation logs are
available in the tracked [experiment archives](documents/experiment_artifacts/README.md)
on public `main`. Extracted working directories remain local; use the commands
below to unpack the frozen router without retraining or threshold selection.

## 6. How to Reproduce

### 6.1 Environment

Use the repository root. For GPU benchmark runs, use a Colab or equivalent CUDA environment with a Tesla T4 and the recorded environment in [`results/final_test_002.md`](results/final_test_002.md). The dependency ranges below are the project's installation instructions; reported package versions are documented in the run report.

For the full CPU suite and learned/profiling workflows, install:

```bash
python3 -m pip install -r requirements-learned.txt -r requirements-profiling.txt
```

#### Recorded environment and reproduction

The final T4 runs (`results/final_test_002.md` and `profiling/`) used:
- **GPU / Runtime:** Tesla T4 (14.56 GiB), CUDA 13.0, Python 3.13.16
- **Core packages:** `torch==2.14.1+cu130` (Colab preinstalled), `transformers==4.57.6`, `accelerate==1.12.0`, `scikit-learn==1.7.2`, `wandb==0.28.1`

For a separate Linux CUDA environment, use the pinned
[environment.yml](environment.yml) from the repository root:

```bash
conda env create -f environment.yml
conda activate hpml-routing-reproduction
```

The environment uses the direct dependency versions in
[requirements-reproduction.txt](requirements-reproduction.txt).
For an existing Colab runtime, check that Python and CUDA-enabled PyTorch
match the recorded versions before using those pins.

Separate analysis and plotting environments are documented in
[analysis_environment.json](results/router_analysis/provenance/analysis_environment.json).

To reproduce the workflow end-to-end:
1. Install project dependencies (`python3 -m pip install -r requirements-learned.txt -r requirements-profiling.txt`) and run CPU checks (`python3 -m unittest discover -s tests -v`).
2. Prepare or verify the fixed splits ([MMLU_EVALUATION.md](MMLU_EVALUATION.md)) and extract the verified frozen router as described in Section 6.3.
3. Run the 3-pass `benchmark.py` evaluations for `Always-Small`, `Always-Large`, `Learned`, and `Random` (seeds 42, 43, 44) as documented in [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md).
4. Run the supplemental T4 stage and GPU utilization checks ([profiling/README.md](profiling/README.md)). First run the frozen-router download, verification and extraction block in [Section 6.3](#63-baseline-and-optimized-runs) in the same Bash shell to set `frozen_router_path`:
   ```bash
   PYTHONPATH=. python profiling/stage_profile.py "$frozen_router_path"
   python profiling/verify_stages.py
   PYTHONPATH=. python profiling/gpu_util_check.py "$frozen_router_path" --wandb-mode offline
   ```

### 6.2 Data

The fixed subsets already live in `data/`. To regenerate them from the pinned source, follow [MMLU_EVALUATION.md](MMLU_EVALUATION.md).

```bash
python3 -m pip install datasets
python3 prepare_mmlu.py
```

### 6.3 Baseline and Optimized Runs

Use the published [frozen-router ZIP](documents/experiment_artifacts/dingwen_frozen_router_handoff.zip?raw=true), which contains `frozen_router.joblib` and its selection/provenance records at the archive root. A current clone of public `main` already includes this ZIP. Its threshold is the validation-selected **0.70** used for the reported held-out run; no retraining or threshold selection is needed to reuse it.

Run the following blocks in the **same Bash shell from the repository root**. If the ZIP is absent from your checkout, the first block downloads the public copy. It verifies the archive SHA256 before extraction, uses a fresh ignored directory under `runs/`, then verifies the extracted files against the archive's internal checksums and the frozen-router SHA256 recorded in the final analysis. These preparation steps require Python 3, `unzip`, and `curl` only if a download is needed; they do not load models or require a GPU.

```bash
set -e
router_archive=documents/experiment_artifacts/dingwen_frozen_router_handoff.zip
if [ ! -f "$router_archive" ]; then
  mkdir -p documents/experiment_artifacts
  curl --fail --location --output "$router_archive" \
    https://raw.githubusercontent.com/WendyZhang81/hpml-efficient-llm-routing/main/documents/experiment_artifacts/dingwen_frozen_router_handoff.zip
fi
python3 - "$router_archive" <<'PY_VERIFY_ARCHIVE'
import hashlib, sys
from pathlib import Path
expected = "ed9dd9165caa614511423e8c4725e7bd1174287df6b6666293e617f1ab49513c"
if hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() != expected:
    raise SystemExit("Frozen-router ZIP checksum mismatch; stop here.")
print("Frozen-router ZIP checksum verified.")
PY_VERIFY_ARCHIVE
mkdir -p runs
router_handoff_dir=$(mktemp -d runs/frozen_router.XXXXXX)
unzip -q "$router_archive" -d "$router_handoff_dir"
frozen_router_path="$router_handoff_dir/frozen_router.joblib"
python3 - "$router_handoff_dir" <<'PY_VERIFY_ROUTER'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
for name, expected in json.loads((root / "SHA256SUMS.json").read_text()).items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
        raise SystemExit("Extracted file checksum mismatch: " + name)
expected = "857d36bdf7166a9d79ab4b93bcc1e23991eca15b82fa65732ddce3ea027b1864"
if hashlib.sha256((root / "frozen_router.joblib").read_bytes()).hexdigest() != expected:
    raise SystemExit("Frozen-router checksum mismatch; stop here.")
print("Frozen router and handoff files verified:", root / "frozen_router.joblib")
PY_VERIFY_ROUTER
```

The `frozen_router_path` variable now points to the extracted artifact. The following benchmark commands require the CUDA environment and dependencies described above. If you intentionally need to regenerate the router instead, follow [TRAIN labeling and fitting](LEARNED_ROUTER.md), then [validation selection and freezing](THRESHOLD_SWEEP.md).

```bash
python3 benchmark.py --model large --residency both \
  --questions data/mmlu_test.json --warmup 10 --repetitions 3 --seed 42 \
  --output runs/repro_always_large --wandb-mode offline

python3 benchmark.py --router learned --router-artifact "$frozen_router_path" \
  --residency both --questions data/mmlu_test.json --warmup 10 --repetitions 3 --seed 42 \
  --output runs/repro_learned --wandb-mode offline
```

Use fresh output directories. For the other held-out configurations, run Always-Small with `--model small --residency both`, or Random with `--router random --small-probability 0.075 --residency both` and seed 42, 43, or 44. Preserve the dataset and timing settings. The archived results come from [the documented final runs](results/final_test_002.md).

#### CPU and GPU smoke checks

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

#### General runner smoke examples

For the general runner:

```bash
python3 run_routed.py --router length --threshold 40 --output runs/length_smoke
python3 run_routed.py --router random --small-probability 0.5 --seed 42 --output runs/random_smoke
```

These are smoke settings, not selected evaluation thresholds or a matched random
control. `--questions path.json` accepts the existing question schema, without
creating any dataset split. Use a new output directory for each run.

### 6.4 Evaluation

The benchmark writes `evaluation_rep*.json` and `requests_rep*.jsonl`. To score saved outputs with the shared evaluator, see [MMLU_EVALUATION.md](MMLU_EVALUATION.md).

```bash
python3 evaluation.py --questions data/mmlu_test.json \
  --predictions runs/repro_learned/requests_rep1.jsonl \
  --output runs/repro_learned/accuracy_check.json
```

### 6.5 Profiling

#### Profiling (Sirun)

See [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) for the shared
measurement contract and `benchmark.py` usage. This adds three-pass profiling
and optional W&B logging; shared MMLU evaluation and routed profiling are integrated.
See [PROFILING_VALIDATION.md](PROFILING_VALIDATION.md) for the checked Colab T4
development validation and provenance, and [profiling/README.md](profiling/README.md)
for the 100-question T4 stage-level latency breakdown (generation accounts for
97.7% of learned-policy request time, with 1.050 ms routing including prompt formatting).

See [the T4 stage reproduction commands](profiling/README.md#reproduce) for the separately synchronized 100-question profile and its validation script.

Supplemental GPU utilization measurements for Always-Small,
Always-Large, and Learned are documented in the W&B report.

### 6.6 Quickstart: Headline Result

Use the following CPU command to regenerate the headline table and paired-accuracy plot from the archived summary CSVs.

```bash
python3 results/evaluation/code/summarize_evaluation.py
```

See [the evaluation README](results/evaluation/README.md) for inputs and outputs. A fresh GPU measurement uses the commands in Section 6.3 and requires the frozen router described there.

## 7. Experiment Tracking

- **Dashboard and saved comparison:** [HPML Final Evaluation — Efficient LLM Routing](https://forge.coreweave.com/wandb/ml5554-columbia-university/hpml-efficient-llm-routing/reports/HPML-Final-Evaluation-Efficient-LLM-Routing--VmlldzoxODQ0MzUzOA)
- **Platform:** Weights & Biases.
- **Run grouping:** Six held-out evaluation runs (Always-Small, Always-Large,
  Learned, and three Random seeds) and three supplemental GPU utilization runs.
- **System metrics:** Mean and tail latency, throughput, peak GPU memory,
  router overhead, and GPU utilization.
- **Hyperparameter sweep:** Validation accuracy across nine thresholds
  from 0.10 to 0.90, with the selected threshold frozen at 0.70.
- **Logging:** The six held-out evaluation runs were logged offline during
  measurement. Supplemental GPU utilization measurements and validation
  threshold-sweep results are also included in the W&B report.

Check anonymous access and the displayed run tags before submission.

## 8. Correctness, Trade-offs and Observations

### Baseline Performance Analysis (Chenyan Zhao)

Both Qwen models were evaluated separately on the same 200 MMLU validation questions using a Tesla T4, with 10 warm-up requests and three measured passes per model.

| Metric | Qwen2.5-1.5B | Qwen2.5-3B |
| --- | ---: | ---: |
| Correct answers | 114/200 | 129/200 |
| Accuracy | 57.0% | 64.5% |
| Mean latency | 68.43 ms | 100.78 ms |
| Peak allocated GPU memory | 2.93 GiB | 5.82 GiB |

**Key findings:**

- **Accuracy:** The larger model achieved a 7.5 percentage-point accuracy advantage.
- **Latency:** The smaller model achieved 32.1% lower mean latency.
- **Memory efficiency:** The smaller model used 49.7% less peak allocated GPU memory in separate-model runs.
- **Held-out evaluation:** Always-Small achieved 58.2% accuracy and 74.205 ms mean latency, compared with 66.6% and 114.403 ms for Always-Large.
- **Design implication:** These results motivate selective routing to balance accuracy and latency. The memory savings observed in separate-model runs do not directly transfer to the dual-resident routing system.

Sources: [Validation baseline results](results/validation_baselines.md) and [Final held-out evaluation](results/final_test_002.md).
### Learned Router Evaluation

**Correctness and quality check.** Every policy uses the same 500 held-out question IDs and shared evaluator. Learned answered 334 correctly and Always-Large answered 333 correctly. Learned alone answered five correctly; Always-Large alone answered four correctly. The exact paired McNemar test gives `p = 1.000`. See [the paired comparison data](results/evaluation/data/paired_accuracy_comparisons.csv).

- **Validation constraint:** The selection rule allowed at most a 3 percentage-point drop from Always-Large on validation. The threshold was frozen before test. See [the validation workflow](THRESHOLD_SWEEP.md).
- **Routing trade-off:** The learned policy sent 8.2% of held-out requests to Small. Keeping both models resident yielded similar peak allocated memory for the baseline and the learned policy. See [the final results](results/final_test_002.md).
- **Timing and limitations:** The test showed lower mean latency for Learned, while the validation comparison showed the opposite direction. Request stages were separately profiled on 100 questions. See [the held-out analysis](results/final_test_002.md) and [stage profile](profiling/README.md).

![Mean request latency by stage on 100 T4 questions](profiling/stage_breakdown.png)

![Paired accuracy differences on the held-out subset](results/evaluation/generated/accuracy_paired_intervals.svg)

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

Our team designed and ran the experiments, analyzed the measurements, and wrote the final Results section. The reported numbers and conclusions come from our experimental records.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| OpenAI ChatGPT and Codex | Corrected grammar and improved the clarity of English prose the team had already written. AI assistance in the final Results section was limited to these edits. | Final Results section | We used the results-summary script to cross-check reported metrics against our experimental records. |
| OpenAI ChatGPT and Codex | Helped set up local Python and Google Colab environments, troubleshoot configuration issues, and debug runtime errors. | Python and Colab environments and evaluation workflow | We loaded MMLU in Colab and ran the evaluation unit tests and the results-summary script. |
| OpenAI ChatGPT and Codex | Helped with routine Git tasks, including checking branch status and reviewing diffs. | Git workflow | We reviewed the branch status and diffs in Git. |
| OpenAI ChatGPT and Codex | Formatted the LaTeX report using the IEEE template and refined the team's README and presentation drafts. | LaTeX report, `README.md`, and presentation | The presentation charts use measurements from the team's experiments. |


**Submission confirmation.** By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

## 10. License and Citation

**License.** This project is licensed under the [MIT License](LICENSE).

```bibtex
@misc{team31hpml2026,
  title  = {Efficient {LLM} Routing Between Small and Large Models},
  author = {Zhao, Chenyan and Wang, Sirun and Zhang, Dingwen and Li, Mingyang},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/WendyZhang81/hpml-efficient-llm-routing}
}
```

**Contact.** Use [GitHub Issues](https://github.com/WendyZhang81/hpml-efficient-llm-routing/issues).
