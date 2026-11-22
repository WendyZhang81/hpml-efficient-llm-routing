# Dingwen: validation threshold selection

Use the trained TRAIN artifact without fitting anything again. The only question
input is the official `data/mmlu_validation.json`, verified against its manifest.
No train/held-out test question input option is exposed. The default grid is
0.10, 0.20, ..., 0.90; no extra thresholds are added automatically.

## Protocol and dependencies

Install both `requirements-learned.txt` and `requirements-profiling.txt` in the
existing T4 runtime. `benchmark.py` is the sole timing harness and uses the
canonical evaluator/parser/model loader. Nothing in this change edits that code.
All runs use the same GPU/software/model revisions, both FP16 models resident,
batch size 1, greedy decoding, max_new_tokens=8, seed 42, ten LLM warm-ups per
loaded model, ten router-only warm-ups for routed runs, and three measured passes.
Loading/logging and warm-up are excluded. E2E includes prompt/features/routing,
tokenization, generation, decoding, trailing CUDA sync and parsing. Initial CUDA
drain is before the clock. A fresh process is used for each benchmark command.

The harness still records `protocol=sirun-development-v1` and
`formal_benchmark=false`. Preserve those labels. This is validation selection,
not final held-out performance. W&B disabled/offline/online is available in the
harness; the prepared commands use disabled, without creating an online project
or requiring account access. Offline can be agreed separately before execution.

## 1. Prepare on the intended execution machine (CPU only)

From the repository root, with the real TRAIN artifact available:

```bash
python3 threshold_sweep.py prepare \
  --router-artifact runs/learned_router_train_001/runs/learned_router/router.joblib \
  --output runs/validation_sweep_001
```

Use a new output directory. If transferring the project to Colab, run prepare
there so generated absolute paths belong to that runtime. The source artifact
must have the official train hash. Its fitted pipeline is not modified: candidate
copies only set the threshold and mark `threshold_status=validation_candidate`.
The original artifact is unchanged. Outputs are plan.json, commands.sh and nine
candidate joblib files under candidates/. Their hashes and the source hash are
saved in the plan. No model inference is performed by prepare.

## 2. GPU runs — only after explicit approval

Inspect `commands.sh`, then execute it on the same unchanged T4 runtime:

```bash
bash runs/validation_sweep_001/commands.sh
```

The script stops on the first failed command. It first measures a new
always-large control on all 200 validation questions, with both models resident.
It then measures nine learned candidates, each on the identical validation list.
Do not substitute a 20-question TRAIN smoke result, a single-resident result or
any held-out TEST baseline. Each benchmark output directory must be new; no
automatic reruns, overwrite or OOM fallback are added.

Representative existing harness commands (paths abbreviated below):

```bash
python3 benchmark.py --model large --residency both \
  --questions data/mmlu_validation.json --warmup 10 --repetitions 3 --seed 42 \
  --output runs/validation_sweep_001/always_large --wandb-mode disabled

python3 benchmark.py --router learned \
  --router-artifact runs/validation_sweep_001/candidates/router_0.10.joblib \
  --residency both --questions data/mmlu_validation.json \
  --warmup 10 --repetitions 3 --seed 42 \
  --output runs/validation_sweep_001/threshold_0.10 --wandb-mode disabled
```

Do not pass `--threshold` for learned mode: the harness requires it in the
artifact. No second profiling harness or timing implementation is introduced.

## 3. Audit, select and freeze after all runs complete

```bash
python3 threshold_sweep.py select --plan runs/validation_sweep_001/plan.json
```

The tool requires completed baseline and all nine candidate runs. It checks
validation content identity, settings, residency, warm-up/repetitions and common
hardware/software/model/source provenance. Shared `evaluate_accuracy` and
benchmark `summarize` recompute accuracy/major latency-throughput metrics from
each pass's logs; summary values must match. Saved routing decisions must obey
the candidate probability/threshold rule. It does not call any fit method.

Each candidate's selection table contains threshold, accuracy, mean_e2e_latency
(ms), p95_e2e_latency (ms), throughput (requests/s), router_overhead (ms),
small_fraction, large_fraction and peak_gpu_memory (allocated bytes), plus
accuracy_drop. Accuracy, mean latency, per-pass p95, throughput and router time
are averaged across the three pass statistics, matching Sirun's protocol; p95
is not recalculated as a pooled 600-request statistic. Peak memory is the maximum
across passes. Three passes do not create 600 independent validation questions.

Eligibility: always_large_validation_accuracy - routed_accuracy <= 0.03 absolute
(three percentage points). Among eligible candidates choose the lowest measured
mean E2E latency; exact latency ties use the lower threshold. The inclusive 0.03
boundary uses decimal comparison, not an accidental binary-float exclusion.

Every completed selection writes selection.json, including all candidate
results, validation file hash, candidate thresholds, baseline accuracy, chosen
threshold/accuracy/latency, source artifact hash and selection rule. If none
qualify it reports target_not_achieved, selected_threshold=null and creates no
frozen router. If successful, frozen_router.joblib preserves the fitted pipeline,
changes only threshold/config metadata and marks threshold_status as
validation_selected with the selection metadata. Existing files are not
intentionally overwritten. Raw runs/artifacts remain ignored, not committed.

No candidate results, selected threshold or frozen artifact exist until the real
validation runs are performed. Do not choose using TRAIN or held-out TEST data.
