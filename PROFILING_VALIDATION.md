# Profiling validation on Colab T4

Sirun ran the development benchmark with Qwen2.5-1.5B-Instruct and
Qwen2.5-3B-Instruct, each in its own Python process. Both models completed
the three measured passes, with and without W&B offline logging.

## Configuration

- GPU: Tesla T4, 15,637,086,208 bytes VRAM.
- Python 3.13.16; PyTorch 2.14.1+cu130; CUDA runtime 13.0.
- Transformers 4.57.6; Accelerate 1.12.0; W&B 0.28.1.
- FP16, batch size 1, greedy decoding, max_new_tokens=8, seed 42.
- Single-model residency, 10 warm-up requests, 3 measured repetitions.
- Three manual smoke questions, identical order in every pass.

## Observed results

These numbers validate the profiling pipeline only. They are not formal MMLU
baselines. Three questions are too few for performance or accuracy conclusions;
in particular, the p95 estimate is not a reliable tail-latency characterization.

| Run | Mean latency (ms) | Across-pass SD (ms) | Requests/s | Peak allocated (bytes) | Provisional correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| small_dev_001 | 72.1298 | 2.7958 | 13.8775 | 3103239680 | 2/3 |
| large_dev_001 | 83.3081 | 0.3649 | 12.0038 | 6189524992 | 3/3 |
| small_wandb_offline_001 | 75.0468 | 4.0692 | 13.3505 | 3103239680 | 2/3 |
| large_wandb_offline_001 | 83.7010 | 1.8117 | 11.9510 | 6189524992 | 3/3 |

## Artifact checks

The downloaded archive contains four completed manifests, twelve request logs
(3 requests each), four repetition files, four summaries and two W&B binary
offline run files. The per-pass metrics were recalculated from the request logs;
selected aggregate means were also checked. Source hashes for benchmark.py,
model_api.py and routing.py match the local source after CRLF-to-LF normalization.
W&B manifests report tracking_status=logged. Cloud sync was not validated.

The Colab project was uploaded as a ZIP, so Git commit/status are null in the
manifests. Code hashes are available instead; do not infer Git provenance from
those null fields. The associated uploaded development branch commit is 749da70.

Archive SHA256:
`c3e1f0d2a1d098cb8599a965cb01954a1c7747328733cf10ef3e5da0ac84c1bb`

Small model revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
Large model revision: `aa8e72537993ba99e69dfaafa59ed015b17504d1`.

Raw files are retained locally under ignored runs/validated_colab_archive/.
The original downloaded ZIP should also be retained by the experiment owner.

## Remaining work

1. Shared evaluation integration is validated below; obtain team protocol review
   and hand off the agreed baseline runs to Chenyan.
2. Both-resident fixed-model checks are validated below; router timing remains
   pending routing integration.
3. Resolve W&B registration/team access and verify online synchronization.
4. Freeze the agreed protocol and environment before Chenyan's formal baselines.

## Shared MMLU evaluation integration

Code from commit 0a0a587 was checked on the first 20 items of mmlu_train.json.
No validation or held-out test examples were used in this integration check.
Both models used the same dataset hash and software versions listed above,
10 warm-ups and three passes, with W&B offline tracking.

| Run | Mean latency (ms) | Across-pass SD (ms) | Requests/s | Correct | Parse rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| small_mmlu_check_002 | 70.1866 | 1.4920 | 14.2520 | 10/20 | 100% |
| large_mmlu_check_001 | 107.8248 | 0.9698 | 9.2748 | 13/20 | 100% |

The downloaded training subset matches the repository's first 20 train items.
Source hashes match after newline normalization. Every saved evaluation report
was reproduced with evaluate_accuracy, and every pass's profiling statistics
were recalculated from request logs. Both manifests show completed and logged.
The earlier small_mmlu_check_001 used Transformers 5.22.1 / Accelerate 1.15.0
and is excluded from this validated pair.

Archive SHA256:
`4caae9f8b595e5856b39f91cc816a0222c68aa7902d339d3289f34a617994032`

Raw checked files are under ignored runs/mmlu_integration_verified/.
The 20-item check does not establish formal baseline accuracy or performance.

### Handoff to Chenyan

Install requirements-profiling.txt before running in a fresh Colab GPU runtime.
Verify Transformers 4.57.6 and Accelerate 1.12.0 in each manifest. Use the agreed
question file, identical hardware and a new output directory for each run:

```bash
python benchmark.py --model small --questions data/mmlu_validation.json --output runs/small_validation_001 --wandb-mode offline
python benchmark.py --model large --questions data/mmlu_validation.json --output runs/large_validation_001 --wandb-mode offline
```

These commands use validation for pre-final baseline comparison. Coordinate
ownership so this is not repeated independently by Sirun. Leave held-out test
until the team freezes routing thresholds and final comparison settings.
The manifest's formal_benchmark flag remains false; agree on formal run labeling
and protocol before presenting results as final. Preserve manifests, all three
request logs, evaluation reports, repetition summaries and W&B offline files.

## Both models resident: fixed-model controls

Both FP16 models remained loaded on the T4, with ten warm-up requests per
loaded model. Each control used the same 20 training questions and three passes.
These are development checks, not final router comparison measurements.

| Run | Mean latency (ms) | Across-pass SD (ms) | Requests/s | Peak allocated (bytes) | Correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| small_both_mmlu_check_001 | 80.2008 | 9.6325 | 12.5948 | 9316755456 | 10/20 |
| large_both_mmlu_check_001 | 106.1921 | 0.1022 | 9.4169 | 9329788928 | 13/20 |

Both controls completed without OOM and had 100% parse rate. Reserved memory
peaked at 9447669760 bytes in both runs. The small-model run varied substantially
across passes; these observations do not establish a residency-induced slowdown.

The downloaded manifests confirm both models loaded, matching software versions,
ten warm-ups, three repetitions and successful offline logging. Source hashes,
training subset, per-pass metrics and evaluation reports were checked. Raw model
outputs matched the corresponding single-residency runs on every measured pass.
No router was invoked in these controls; routing overhead remains unvalidated.

Archive SHA256:
`0317c82b819ed60571f3282da81608bfb1ce6321e60b1afba463ab25d8cf2d4a`

Raw checked files are under ignored runs/both_resident_verified/.
After Dingwen integrates routing, use the same residency and data for routed
and fixed-model comparisons, including feature extraction and routing in E2E.

## Routed profiling integration

Commit cf1caeb was exercised on the same first 20 TRAIN questions with both
models resident. Settings and software match the preceding validated runs.
Each model received ten generation warm-ups, router features received ten
separate warm-ups, and three measured passes used a fresh seeded router each.

| Router | Mean E2E (ms) | Across-pass SD (ms) | Small fraction | Accuracy | Parse rate | Mean router time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random (p=0.5, seed=42) | 89.3255 | 7.2400 | 55% | 55% | 100% | 0.001840 |
| PromptLength (40 words) | 92.0243 | 1.5251 | 45% | 50% | 100% | 0.011749 |

Both routes were exercised in each run. All selected models, scores and metadata
were reproduced from the saved prompts and router configuration. Each pass's
profiling metrics and shared evaluation report were checked against request
logs. Source hashes match after newline normalization. Both manifests report
completed and logged, with Transformers 4.57.6, Accelerate 1.12.0 and W&B 0.28.1.

Archive SHA256:
`f7a5fb16b8bcb712591c374edc49ce8cfec2740b03063cd741266caeba147152`

Raw records are under ignored runs/routed_profiling_verified/.
These checks validate integration, not final policy performance. The random
probability is not matched to a learned policy, and the length threshold was
not selected on validation. Learned-artifact GPU validation and final comparisons
remain pending. Dingwen can use benchmark.py --router learned with his trusted
artifact once generated; install both profiling and learned dependency files.

## Learned artifact integration check

Dingwen supplied 500 TRAIN labels, their metadata, a trained router.joblib,
environment information and artifact checksums. All supplied file checksums
were verified. Label IDs, prompts, subjects, references and correctness were
checked against the official training data/shared evaluator: 316/500 correct,
100% parse rate. This is label-generation accuracy, not router performance.

The supplied artifact was loaded in Colab with the routed benchmark and the
same 20 TRAIN questions. Its configured threshold was 0.5, not a frozen
validation-selected threshold. Results across three passes:

| Mean E2E (ms) | Across-pass SD (ms) | Small fraction | Accuracy | Parse rate | Mean router time (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 77.0644 | 7.6814 | 90% | 55% | 100% | 0.932246 |

Peak allocated memory was 9316755456 bytes with both models resident.
Saved metrics and evaluation reports were recomputed from request logs. The
recorded artifact hash matches Dingwen's checksum, all routing decisions obey
the saved score/threshold rule, and scores/routes agree across passes. This
audit checks saved decisions, not an independent local recomputation of sklearn
probabilities. W&B offline recording completed. TRAIN examples were used in
fitting, so these results cannot establish generalization or choose a threshold.

Artifact SHA256:
`7beb6c6e14421f6faffcf47dcc4cb9d4bbe7d723a8178d9ee79d058251303451`

Result ZIP SHA256:
`8eca691801e677b23445c28ddf1722389fb2050dfba8c8495fb48ea144494408`

Checked raw files: ignored runs/learned_profiling_verified/.
Next: Dingwen selects/freezes the threshold using validation, with profiling
support from Sirun; then compare frozen policies and matched random controls
on held-out test using the agreed hardware, residency and timing settings.
