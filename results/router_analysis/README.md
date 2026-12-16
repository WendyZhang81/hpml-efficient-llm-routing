# Final Router Analysis and Evaluation Handoff

Verified aggregates and seven figure pairs for Mingyang's Final Evaluation and IEEE report. Reuse requires no GPU, model downloads, training or threshold tuning. Threshold remains **0.70**.

## Files and direct reuse

- `router_final_analysis.md`: routing decisions, learned/random comparison, paired statistics, subjects and limitations.
- `summary_tables.md`: final six-policy table; `figure_captions.md`: captions and uncertainty notes.
- `figures/`: Figure 1 threshold/accuracy; Figure 2 threshold/latency; Figure 3 routing fractions; Figure 4 validation trade-off; Figure 5 routing decisions; Figure 6 learned/random; Figure 7 subjects. Each has 300-DPI PNG and vector PDF. Figures 1-4 preserve the original verified exports.
- `code/`: portable offline audit, plotting and report-generation scripts; no real fitting or LLM inference.
- `provenance/`: archive hashes, environment versions, original W&B source, completed verification summary, and verified summary for regenerating report text. Historical MISSING fields describe the earlier extraction before the raw archives were recovered.
- `CHECKSUMS.sha256`: checksums of this curated payload, excluding itself.
- `RAW_EVALUATION_HANDOFF.md`: separate raw files and ID-join instructions for further evaluation.

| File under data/ | Use |
|---|---|
| validation_sweep_with_sd.csv | Nine candidates, full metrics and timing pass SDs |
| validation_sweep_wandb_20261211.csv | Original W&B-derived CSV for comparison |
| validation_baseline.json | Same-protocol, both-resident validation Large control |
| final_test_metrics.csv | Six test policies: accuracy, latency, P95, SD, throughput, routing and memory |
| routing_breakdown.csv | Fixed-model correctness categories and learned decisions |
| matched_random_summary.csv | Separate seed results and small-routing correctness |
| paired_accuracy_comparisons.csv | Discordances, exact McNemar p, conservative paired CI |
| subject_metrics.csv | All 57 subjects, denominators, routing and policy accuracy |
| per_pass_metrics.csv | Validation and test timing passes, kept separate |

Accuracy/fractions use [0,1], latency/overhead use ms, throughput uses requests/s, and GiB is 2^30 bytes. Standard deviations describe timing passes unless explicitly labeled across-seed. These are aggregates: they support the existing conclusions but cannot reconstruct arbitrary request-ID joins or individual errors. Use the [public raw handoff and original archives](../../documents/experiment_artifacts/README.md) on `main` for those tasks. The [root README](../../README.md#63-baseline-and-optimized-runs) provides verified frozen-router extraction commands and the benchmark artifact path.

## Verified conclusions

- Frozen threshold 0.70, validation_selected; frozen SHA256 `857d36bdf7166a9d79ab4b93bcc1e23991eca15b82fa65732ddce3ea027b1864`.
- Validation accuracy: learned 65.0%, Always-Large 64.5%. Mean E2E: 101.625 versus 99.301 ms; learned is **2.34% slower**. Selection chooses the fastest accuracy-eligible candidate, not necessarily one faster than router-free Large.
- Test accuracy: learned 66.8%, Large 66.6%. Mean E2E: 108.279 versus 114.403 ms; **observed 5.35% reduction**.
- Learned small routing: 41/500 (8.2%); correct among those: 33/41 (80.49%).
- Learned versus Large: 5 paired wins, 4 losses, exact McNemar p=1.0; conservative paired-difference interval [-1.968, +2.357] percentage points.
- Random p_small=0.075 was fixed on validation; seeds 42/43/44 have different realized test budgets.

No significant accuracy improvement, equivalence, stable speedup or causal speedup is established. Repeated passes and random seeds share the same 500 questions; they do not create additional independent accuracy samples.

## Validation performed

Eight archive CRCs and safe extraction checks passed. Six test archive SHA256 values match `results/final_test_002.md`; 117 internal handoff/sweep checksums pass. The frozen binary, TRAIN lineage, selection and final learned manifest agree. All 16 runs were audited against official IDs, evaluator reports, per-pass records and aggregate means/SDs. Selected-model outputs match fixed controls. Frozen CPU probabilities reproduce logged scores. The previous validation CSV matches raw data and the final metrics match the committed report. Memory summaries were checked against saved repetition records, not remeasured. Source hashes were verified because ZIP-run Git commits are null. Original development protocol labels remain unchanged.

## Reproduce without raw logs

From the repository root, choose new output directories:

```bash
python results/router_analysis/code/plot_routing.py --data results/router_analysis/data --output output/router_figures
python results/router_analysis/code/write_report.py --data results/router_analysis/data --output output/router_text
python results/router_analysis/code/plot_validation_sweep.py --output output/validation_figures
```

The validation script defaults to the committed W&B snapshot. Its source-based exports preserve the historical measurements; the completed raw-data audit is recorded separately. Report regeneration uses only compact committed aggregates. No network or GPU is needed.

The validated plotting environment is Matplotlib 3.7.2, NumPy 1.24.3 and Pillow 9.4.0. The separate CPU audit environment uses Python 3.11, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.7.2, joblib 1.6.0 and packaging. Keep these recorded environments separate to avoid mixing older plotting binaries with NumPy 2.x. Exact versions are in provenance/analysis_environment.json. Shared project requirements are unchanged.

## Recompute with the separate raw handoff

After downloading the [complete evaluation handoff](../../documents/experiment_artifacts/dingwen_router_evaluation_handoff_20261213.zip?raw=true), verifying its [SHA256](../../documents/experiment_artifacts/SHA256SUMS.txt), and extracting it into `team-handoff/`, run:

```bash
python results/router_analysis/code/analyze_routing.py --project . --recovered team-handoff/recovered --training team-handoff/training --output output/router_reaudit
```

The historical validation CSV is found relative to the script by default; `--validation-csv` can override it. Use normal Python, not `python -O`, so integrity assertions remain active. Outputs must be new directories. The audit reads saved data and makes CPU-only frozen probability predictions; it does not fit or call an LLM. Newly generated per-question joins remain local.

The complete main CPU suite is `python -m unittest discover -s tests -v`; 73 tests passed on this branch. Existing synthetic training fixtures are not real-data retraining.

## Submission boundary

This directory contains the curated analysis. The separately reviewed, unchanged [experiment ZIPs and evaluation handoff](../../documents/experiment_artifacts/README.md) are now available under `documents/experiment_artifacts/` on public `main`. Raw logs, frozen joblib artifacts and the prepared per-question join are distributed inside those archives. Extracted working directories and newly generated joins remain local. See [RAW_EVALUATION_HANDOFF.md](RAW_EVALUATION_HANDOFF.md) for file requirements, fields, checksum checks and ID joins.
