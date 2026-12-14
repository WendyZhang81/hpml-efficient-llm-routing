# Mingyang: final evaluation and report

This directory is self-contained and can be committed under `results/evaluation/`.
It consolidates existing verified experiment aggregates and report material.

## Reproduce tables and paired-accuracy plot

Python 3.9+; standard library only; no extra packages, model downloads, GPU,
training, or threshold tuning.

From the project root:

```bash
python results/evaluation/code/summarize_evaluation.py
```

Outputs under `generated/`:
- `summary_tables.md`: six-policy table with measurement notes.
- `final_comparison.csv`: machine-readable final metrics.
- `accuracy_paired_intervals.svg`: paired accuracy difference plot.
- `verification.json`: aggregate counts, exact paired p-values, input hashes.

Use `--data PATH --output PATH` for alternate input/output directories. The
script overwrites only its four named generated outputs. Integrity checks raise
ValueError before output creation if source aggregates are inconsistent.
No SciPy/sklearn dependency is added to the shared project.

## Report files

- `EVALUATION_FINAL.md`: readable evaluation draft.
- `evaluation_ieee.tex`: section snippet for the team's IEEE/Overleaf paper.
- `SOURCE_MAP_AND_HANDOFF.md`: claim-to-source map and integration notes.
- `data/`: four unchanged curated CSVs from Dingwen's
  `dingwen/final-router-analysis` branch.
- `reused_figures/`: original Figure 6/7 PNG/PDF exports, authored by Dingwen.
- Root-level SVG is the earlier report snapshot; `generated/` contains the
  reproducible current plot. The Markdown draft uses the generated plot.

## Attribution and verification limits

Mingyang: MMLU split/evaluation infrastructure, final evaluation consolidation,
this reproducible aggregation/plotting script and report preparation.
Dingwen: original statistical, subject and routing analyses, input CSVs, and
original Figures 1–7. The interval figure re-presents Dingwen's statistical
outputs and is not a new experiment.

The script checks subject-weighted accuracies, route counts, paired
contingency totals, and recomputes exact McNemar p-values. Confidence-interval
endpoints are reused, not independently recalculated. Raw prediction logs and
joblib files are not included or required. The 73-test project-suite result is
existing source provenance; it is not a new test run for this directory.
The script was executed successfully with these four CSV inputs in a Python
environment; local Windows Python was unavailable during preparation.

Keep threshold 0.70 frozen. Timing pass SD is not a CI. Final results describe
500 unique questions and both-model residency. Random has a validation-matched
probability, not exactly equal realized test allocations.
W&B online Dashboard organization and final team review remain separate tasks.

