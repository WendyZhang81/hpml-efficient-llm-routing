# Team-Only Raw Evaluation Handoff

Committed aggregates support direct reuse of the seven figures, summary tables, subject results and existing paired comparisons. They do **not** contain request IDs or individual predictions. Further evaluation needs [the complete evaluation ZIP](../../documents/experiment_artifacts/dingwen_router_evaluation_handoff_20261213.zip?raw=true), now available on this private feature branch. [Archive inventory, original ZIP downloads and verification instructions](../../documents/experiment_artifacts/README.md) include exact sizes and [SHA256 checksums](../../documents/experiment_artifacts/SHA256SUMS.txt). Keep the archives within authorized team access.

## Contents

- `recovered/final_test_002_{policy}/{policy}/` for always_small, always_large, learned, random_seed_42, random_seed_43 and random_seed_44. Each contains `manifest.json`, `summary.json`, `repetitions.json`, `requests_rep1/2/3.jsonl`, and `evaluation_rep1/2/3.json`.
- `recovered/dingwen_validation_sweep_001/`: full validation logs, candidates, selection and frozen artifact, with original checksums.
- `recovered/dingwen_frozen_router_handoff/`: frozen binary and selection/lineage metadata.
- `training/`: original TRAIN artifact, labels and metadata for the audit script.
- `derived/per_question_join.csv`: 500 aligned rows from the completed analysis, included for convenience; raw logs and the canonical evaluator remain authoritative.
- `zip_integrity.json`: original archive names/hashes and CRC results, adjacent to recovered/ for the audit CLI.
- `SHA256SUMS.json`: member checksums, excluding itself. A separate SHA256 sidecar covers the entire handoff ZIP. Original ZIPs and W&B debug logs are not nested inside it.

## Fields and ID joins

Request fields: `question_id`, `raw_output`, `parsed_answer`, `reference_answer`, `correct`, `input_tokens`, `output_tokens`, `e2e_ms`. Routed records add `selected_model`, `router_score`, `router_metadata`, and `router_latency_ms`.

Join **by question_id**, not row position alone. Official `data/mmlu_test.json` supplies `id`, `subject` and the answer. Verify common dataset/model/code hashes, generation settings, residency, completion and frozen artifact hash; reject missing, duplicate or foreign IDs. Re-score raw outputs with `evaluation.evaluate_accuracy`. The CPU audit implements these checks.

Every test pass must cover the same 500 unique IDs. Saved outputs and decisions are identical across three passes: use one correctness outcome per question for accuracy/paired comparisons and keep all passes separately for timing. Keep the three random seeds separate before computing cross-seed variability. Neither repetitions nor seeds multiply the independent-question sample size.

| Follow-up task | Required observations |
|---|---|
| Subject evaluation | Request rows joined to official subject labels |
| Learned versus Large | Their ID-aligned correctness/raw outputs |
| Learned versus random | Learned and each seed's aligned outputs/decisions |
| Correct / wrong small selection | Learned selected model and output |
| Harmful small selection | Learned chooses small; small wrong and large correct in controls |
| Avoidable large use | Learned chooses large while Always-Small is correct |
| Paired comparison | One learned/comparator correctness pair per unique question |

Observed correctness is model behavior, not objective question difficulty. A small error is not necessarily a harmful routing decision if large also fails. Counterfactual categories use the verified fixed-model outputs and are retrospective. Keep threshold 0.70; do not use these test outcomes for tuning.
