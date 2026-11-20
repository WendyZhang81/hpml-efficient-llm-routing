# MMLU data and evaluation

## Project splits

Run `pip install datasets`, then `python prepare_mmlu.py` to reproduce the
files in `data/`. The script pins `cais/mmlu` to revision
`c30699e8356da336a370243923dbaf21066bb9fe` with seed 42.

| Project split | Count | Original MMLU source | Intended use |
| --- | ---: | --- | --- |
| train | 500 | dev + validation | Small-model correctness labels; train router |
| validation | 200 | dev + validation | Select routing threshold |
| test | 500 | test | Final evaluation after threshold is frozen |

All three project splits cover 57 subjects. The script removes duplicate
question content, excludes original dev/validation questions from the test
candidate pool, and checks that the project splits do not overlap.
`data/mmlu_manifest.json` records counts, subject distributions and SHA256
hashes. Each question uses `id`, `question`, `choices`, `correct_answer`,
`subject`, `source_split` and `source_index`.

These are project-specific MMLU subsets. Accuracy on 500 test questions
should be reported as accuracy on this held-out subset, not the full MMLU test.

## Shared evaluation contract

`evaluation.build_prompt` is the official `model_api.format_question` function.
It formats the question and four choices without including `correct_answer`.
The official model API supplies the system instruction and chat template.

`evaluation.parse_answer` is the same parser used by `routing.py`. It accepts
a single A–D letter, optionally followed by a period. Other outputs return
`None`, count as incorrect, and lower the reported parse rate. Keep this rule
fixed across always-small, always-large, and routed runs.

`evaluate_accuracy(questions, predictions)` requires exactly one prediction
per question. It uses the question file as the authoritative answer, rejects
missing or duplicate predictions and reference mismatches, and returns overall
accuracy, parse rate, per-subject accuracy and per-question records.

## Evaluate result files

The CLI accepts Chenyan's baseline JSON (`{"results": [...]}`) and Dingwen's
routed `requests.jsonl`:

```bash
python evaluation.py \
  --questions data/mmlu_validation.json \
  --predictions baseline_results/RUN_ID/always_small_results.json \
  --output runs/accuracy/small_validation.json

python evaluation.py \
  --questions data/mmlu_validation.json \
  --predictions runs/random_run/requests.jsonl \
  --output runs/accuracy/random_validation.json
```

Use the same question file for each comparison. Use train to generate router
training labels, validation to select and freeze the threshold, then evaluate
the frozen router and matched baselines on test.