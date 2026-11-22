# Dingwen: TRAIN labels and learned correctness router

This stage adds TRAIN-only label generation and a TF-IDF + Logistic Regression
router. It does not select a final routing threshold, score held-out data, run
formal latency experiments or change teammates' modules. The profiling protocol
is not yet on main; validation sweeps remain deferred.

## Installation and CPU verification

```bash
python3 -m pip install -r requirements-learned.txt
python3 -m unittest discover -s tests -v
```

The learned dependency file extends existing model requirements, pins
scikit-learn 1.7.2 and adds joblib. Stage 1 random/length routing does not import
scikit-learn. Tests train only on explicitly synthetic fixtures in temporary
folders; they do not generate real labels or fit a router on official questions.

## Real TRAIN label generation (CUDA, not run during this change)

```bash
python3 training_labels.py --output runs/router_labels/train_labels.jsonl --seed 42
```

There is intentionally no `--questions` or `--split` option. The entry point
reads only `data/mmlu_train.json` and checks its count/hash against the train
entry of the official manifest. It loads the existing small model once, then
calls the existing generation function once for each training question. It does
not load large or infer on validation/test. Settings remain FP16, batch size 1,
greedy decoding and max_new_tokens=8. CUDA is required; there is no CPU fallback.

Labels are derived by `evaluation.evaluate_accuracy`, which uses the canonical
`routing.parse_answer`. Correct answers become integer 1; wrong and unparseable
answers become 0. The formatter remains `model_api.format_question`. Records
contain question_id, subject, router_text, raw_output, small_prediction,
reference_answer, small_correct and available token counts. Only router_text,
which is the formatted question/choices without reference or prediction, is
used as a feature.

For `.json`, the file contains `{metadata, records}`. For `.jsonl`, records go
into that file and metadata into `train_labels.jsonl.metadata.json`; keep both.
Metadata records the official train hash, dataset revision/split seed, model
ID/source hash, generation settings, and real CLI generation seed/model revision.
Use a new output path on reruns; files are never intentionally overwritten.
A failed/incomplete generation does not produce a completed training artifact.
Fixed seeds/order and greedy decoding support repeatability, but do not promise
bitwise reproducibility across GPU/software environments. Raw labels are local
artifacts under ignored `runs/`, not intended for automatic commits.

## Fit and persist (after real labels are available)

```bash
python3 learned_router.py --labels runs/router_labels/train_labels.jsonl \
  --output runs/learned_router/router.joblib --seed 42 --threshold 0.5
```

0.5 is an initial configured threshold, not a validation-selected or final
latency/accuracy operating point. Fitting requires both label classes and fails
without a fallback classifier if either class is missing.

`LearnedRouter.fit` accepts a verified label envelope, not arbitrary text arrays
or a split selector. It rejects stale provenance, missing/extra/duplicate IDs,
foreign split IDs, modified prompts/subjects/references and labels inconsistent
with the shared parser/evaluator. It requires the complete official TRAIN ID
set. Validation/test files are not opened while fitting. The sklearn Pipeline
fits the TF-IDF vocabulary/IDF and classifier only on those accepted train rows.
Default features: word unigrams/bigrams, max_features=20000, lowercase. The
classifier uses liblinear, C=1, max_iter=1000 and the configured seed.

The joblib artifact contains the TF-IDF vectorizer, classifier, configured
threshold, feature/classifier settings, sklearn version, train provenance,
label hash/metadata and training seed. It contains no Qwen weights. Load only
trusted artifacts and use the recorded sklearn environment. Save/load never
refits, and probability predictions are identical within the tested environment.

## Existing routed pipeline

```python
from learned_router import LearnedRouter
router = LearnedRouter.load('runs/learned_router/router.joblib')
decision = router.route(prompt)
```

The decision is the existing RouteDecision: small if estimated
P(small_correct) >= threshold, otherwise large. Score is that probability;
metadata contains router_type, small_correct_probability and threshold. Router
latency includes TF-IDF transformation and probability prediction.

The existing CLI also accepts the artifact:

```bash
python3 run_routed.py --router learned \
  --router-artifact runs/learned_router/router.joblib \
  --output runs/learned_router/development_smoke
```

Without `--questions`, this uses the existing manual smoke examples, not MMLU
test data. The artifact controls the threshold; the learned CLI rejects a
threshold override. The same RoutedPipeline is reused: one route and one selected
LLM per request, loading outside E2E and routing overhead inside E2E. No second
pipeline, model loader, formatter, parser or accuracy evaluator was added.

## Split/phase contract

- TRAIN only: small-model training labels, TF-IDF fitting, classifier fitting.
- VALIDATION only: future threshold selection, after shared profiling is ready.
- TEST only: future final scoring after freezing the router/threshold.

No threshold selector, sweep or final-scoring command is implemented here.
The configurable threshold is not evidence that it was selected on validation.
The shared evaluator remains unchanged and general-purpose; do not call it on
held-out test predictions while developing this router. This stage neither
reads test/validation examples for fitting nor runs final held-out scoring.

References: [TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html),
[Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).
