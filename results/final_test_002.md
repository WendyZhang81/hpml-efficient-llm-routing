# Held-out MMLU subset: final_test_002

Final evaluation uses the fixed 500-question project test subset. The learned threshold was frozen at 0.70 using validation. Random uses validation-matched p_small=0.075 and preselected seeds 42, 43, 44; it is not an exact test routing-budget match. No settings were changed using test outcomes.

All six runs used Tesla T4, FP16, batch size 1, greedy decoding, max_new_tokens=8, both models resident, 10 warm-ups per loaded model and 3 measured passes. Environment: Python 3.13.16, PyTorch 2.14.1+cu130, Transformers 4.57.6, Accelerate 1.12.0, W&B 0.28.1. Code: cf1caeb. W&B was offline.

| Policy | Accuracy | E2E mean (ms) | Pass SD (ms) | Requests/s | Peak allocated GiB | Small fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| learned | 66.80% | 108.279 | 5.022 | 9.249 | 8.724 | 8.2% |
| always_large | 66.60% | 114.403 | 4.269 | 8.749 | 8.748 | 0.0% |
| always_small | 58.20% | 74.205 | 0.354 | 13.476 | 8.724 | 100.0% |
| random_seed_42 | 66.40% | 112.588 | 1.183 | 8.883 | 8.748 | 7.0% |
| random_seed_43 | 66.00% | 113.814 | 2.125 | 8.788 | 8.748 | 7.6% |
| random_seed_44 | 66.40% | 112.833 | 2.122 | 8.865 | 8.748 | 10.8% |

Random across-seed mean accuracy: 66.27%; mean latency: 113.078 ms. Seed variation and within-seed timing repetitions are distinct; the nine passes are not nine independent random policies.

## Interpretation

Learned answered 334/500 versus Always Large 333/500, a one-question difference, not evidence of a reliable accuracy improvement. Observed mean latency was 5.35% lower (speed ratio 1.057x). The sequential run order and Colab/runtime variability limit causal and statistical speedup claims. Do not generalize these figures to full MMLU or other hardware.

Both-model residency explains the similar allocated memory. These are resident-controls, not standalone model memory requirements. The random policies have different realized test fractions (7.0%, 7.6%, 10.8%); learned uses 8.2%. Do not claim exactly matched test compute budgets.

## Audit and reproducibility

All six archived run manifests record the same model checkpoint revisions:

| Model | Hugging Face revision |
| --- | --- |
| Qwen/Qwen2.5-1.5B-Instruct | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Qwen/Qwen2.5-3B-Instruct | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |

The default notebook loader resolves the model IDs without specifying a
revision. For a revision-pinned rerun, pass the corresponding revision to
both the model and tokenizer loaders and confirm the model revisions in
the new benchmark manifest.

All six archives were checked: matching hardware/software/data/generation settings, completed offline logging, three repetitions, shared evaluator reports recomputed from 500 question IDs, per-pass latency/throughput/accuracy recomputed, selected aggregate means checked, and random route sequences reproduced from the recorded seeds. Raw files are retained under ignored runs/final_test_002_received/.

The runner retains formal_benchmark=false and a development protocol label in its manifest. This report identifies the run as the pre-agreed held-out evaluation; original manifests were preserved without retroactive edits.

An earlier final_test_001 was interrupted by a Colab reset and its raw artifacts were lost. Known prior console summaries: learned 66.8%, 109.435 ms; Always Large 66.6%, 115.222 ms. The complete final_test_002 was rerun with unchanged settings to restore raw records, not to select a favorable outcome.

## Archive SHA256

- final_test_002_learned.zip: `0d66c144daaba1dff1b5071220d361784e2f1c63978691610101243e258be8b1`
- final_test_002_always_large.zip: `3f59adcf3a399acf6a166f137c6e45bbdb1b88a9cfc9aef44d660d94719f3ef5`
- final_test_002_always_small.zip: `014bf9a381c90888976c27df80c7802d8c84c1ad11b2a95a44df05b13a929ea6`
- final_test_002_random_seed_42.zip: `64b9f742a7ac75491a8727e1737bc8e0230e6238765febd627573774db6d255f`
- final_test_002_random_seed_43.zip: `2ede62728f1f45a5d068c03e4209614e25d3ad12e8c986a1015c510602884da5`
- final_test_002_random_seed_44.zip: `70ebe22f7eabfdd6a2051654d9a42a3caa9f9e9ac2b369a7688bdcb84b281f10`

## Supplemental GPU Utilization Profiling

GPU utilization measurements were collected separately from the
500-question held-out evaluation.

See the [W&B final evaluation report](https://forge.coreweave.com/wandb/ml5554-columbia-university/hpml-efficient-llm-routing/reports/HPML-Final-Evaluation-Efficient-LLM-Routing--VmlldzoxODQ0MzUzOA)
for supplemental GPU utilization measurements.
