# T4 latency breakdown

We measured the first 100 questions from the fixed MMLU test split. Use the [500-question results](../results/final_test_002.md) for the main performance and accuracy comparison. This smaller run adds synchronization to isolate the stages.

![Mean latency by stage](stage_breakdown.png)

| Policy | Route | Prepare | Tokenize | Transfer | Generate | Decode and parse | Total (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always Large | 0 | 0.191 | 0.861 | 0.156 | 107.297 | 0.176 | 108.682 |
| Learned | 1.050 | 0.179 | 0.812 | 0.160 | 101.173 | 0.180 | 103.554 |
| Always Small | 0 | 0.177 | 0.838 | 0.152 | 74.111 | 0.165 | 75.443 |

All times are mean milliseconds per request. See [unrounded means](stage_means.csv) and [run metadata](stage_setup.json).

Generation took 97.7% of the learned policy's time. It routed 10 of 100 questions to the small model in each pass. All 300 decisions matched the original logs by question ID and model. Generation averaged 6.12 ms less than Always Large, while routing including prompt formatting added 1.05 ms. The full benchmark's 0.960 ms router timer excludes that formatting. These measurements alone cannot establish whether generation is compute-bound or memory-bound.

## Reproduce

Run from the repository root on a T4 with PyTorch 2.14.1+cu130. First run the frozen-router download, verification and extraction block in [the root README, Section 6.3](../README.md#63-baseline-and-optimized-runs) in the same Bash shell to set `frozen_router_path` to the verified artifact (threshold 0.70). The extracted files stay in the ignored `runs/` directory. The script checks the artifact and dataset hashes.

```bash
python -m pip install transformers==4.57.6 accelerate==1.12.0 scikit-learn==1.7.2 pandas matplotlib
PYTHONPATH=. python profiling/stage_profile.py "$frozen_router_path"
python profiling/verify_stages.py
```

Use a fresh output directory. The script refuses to overwrite runs/stage_results. The verifier checks 900 rows, stage sums, question order, routing consistency and CUDA trace markers.

## Measurement details

- Benchmark source cf1caeb. Both models stay on the GPU in FP16. Batch size is 1 with greedy decoding capped at 8 new tokens. Each model gets 10 warm-ups and one output parity check. Three passes rotate policy order.
- Prepare covers chat formatting and generation settings. Transfer and generation include CUDA synchronization. Decode and parse includes output conversion. Loading and file writes are excluded.
- We recorded one separate trace per policy on the first question to avoid profiler overhead in the table. Open runs/stage_results/large.json, learned.json and small.json in a trace viewer. The matching text files list the top operators. Raw traces stay local.

## GPU utilization check

We also sampled `nvidia-smi` at 0.2 s intervals across the same 100 test questions using [gpu_util_check.py](gpu_util_check.py) (see [gpu_util_summary.csv](gpu_util_summary.csv) and [gpu_util_samples.csv](gpu_util_samples.csv)):

- `Always Large`: 76.19% mean GPU util (92.0% max), 67.81% mean memory util, 9.153 req/s
- `Learned`: 75.69% mean GPU util (95.0% max), 66.69% mean memory util, 9.583 req/s
- `Always Small`: 57.44% mean GPU util (79.0% max), 49.47% mean memory util, 12.847 req/s

### Reproduction

```bash
python3 -m profiling.gpu_util_check "$frozen_router_path" \
  --limit 100 \
  --output runs/gpu_util_repro \
  --wandb-mode offline
```

This diagnostic uses both models resident on the GPU, 10 warm-up
requests per model, and one measured pass per policy. It is separate
from the 500-question held-out evaluation.

The GPU utilization results are also available in the
[W&B final evaluation report](https://forge.coreweave.com/wandb/ml5554-columbia-university/hpml-efficient-llm-routing/reports/HPML-Final-Evaluation-Efficient-LLM-Routing--VmlldzoxODQ0MzUzOA).
