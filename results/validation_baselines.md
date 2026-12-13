# MMLU validation baselines

Both models answered the same 200 validation questions on a Tesla T4.
Each model ran separately with 10 warm-up requests and 3 measured passes.
Accuracy was identical across all three passes for each model.

| Model | Correct | Accuracy | Mean latency per question | Peak allocated GPU memory |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct (Always Small) | 114/200 | 57.0% | 68.43 ms | 2.93 GiB |
| Qwen2.5-3B-Instruct (Always Large) | 129/200 | 64.5% | 100.78 ms | 5.82 GiB |

On this validation set, the larger model answered 15 more questions correctly
and took 32.35 ms longer per question on average.

Raw results archive: `chenyan_validation_baselines.zip`
SHA-256: `cb90b29847b7bec2c4bc1491502659ffc78e823a5c69337f08b923d7ef929b3b`
