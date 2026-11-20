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

1. Integrate Mingyang's official splits and shared prompt/parser/evaluator.
2. Validate both-resident controls and router timing when routing is integrated.
3. Resolve W&B registration/team access and verify online synchronization.
4. Freeze the agreed protocol and environment before Chenyan's formal baselines.
