# GPU routed SMOKE TEST (not a benchmark)

## Verified T4 integration smoke

The downloaded Colab `t4_smoke_001.zip` contains a passed report and four request
records. Local review confirmed report/JSONL equality, request-call invariants,
model/settings consistency and the official packaged notebook's SHA256. This
is validation of the supplied run artifacts, not a new local GPU execution or
independent hardware attestation. No raw result values were changed.

| Setting | Recorded value |
|---|---|
| GPU | Tesla T4 |
| PyTorch | 2.14.1+cu130 |
| CUDA | 13.0 |
| Transformers | 4.57.6 |
| Accelerate | 1.12.0 |
| dtype / batch size | float16 / 1 |
| decoding | greedy, num_beams=1, max_new_tokens=8 |
| warm-up / repetitions | 0 / 1 |
| formal_benchmark | false |

All five recorded checks passed: loaded_once_each, both_resident_fp16_cuda,
single_model_per_request, both_routers_exercised_both_models and cuda_synchronized.
Load counts are small=1, large=1; generation counts are small=2, large=2.
Both models remained resident throughout the requests.

| Memory snapshot | Allocated bytes |
|---|---:|
| after small | 3087429120 |
| after large | 9261404160 |
| both resident | 9261404160 |

Total device VRAM: 15637086208 bytes. These observations establish feasibility
for these smoke inputs, not for arbitrary context lengths or workloads.
One short-question small-model output was `A` with reference `B`; it parsed
successfully but was incorrect. That raw result is retained. Infrastructure
success does not require every answer to match its reference. No aggregate
accuracy, speedup or latency comparison is reported from this run.

## Artifact retention and integrity

Recommended commit policy: commit this compact validation record and reproduction
instructions; retain the raw zip, JSON and JSONL locally, ignored by Git. Review
this policy before committing. A shared durable artifact location should be
agreed with the team if the raw evidence must be accessible to other reviewers.

Raw local files are under `smoke_results/t4_smoke_001/`; the unchanged downloaded
archive is retained at `smoke_results/t4_smoke_001.zip`. SHA256 values:

```text
t4_smoke_001.zip
1314953085aa24562fbaf57c67aea22b8cbc89bc0a5c447a8545e212c675ad83
smoke_report.json
44139563524e8a65cf0e1ce2db587272a6bf81179de8ee721b86f11af8a48fef
requests.jsonl
4eb61b3424204a14aa8f31f6ff1b30e6b44e4a74c54b04528227eac995256fab
```

The report's model-source SHA256 is
`92025a82fd9d1b7c2d3885bea2fab9da1d28d41852bcb24e8ff2fead0b857805`.
It matches `llm_routing_baselines.ipynb` inside the integrated `0f7eb4f` upload
package. Its source cells match the local tracked notebook; the upload package
cleared saved outputs, so raw file hashes can differ from the local notebook.
Model revisions recorded by the run:

- small: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- large: `aa8e72537993ba99e69dfaafa59ed015b17504d1`

## Run in an existing CUDA runtime

For the prepared Colab upload zip, follow [COLAB.md](COLAB.md) and install
`requirements.txt`. Alternatively, copy this local repository to Chenyan's
existing CUDA runtime (changes are not pushed). The smoke script itself does not
install dependencies or replace PyTorch. From the project copy:

```bash
python3 gpu_smoke.py --output smoke_results/cuda_smoke_001
```

Use a new output directory on each attempt. Exit status 0 means the checks
passed; exit status 1 means blocked/failed, with details in `smoke_report.json`.
A no-CUDA preflight produces a report and zero model requests. It does not
silently run on CPU. Model weights may download when first loaded in CUDA.

## Scope and expected routes

There are just two distinct multiple-choice examples. The first is short
arithmetic; the second adds background text before a simple planet question.
Each example runs once under each router (four requests total):

| Router | Example | Expected selected model |
|---|---|---|
| RandomRouter, p=0.5, seed=42 | short | large |
| RandomRouter, p=0.5, seed=42 | long | small |
| PromptLengthRouter | short | small |
| PromptLengthRouter | long | large |

The word threshold 40 separates these fixtures only; it is not selected for
MMLU or final evaluation. Random routes use the first two actual random draws,
with no preview routing call. Tests verify the fixture behavior. There is no
training, dataset splitting, aggregate accuracy, speedup or performance plot.
No separate warm-up or repeated performance trial is performed.

## Resident models and memory

The script calls the unchanged `load_model("small")`, followed by
`load_model("large")`, entirely before the request loop. Both model references
remain live for all four requests and all parameters must be FP16 on CUDA:0.
The unchanged `generate_answer(item, tokenizer, model)` is called for only the
selected pair. Load attempts, route calls and per-request generation-call deltas
are logged; checks fail if either invariant is violated.

Memory snapshots, in bytes, are captured before loading, after small, after
large, with both resident, after requests, and on failure where possible:

- `allocated_bytes`: this process's live PyTorch tensor allocation.
- `incremental_allocated_bytes`: load delta from the preceding snapshot.
  After-large allocation includes small; its delta estimates the large load.
- `reserved_bytes`: this process's allocator reservation.
- `peak_allocated_bytes`: peak since the initial pre-load reset.
- `device_free_bytes` / `device_total_bytes`: device-wide memory information.

GPU name and total VRAM are recorded in `environment`. These values are a
feasibility check, not model-only memory attribution or a formal benchmark.
If loading either model or generation raises OOM, the script records the stage,
error and memory snapshot then stops. There is no quantization, device offload,
per-request unload/reload or retry. Loading failure must be reviewed before any
proposal-level change to precision or input caps.

## Timing and logs

`generation_latency_ms` wraps the entire original `generate_answer` including
chat-template formatting, tokenization and device transfer, generation, decoding,
and CUDA synchronization before and after. No independent tokenization timing
is claimed. E2E starts before question formatting and includes features, routing,
whole generation call and parsing. Model loading and log writing are excluded.

Each line of `requests.jsonl` contains `label: "SMOKE TEST"`, router, selected
model, parsed answer, router/generation/parsing/E2E timings, raw output, token
counts, reference and per-request call counters. The existing pipeline retains
per-item `correct`; this runner does not aggregate it into benchmark accuracy.
An unparseable output is saved and fails the check; there is no second-model
fallback. Output matching the reference is not required for infrastructure success.
The report includes the same request records and a final check summary. A partial
or failed report is never marked passed.

## Git hygiene

`artifacts/chenyan/` contains only original reference materials:

- `llm_routing_baselines.ipynb`
- `always_small_results.csv`, `always_small_results.json`
- `always_large_results.csv`, `always_large_results.json`
- `environment.json`, `run_manifest.json`

Keep these locally, ignored by Git. They are not required for routed inference;
`model_api.py` loads the actual definitions from the official root
`llm_routing_baselines.ipynb` added in team commit `0f7eb4f`. The redundant
compatibility shim has been removed; both runners import `model_api` directly.
Do not force-add historical reference outputs. The AST provenance test checks
the required official notebook and does not skip when local artifacts are absent. `smoke_results/` and `runs/` are ignored generated outputs.
Nothing is deleted, committed or pushed by these scripts.

## Next gate

Stage 1 smoke validation is complete. Await Mingyang's official split and
Sirun's measurement protocol. Router training label generation should wait
for those dependencies; this change does not create a replacement dataset.

Both runners now import `model_api` directly. The manifest records the official
notebook filename and SHA256. The integrated zip includes that notebook with
saved outputs cleared, and never reads `artifacts/chenyan/`.
