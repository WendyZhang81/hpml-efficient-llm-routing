# Colab T4: four-request GPU SMOKE TEST

Select **Runtime -> Change runtime type -> T4 GPU** in a new Google Colab
runtime before these steps. This package contains source only; no weights,
archived results, secrets or Git history. Internet access is required to install
dependencies and download the two public Qwen models. A real T4 integration
smoke run has passed; its downloaded artifact was locally checked. See
[GPU_SMOKE.md](GPU_SMOKE.md) for the validation summary and hashes.

## 1. Upload the project zip

Upload `hpml-router-colab-integrated-0f7eb4f.zip` using the Colab Files panel to `/content/`.

## 2. Extract and enter the folder (one Colab cell)

```python
!unzip -q /content/hpml-router-colab-integrated-0f7eb4f.zip -d /content
%cd /content/hpml-efficient-llm-routing
```

## 3. Install dependencies (one Colab cell)

```python
%pip install -r requirements.txt
```

Do not add `--upgrade` or `--force-reinstall`. The supported preinstalled CUDA
PyTorch satisfies the torch range and is retained. Transformers and Accelerate
are pinned, avoiding an unreviewed major-version upgrade. In a fresh runtime,
the next command launches a separate Python process, so it sees the installed
packages without needing notebook imports. This requirements file targets Colab;
it is not a general CUDA PyTorch installer for an empty Linux machine.

## 4. Run one smoke-test command (one Colab cell)

```python
!python gpu_smoke.py --output smoke_results/t4_smoke_001
```

Each attempt needs a new output path. Downloads and loading happen before the
four requests. No other cells, notebook variables, dataset files, saved labels
or historical reference artifacts are required. The official root
`llm_routing_baselines.ipynb` is included and required: `model_api.py` loads its
actual function definitions without executing the notebook's run/setup cells.
Both runners use `model_api` directly; the redundant compatibility shim is removed.

A successful report contains `label: "SMOKE TEST"`, `status: "passed"`,
`stage: "completed"`, the GPU name/total VRAM/software versions, load counts
`small=1, large=1`, memory snapshots after each load and with both resident,
four request records, and all five `checks` values true. The routes in order
are random/large, random/small, length/small, length/large. Every record has
`route_calls=1`, a generation-call delta totaling 1, a parsed A-D answer and
router/generation/parsing/E2E wall times. Generation totals are small=2, large=2.
No particular model answer or latency value is guaranteed.

The following files are produced in the output directory:

- `smoke_report.json`: environment, memory, configuration, checks and requests.
- `requests.jsonl`: one structured record per completed request.

On failure the command exits nonzero and preserves the report, failure stage
and available memory information. Preflight failure can have no request file.
On OOM it stops without quantization, model changes, offloading or request-level
reloads. On parsing failure it preserves raw output and stops without fallback.
Download the report and JSONL through the Files panel for review.

FP16, batch size 1, greedy decoding and max_new_tokens=8 remain unchanged.
Both models load outside the request loop and stay resident. CUDA synchronization
wraps the existing generation function. `generation_latency_ms` includes its
chat formatting, tokenization, generation and decoding, plus synchronization.
E2E additionally includes routing/features and parsing; it excludes loading.
These are cold smoke measurements, not a benchmark or a speedup claim.

Keep raw artifacts from each actual GPU run. A passing smoke run is specific
to its runtime, model revisions and inputs; it is not a performance benchmark.
The zip is integrated with team commit `0f7eb4f`; old results and saved notebook
outputs are excluded. No final split, learned router or formal evaluation is
part of this run.

Dependency references: [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct),
[Transformers 4.57.6](https://pypi.org/project/transformers/4.57.6/),
[Accelerate 1.12.0](https://pypi.org/project/accelerate/1.12.0/).

## Download a completed run

After the smoke command finishes, use this optional Colab cell to package the
unchanged output directory and download it:

```python
import shutil
from google.colab import files
archive = shutil.make_archive('/content/t4_smoke_001', 'zip',
                              root_dir='/content/hpml-efficient-llm-routing',
                              base_dir='smoke_results/t4_smoke_001')
files.download(archive)
```

Keep the downloaded raw files in ignored `smoke_results/`. Commit only a reviewed
compact validation summary and artifact hashes, not repeated raw outputs.
