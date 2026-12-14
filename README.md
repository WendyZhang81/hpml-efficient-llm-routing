# HPML Final Project: Efficient LLM Routing Between Small and Large Models

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University  
> **Semester:** Fall 2026  
> **Instructor:** Dr. Kaoutar El Maghraoui  
> **Final deadline:** December 18, 2026, 11:59 pm ET

**Working team README — integration in progress.** This README is being prepared on `dingwen/final-router-analysis`. Router implementation, archived results, and analysis are available here. Named TODOs below identify material each member still needs to add or review; they do not imply that the corresponding technical work has not been done. Do not treat this document as a completed submission while TODOs remain.

## Team Information

- **Team ID:** TODO — all members: confirm the signup-sheet ID; do not guess it.
- **Members and README review responsibilities:**
  - **Chenyan Zhao (cz3000, GitHub: TODO — Chenyan):** motivation, model implementation, and baseline review.
  - **Dingwen Zhang (dz2616, GitHub: [@WendyZhang81](https://github.com/WendyZhang81)):** router design/integration, training, threshold selection, and routing analysis.
  - **Mingyang Li (ml5554, GitHub: TODO — Mingyang):** data splits, evaluation protocol, unified result tables, statistics, and dashboard.
  - **Sirun Wang (sw4249, GitHub: TODO — Sirun):** profiling, bottleneck diagnosis, timing/memory analysis, and performance limitations.

### Contribution Statements

Each member must review and finalize their own 2–4 sentence statement, naming their actual work, files/artifacts, and workflow steps.

- **Chenyan Zhao:** TODO — Chenyan: add your own contribution statement and supporting files/artifacts.
- **Dingwen Zhang — draft for personal review:** I implemented and integrated the TF-IDF logistic regression router, including training-label generation, validation threshold selection, and frozen-router evaluation. I analyzed routing decisions and comparisons with validation-matched random policies, and prepared the corresponding figures and experiment artifacts. My implementation and analysis are documented in `learned_router.py`, `training_labels.py`, `threshold_sweep.py`, and `results/router_analysis/`; I led the router portions of the hypothesis, optimization, re-measurement, and validation workflow. I also contributed the router methodology and routing-analysis sections of the final report.
- **Mingyang Li:** TODO — Mingyang: add your own contribution statement and supporting files/artifacts.
- **Sirun Wang:** TODO — Sirun: add your own contribution statement and supporting files/artifacts.

## Submission Links

| Item | Link / status | Final check owner |
| --- | --- | --- |
| GitHub repository | [hpml-efficient-llm-routing](https://github.com/WendyZhang81/hpml-efficient-llm-routing) — currently private when checked for this README update | All: make public by the deadline and verify logged-out access |
| Working README | [README on dingwen/final-router-analysis](https://github.com/WendyZhang81/hpml-efficient-llm-routing/blob/dingwen/final-router-analysis/README.md) | All: review on this branch; coordinate final integration into main |
| Experiment-tracking dashboard | [Recorded learned run](https://wandb.ai/ml5554-columbia-university/hpml-efficient-llm-routing/runs/c8emniiv) — real archived source URL; current public access and coverage of all runs are not verified | Mingyang: add the final public comparison view and verify access |
| Final report | TODO — all: add `deliverables/Team<ID>_HPML_Final_Report.pdf` after the reviewed PDF is ready | All |
| Final presentation | TODO — all: add `deliverables/Team<ID>_HPML_Final_Presentation.pptx` or `.pdf` | All |

The report and presentation in `deliverables/` must be identical to the files uploaded to CourseWorks. One member submits for the whole team. The repository-root README is part of the GitHub deliverable, not a separate individual CourseWorks upload.

## 1. Problem Statement

We investigate whether request-level selection between two local language models can reduce mean end-to-end inference latency while meeting a validation accuracy constraint. Always-Large is the primary routed-system control; Always-Small characterizes the smaller model's latency/accuracy trade-off. The optimization targets **inference**: the language models are not fine-tuned, and only the lightweight router is trained. A three-percentage-point validation accuracy allowance is a selection rule, not a claim of statistical equivalence.

**TODO — Chenyan:** review the motivation against the proposal/midpoint report and add the intended deployment/workload context. **TODO — Sirun:** supply the profiler-supported bottleneck diagnosis in Section 3.

## 2. Model and Setup

| Component | Verified configuration / evidence |
| --- | --- |
| Small model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Large model | `Qwen/Qwen2.5-3B-Instruct` |
| Model implementation | Root `llm_routing_baselines.ipynb`, accessed by the thin `model_api.py` bridge |
| Dataset | Fixed project subsets of `cais/mmlu`: 500 train / 200 validation / 500 held-out test questions, covering 57 subjects, split seed 42 |
| Dataset revision | `c30699e8356da336a370243923dbaf21066bb9fe`; counts and file hashes in [mmlu_manifest.json](data/mmlu_manifest.json) |
| Recorded final-run hardware | One Tesla T4 |
| Inference | FP16, CUDA, batch size 1, greedy decoding, `max_new_tokens=8`, `num_beams=1` |
| Residency | Both models resident for all six final-test policies, including fixed-model controls; loading excluded from request E2E |
| Timing | Ten warm-ups per loaded model; three measured passes; router-only warm-ups for routed runs |
| Router | TRAIN-only TF-IDF + logistic regression; frozen validation-selected threshold 0.70 |

**Recorded software, not a newly validated installation recipe:** final-run manifests record Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6, Accelerate 1.12.0, and W&B 0.28.1. The router training metadata records scikit-learn 1.7.2. See [final results](results/final_test_002.md) and the archived manifests for provenance. Do not infer unrecorded driver or profiler versions.

**TODO — Chenyan:** verify model-source citations, revisions, notebook implementation changes, and model setup. **TODO — Mingyang:** finalize data provenance/license and split/evaluator descriptions. **TODO — Sirun + Chenyan:** provide the complete pinned environment used for the reported results; current requirement ranges are not a full lockfile.

## 3. Baseline, Bottleneck and Optimizations

### Baseline and measurement

Always-Small and Always-Large invoke the respective fixed model without a router. The same-residency Always-Large control is used for router latency comparisons. Chenyan's separate [validation baseline report](results/validation_baselines.md) measures models loaded separately; its 100.78 ms Large result must not replace the sweep's both-resident 99.301 ms validation control.

### Bottleneck diagnosis

**TODO — Sirun:** add the actual profiling tool/version, trace or screenshot path, dominant stages and measured values, and the evidence supporting the bottleneck classification. Explain how the diagnosis motivated the optimization. The request timer alone does not establish compute- or memory-boundedness. Do not invent GPU utilization or bandwidth figures.

### Learned-router design

Training labels indicate whether the small model's parsed answer matches the reference answer; wrong/unparseable outputs are labeled 0. Inputs contain the formatted question and choices, without references, predictions, or correctness labels. A TRAIN-only TF-IDF vocabulary uses lowercase word unigrams/bigrams and at most 20,000 features. Logistic regression uses liblinear, C=1, max_iter=1000, and seed 42. Small is selected when its estimated correctness score is at least the threshold; otherwise large is selected. Only one language model is invoked per request.

Nine thresholds from 0.10 to 0.90 are compared on validation. Eligible candidates achieve at least 61.5% accuracy, within three percentage points of Always-Large's 64.5%. Selection minimizes candidate mean E2E latency, with lower-threshold tie-breaking. Threshold **0.70** is frozen without refitting or test-driven changes. The selection rule does not require a latency gain over router-free Large.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Sending selected small-correct requests to the smaller model may offset routing overhead. | TF-IDF logistic regression with validation-selected threshold 0.70 | Potentially lower mean request latency while satisfying the validation accuracy constraint; no numerical speedup assumed | Validation mean latency is 2.34% higher than the control; test mean latency is an observed 5.35% lower. See Section 4. |

Implementation and selection details: [LEARNED_ROUTER.md](LEARNED_ROUTER.md), [THRESHOLD_SWEEP.md](THRESHOLD_SWEEP.md), [router analysis](results/router_analysis/router_final_analysis.md).

## 4. Results Summary

**Owner — Mingyang:** maintain one unified results table; review these existing values against the final team evaluation and dashboard. These are project-subset scores, not full-MMLU results.

### Held-out test: 500 unique questions

| Policy | Accuracy | Small fraction | Mean E2E ± timing-pass SD (ms) | Requests/s, mean across passes |
| --- | ---: | ---: | ---: | ---: |
| Always-Small | 58.2% | 100.0% | 74.205 ± 0.354 | 13.476 |
| Always-Large | 66.6% | 0.0% | 114.403 ± 4.269 | 8.749 |
| Learned, threshold 0.70 | 66.8% | 8.2% | 108.279 ± 5.022 | 9.249 |
| Random, seed 42 | 66.4% | 7.0% | 112.588 ± 1.183 | 8.883 |
| Random, seed 43 | 66.0% | 7.6% | 113.814 ± 2.125 | 8.788 |
| Random, seed 44 | 66.4% | 10.8% | 112.833 ± 2.122 | 8.865 |

**Sources:** [final_test_metrics.csv](results/router_analysis/data/final_test_metrics.csv), [per-pass metrics](results/router_analysis/data/per_pass_metrics.csv), and [held-out result report](results/final_test_002.md). Each policy's three passes repeat the same 500 questions; they are not 1,500 independent accuracy examples. Requests/s is serial service rate, not concurrent load-test throughput.

### Validation: 200 unique questions

| Policy | Accuracy | Mean E2E ± timing-pass SD (ms) |
| --- | ---: | ---: |
| Always-Large, both resident | 64.5% | 99.301 ± 1.987 |
| Learned, threshold 0.70 | 65.0% | 101.625 ± 1.023 |

**Sources:** [validation baseline](results/router_analysis/data/validation_baseline.json) and [validation sweep](results/router_analysis/data/validation_sweep_with_sd.csv). Threshold 0.70 is the fastest eligible router candidate, but is **2.34% slower** than the router-free control.

**Measurement method:** E2E includes prompt/features/routing when enabled, tokenization, generation, decoding, trailing CUDA synchronization, and parsing. The initial CUDA drain, model loading, warm-up, logging, and result writing are excluded. Latencies are means of three pass statistics; the SD is their sample SD, not a confidence interval. Detailed boundaries are in [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md).

**Headline:** On the fixed held-out subset, learned routing records 66.8% accuracy versus 66.6% for Always-Large and an observed 5.35% lower mean E2E latency. Validation is 2.34% slower. These observations establish neither significant accuracy improvement nor equivalence, stable acceleration, or causal speedup.

**TODO — Mingyang + Sirun:** decide whether to add p50/P95 and memory rows using consistent definitions and recorded evidence. Never label the mean E2E values above as p50. **TODO — Sirun:** integrate the stage-level performance breakdown and profiler-supported explanation.

## 5. Repository Structure

The current branch uses root-level Python modules; it does not yet contain template-example `src/`, `scripts/`, or `configs/` directories.

```text
.
├── README.md
├── requirements.txt
├── requirements-learned.txt
├── requirements-profiling.txt
├── llm_routing_baselines.ipynb       # official model implementation
├── model_api.py                     # notebook API bridge
├── routing.py / run_routed.py       # routing pipeline and smoke CLI
├── training_labels.py / learned_router.py
├── threshold_sweep.py
├── benchmark.py / evaluation.py
├── prepare_mmlu.py
├── data/                            # fixed splits and manifest
├── tests/                           # CPU suite using synthetic/fake model fixtures
├── results/
│   ├── final_test_002.md
│   ├── validation_baselines.md
│   └── router_analysis/             # summaries, seven figures, audit/plot scripts
└── documents/experiment_artifacts/  # original ZIPs, handoff, checksums/notices
```

**TODO — all:** add final report/presentation under `deliverables/`, choose/add the project LICENSE, and reconcile the required `configs/`, `scripts/`, and `src/` reproducibility organization with the teacher's submission instructions. Do not claim absent directories or a license already exist.

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone --branch dingwen/final-router-analysis https://github.com/WendyZhang81/hpml-efficient-llm-routing.git
cd hpml-efficient-llm-routing
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-learned.txt -r requirements-profiling.txt
```

This branch is currently private and requires repository access. These requirement files describe the existing implementation; they are not a complete lock of all archived environments. The GPU workflow requires a suitable CUDA runtime and model downloads. The historical run software and the separate plotting/audit environments must not be conflated.

**TODO — Chenyan + Sirun:** finalize the validated pinned environment, installation prerequisites and memory requirements. **TODO — Mingyang:** pin the dataset-regeneration dependency if regeneration is part of the final quickstart.

### 6.2 Data

The fixed project JSON subsets and manifest are tracked under `data/`. [MMLU_EVALUATION.md](MMLU_EVALUATION.md) documents the pinned dataset revision, split seed, deduplication/disjointness checks, question schema and shared parser. `prepare_mmlu.py` is the existing regeneration entry point; use the finalized dataset environment before regenerating files. TRAIN fits the router, VALIDATION selects thresholds, and TEST evaluates only after freezing.

**TODO — Mingyang:** finish the data/license/source instructions, confirm canonical versus serialized-run hash meanings, and provide the finalized data reproduction command with pinned dependencies.

### 6.3 Baseline and optimized-run entry points

The official model functions are `load_model`, `generate_answer`, `format_question`, and `check_environment` in the root notebook. `model_api.py` extracts the named configuration/functions without running notebook installation, baseline loops, or model loading at import. Both models load once outside the request loop, remain resident, and each routed request invokes exactly one selected model. There is no fallback second LLM call or per-request reload.

- [GPU_SMOKE.md](GPU_SMOKE.md) and [COLAB.md](COLAB.md): model and router smoke checks. These are not formal benchmark scores.
- [LEARNED_ROUTER.md](LEARNED_ROUTER.md): completed TRAIN-only labels, fitting, persistence and frozen-artifact use.
- [THRESHOLD_SWEEP.md](THRESHOLD_SWEEP.md): validation candidates, selection and freezing workflow. Historical GPU steps document the completed workflow; no rerun is needed to reuse results.
- [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) and [PROFILING_VALIDATION.md](PROFILING_VALIDATION.md): shared timing harness and development validation. Historical pending-status text in these documents is superseded for selection/test status by the final results and archived evidence; original protocol labels remain unchanged.

**TODO — Chenyan + Sirun:** provide exact final baseline and frozen optimized benchmark commands, artifact paths and expected outputs. These must use same-residency controls and the frozen 0.70 artifact. Do not substitute smoke defaults or repeat threshold selection using test outcomes.

### 6.4 Evaluation and CPU checks

`evaluation.py` reuses the official prompt formatter and canonical `routing.parse_answer`. The parser accepts a single A–D letter, optionally followed by a period; other outputs are incorrect. Evaluation requires one prediction per unique question and checks missing/duplicate IDs and reference consistency. See [MMLU_EVALUATION.md](MMLU_EVALUATION.md) for saved-file examples.

```bash
python -m unittest discover -s tests -v
```

These are CPU checks with synthetic/fake model fixtures, not new real-model experiments. The analysis branch's prior record reports 73 passing tests; the README update itself did not rerun or claim a new test result.

**TODO — Mingyang:** add the exact final saved-result evaluation command and expected output files for the team quickstart.

### 6.5 Profiling

`benchmark.py` is the shared harness. Both-model residency, request E2E boundaries, warm-ups, repetition aggregation, allocator peaks and W&B-after-measurement behavior are documented in [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md). `run_routed.py` remains a smoke runner and must not replace the benchmark harness for final comparisons.

**TODO — Sirun:** provide final profiler commands, actual tool/version, trace paths, and a before/after example. Distinguish full selected-generation-function timing from any separately measured stages. Add GPU utilization only if a saved log supports it.

### 6.6 Quickstart: regenerate the archived headline result and figures

This CPU-only path reproduces displays of the **saved measurements**, not a fresh GPU benchmark. Use a separate plotting environment: the recorded plotting versions are Python 3.11, Matplotlib 3.7.2, NumPy 1.24.3 and Pillow 9.4.0. See [analysis README](results/router_analysis/README.md) and [recorded analysis environment](results/router_analysis/provenance/analysis_environment.json).

From the repository root, after preparing that environment, choose new output directories:

```bash
python results/router_analysis/code/write_report.py --data results/router_analysis/data --output output/router_text
python results/router_analysis/code/plot_routing.py --data results/router_analysis/data --output output/router_figures
python results/router_analysis/code/plot_validation_sweep.py --output output/validation_figures
```

The generated text and figures should reflect the stored test means 108.279/114.403 ms (learned/Always-Large), the validation slowdown, and the routing breakdown. No GPU, language-model inference, training, or threshold reselection is needed.

**Archived artifacts:** [experiment archive README](documents/experiment_artifacts/README.md) lists the complete evaluation handoff, frozen router, training lineage, validation sweep, six test ZIPs, and [SHA256 checksums](documents/experiment_artifacts/SHA256SUMS.txt). These archives are tracked here; extracted working directories and new per-question joins remain local. No model weights are included. The frozen router SHA256 is:

```text
857d36bdf7166a9d79ab4b93bcc1e23991eca15b82fa65732ddce3ea027b1864
```

For raw-log re-auditing, follow [RAW_EVALUATION_HANDOFF.md](results/router_analysis/RAW_EVALUATION_HANDOFF.md) and the separate CPU-audit environment in the [analysis README](results/router_analysis/README.md). Keep it separate from the older plotting environment. Join by question ID and avoid counting duplicate archive copies as additional experiments.

**TODO — all:** finalize an end-to-end fresh-experiment quickstart and expected runtime on the reported hardware if required by the submission review. The archive quickstart above is explicitly not a claim of fresh timing reproduction.

## 7. Experiment Tracking

- **Platform:** Weights & Biases; final-run manifests record offline tracking.
- **Recorded learned run:** [c8emniiv](https://wandb.ai/ml5554-columbia-university/hpml-efficient-llm-routing/runs/c8emniiv), sourced from [archived W&B provenance](results/router_analysis/provenance/wandb_learned_run.json).
- **Final public dashboard / comparison view:** TODO — Mingyang.
- **Baseline and optimized tags:** TODO — Mingyang: document actual tags after checking the runs.
- **Public-access check:** TODO — Mingyang: verify logged-out/incognito access and ensure the reported runs/configurations, sweep and available system metrics are included.

If a public dashboard cannot be provided, follow the teacher's static-export option under `results/dashboard/`; that directory has not yet been added on this branch. Do not invent missing utilization or training curves; document what was actually recorded and what remains unavailable.

## 8. Correctness, Trade-offs and Observations

**Correctness check:** All policies use the same 500 held-out questions, shared evaluator and aligned request IDs. Repeated passes retain identical answers/decisions. The primary learned-versus-Large comparison has five learned-only wins and four Large-only wins; the two-sided exact McNemar test gives p=1.000. This does not demonstrate accuracy improvement, equivalence, or non-inferiority. See [paired_accuracy_comparisons.csv](results/router_analysis/data/paired_accuracy_comparisons.csv).

- **Selection versus coverage:** Learned selects small for 41/500 questions (8.2%), with 33/41 correct (80.49%). Selected-small correctness is descriptively higher than Always-Small's 58.2% across all questions; this does not establish generalization or objective difficulty.
- **Retrospective opportunities:** Of 46 small-only-correct questions, learned selects small for five. Among 459 large-routed questions, fixed small-model predictions are correct on 258. These outcome categories are unavailable at routing time.
- **Random comparison:** Random probability 0.075 is fixed from validation. Seeds 42/43/44 select small 35/38/54 times with selected-small correctness 54.29%/57.89%/62.96%. Test budgets are not exactly matched. Exploratory paired p-values versus those seeds are 0.804/0.454/0.832, without multiplicity adjustment; no significant advantage is claimed.
- **Target and performance trade-offs:** The classifier predicts small correctness rather than relative utility. The learned test run records approximately 0.960 ms mean router time inside E2E, and both models remain resident. This study does not demonstrate removal of the large model's memory footprint.
- **What did not meet the hoped-for outcome:** The selected validation router is slower than the same-protocol router-free control. Test latency is lower in the archived runs, but sequential separate policy runs and three passes do not isolate the cause or establish stable/causal acceleration. Runtime drift and workload composition are possibilities, not demonstrated explanations.
- **Scope/provenance limits:** Results concern the fixed subset, two models and recorded T4 setup. Test subjects contain only eight or nine questions each. Manifests retain `formal_benchmark=false`, `sirun-development-v1`, and null run Git commits; source hashes and archives provide provenance without fabricating missing run commit metadata.

Sources and detailed counts: [router analysis](results/router_analysis/router_final_analysis.md), [routing breakdown](results/router_analysis/data/routing_breakdown.csv), [matched random summary](results/router_analysis/data/matched_random_summary.csv).

**Validation candidate trade-off:** threshold 0.70 is the fastest eligible candidate; the router-free latency control is reported in Section 4.

![Validation candidate accuracy–latency trade-off](results/router_analysis/figures/figure_4_accuracy_latency_tradeoff.png)

**Test routing decisions:** groups reflect observed fixed-model correctness, not objective question difficulty.

![Test routing decision breakdown](results/router_analysis/figures/figure_5_routing_decision_breakdown.png)

**TODO — Sirun:** add the profiler-supported performance interpretation. **TODO — Mingyang:** review statistical wording and any subject-level synthesis; keep a single consistent set of metrics. **TODO — Dingwen + Chenyan:** review the router objective/coverage interpretation against the final report.

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below. The project-wide inventory is still being completed.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| OpenAI ChatGPT/Codex — report and README preparation | Drafted/revised report structure, English/LaTeX prose, router-methodology explanations, analysis wording, collaboration instructions and this README; generated offline checks of archived router results. Assistance included substantive drafting, not only proofreading. | Report `main.tex`, `sections/*.tex`, bibliography/supporting notes, and repository `README.md` | Automated offline checks recomputed key counts/timings from archived logs and compared saved summaries. Dingwen edited the LaTeX text. Final human review of all wording, interpretations, citations and README claims remains pending. |
| TODO — Dingwen | Add other actual AI assistance during implementation, debugging, experiment analysis or slides | List affected files/sections | State actual checks performed; distinguish pending checks |
| TODO — Chenyan | Add your actual tool usage, or explicitly confirm no additional use | List affected files/sections | State checks performed |
| TODO — Mingyang | Add your actual tool usage, or explicitly confirm no additional use | List affected files/sections | State checks performed |
| TODO — Sirun | Add your actual tool usage, or explicitly confirm no additional use | List affected files/sections | State checks performed |

**TODO — all:** record the title/date or link of the latest instructor announcement permitting AI assistance. Updated permission was reported by Dingwen, but the specific announcement text was not available for verification while preparing this draft. Finalize this inventory under the latest instructions, mirror the **same combined disclosure** in the report appendix, and add the required team attestation only after the team has actually reviewed and can truthfully make it.

## 10. License and Citation

**Project license:** TODO — all: choose and add the project LICENSE. Do not label the project MIT/Apache/BSD before the team adopts that license. Third-party MMLU notices accompanying the archives are in [THIRD_PARTY_NOTICES.md](documents/experiment_artifacts/THIRD_PARTY_NOTICES.md); these do not establish the project's own license.

**Citation — draft, Team ID pending:**

```bibtex
@misc{hpml2026efficientrouting,
  title = {Efficient LLM Routing Between Small and Large Models},
  author = {Zhao, Chenyan and Zhang, Dingwen and Li, Mingyang and Wang, Sirun},
  year = {2026},
  note = {COMS 6998 HPML Fall 2026 Final Project; Team ID pending},
  url = {https://github.com/WendyZhang81/hpml-efficient-llm-routing}
}
```

**Contact:** use the repository's Issues when available. TODO — all: confirm a team contact if one should be published.

### Final team handoff checklist

- [ ] Chenyan: motivation, model sources/configuration, baseline review, account and contribution statement.
- [ ] Mingyang: data/evaluation/statistics review, unified tables, public dashboard/tags, account and contribution statement.
- [ ] Sirun: actual profiler evidence/bottleneck, timing/memory explanation, pinned environment/commands, account and contribution statement.
- [ ] Dingwen: review personal contribution, router text/figures and complete actual AI-use inventory.
- [ ] All: Team ID, final report/presentation in `deliverables/`, project LICENSE, required repo organization and reproducibility checks.
- [ ] All: truthful combined AI disclosure in README and report appendix; review the latest instructor announcement.
- [ ] All: coordinate branch integration; verify public GitHub/dashboard access and identical CourseWorks/deliverables files before the deadline.
