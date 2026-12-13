# Final Evaluation — Mingyang Li

Report-ready draft. Numerical sources: Dingwen's curated final-router-analysis branch. Statistical results and original figures are reused with attribution; aggregate consistency was independently checked for this handoff. Source details and remaining integration items are in SOURCE_MAP_AND_HANDOFF.md.

## Dataset and evaluation protocol

We use project-specific subsets of CAIS MMLU: 500 training, 200 validation, and 500 held-out test questions. Every split covers 57 subjects. The dataset revision is pinned to `c30699e8356da336a370243923dbaf21066bb9fe` and sampling uses seed 42. Training and validation come from the original dev/validation pool; test questions come from the original test split. Deduplication compares normalized question text together with ordered choices. The script removes duplicates and conflicting references, excludes dev/validation content from the test candidate pool, and checks split disjointness. Training/test contain 8–9 questions per subject; validation contains 3–5. These results describe the fixed test subset, not full MMLU.

All policies use the same question formatter, system instruction, chat template, answer parser, and accuracy evaluator. The parser accepts only an uppercase A–D answer, optionally followed by a period and surrounded by whitespace. Invalid outputs count as incorrect. The evaluator requires exactly one prediction per question and rejects duplicate, missing, unknown, or inconsistent-reference records. Overall accuracy is the number correct divided by 500; parse rate is reported separately. Subject accuracy uses that subject's own denominator.

Only training data fit the TF-IDF vocabulary and logistic regression classifier. Validation selects the lowest-latency candidate satisfying an accuracy drop of at most three percentage points relative to its Always-Large control. Threshold 0.70 is then frozen. The held-out comparison includes Always Small, Always Large, Learned, and Random with validation-fixed small probability 0.075 and preselected seeds 42, 43, and 44. Prompt-Length has implementation/integration checks but is absent from the six-policy final comparison.

## Experimental setup and final results

All six final runs use Tesla T4, Qwen2.5-1.5B-Instruct / Qwen2.5-3B-Instruct, FP16, batch size 1, greedy decoding (one beam), and at most eight new tokens. Both models remain resident, with ten generation warm-ups per model, ten feature warm-ups for routed policies, and three measured passes. Inputs use the question-specific chat-template token length; the generator specifies no truncation or fixed context cap. The curated handoff does not report a measured input-token range, so no numerical context length is asserted.

The recorded stack is Python 3.13.16, PyTorch 2.14.1+cu130, CUDA runtime 13.0, Transformers 4.57.6, Accelerate 1.12.0, and W&B 0.28.1. CUDA synchronization brackets request timing. E2E includes formatting/features/routing where applicable, tokenization, generation, decoding, trailing synchronization, and parsing; loading and logging are excluded. W&B logging occurs after measurement in offline mode.

| Policy | Correct | Accuracy (%) | Mean E2E ± pass SD (ms) | P95 (ms) | Requests/s | Peak allocated GiB | Small (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always Small | 291/500 | 58.20 | 74.205 ± 0.354 | 100.919 | 13.476 | 8.724 | 100.0 |
| Always Large | 333/500 | 66.60 | 114.403 ± 4.269 | 178.094 | 8.749 | 8.748 | 0.0 |
| Learned | 334/500 | 66.80 | 108.279 ± 5.022 | 147.984 | 9.249 | 8.724 | 8.2 |
| Random (42) | 332/500 | 66.40 | 112.588 ± 1.183 | 183.713 | 8.883 | 8.748 | 7.0 |
| Random (43) | 330/500 | 66.00 | 113.814 ± 2.125 | 181.510 | 8.788 | 8.748 | 7.6 |
| Random (44) | 332/500 | 66.40 | 112.833 ± 2.122 | 185.907 | 8.865 | 8.748 | 10.8 |

Mean latency, P95, and throughput are means of the three pass statistics; SD is the sample SD of pass means, not a confidence interval. Peak memory is the maximum across passes and includes both resident models. Throughput is serial requests per summed measured request time. Three repetitions share 500 unique questions and do not increase the accuracy sample size. Parse rates are 99.4% for Small, 100% for Large/Learned/Random-43, and 99.8% for Random-42/44.

Learned has an observed 5.35% lower mean latency than Always Large. Its accuracy is 334/500 versus 333/500, a net difference of one question. The sequential policy runs and Colab variability prevent a claim of stable or causal acceleration. Validation showed the opposite timing direction: 101.625 ms for Learned versus 99.301 ms for its same-protocol Large control. This control differs from the standalone validation baseline and should not be mixed with it. Similar final memory usage reflects both-model residency.

## Accuracy uncertainty

We reuse Dingwen's paired analysis, treating one correctness pair per unique question as the observation. Learned and Always Large are both correct on 329 questions and both wrong on 162. Learned alone is correct on five; Large alone is correct on four. The two-sided exact McNemar test gives p=1.000. A conservative paired accuracy-difference interval is [-1.968, +2.357] percentage points. Thus, the data do not establish an accuracy improvement; failure to detect a difference does not establish equivalence.

| Comparator | Learned-only wins | Comparator-only wins | Difference (pp) | Conservative ≥95% interval (pp) | Exact McNemar p |
|---|---:|---:|---:|---|---:|
| Always Large | 5 | 4 | 0.20 | [-1.968, 2.357] | 1.0000 |
| Random (42) | 9 | 7 | 0.40 | [-2.366, 3.153] | 0.8036 |
| Random (43) | 10 | 6 | 0.80 | [-1.959, 3.531] | 0.4545 |
| Random (44) | 12 | 10 | 0.40 | [-2.781, 3.570] | 0.8318 |

The interval combines separate 97.5% Clopper–Pearson intervals for win/loss probabilities using a Bonferroni bound. Coverage depends on the stated paired sampling model. The subject-balanced subset and possible within-subject dependence limit broader population interpretation. Random comparisons are exploratory and not adjusted for multiple testing. Seeds and timing passes do not create additional independent questions.

![Paired accuracy differences and uncertainty](generated/accuracy_paired_intervals.svg)

## Subject and error analysis

Learned sends 41/500 questions to Small, across 19 subjects. The other 38 subjects have no Small selections and match Large's accuracy. High School US History has 7/9 Small selections and Learned accuracy 7/9 versus Large's 9/9. High School World History has 6/9 Small selections and accuracy 8/9 versus 7/9. Logical Fallacies has 5/9 Small selections and accuracy 7/9 versus 8/9. With only eight or nine questions per subject, these patterns are descriptive and do not support subject-level significance claims.

Of the 41 Small selections, 33 are correct (80.49%). Four selections are harmful relative to Large: Small is wrong while Large is correct. Five gain a correct answer where Large is wrong, and four fail under both models. The router selects Large for 258 questions that Small would answer correctly, including 41 Small-only-correct opportunities. This describes conservative coverage and missed opportunities, not objective question difficulty or a proven cause of failure. These retrospective categories use the existing aligned fixed-model analysis; no new individual-case claims are made without raw question-level records.

## Contribution wording

Mingyang Li prepared the reproducible MMLU subsets and shared prompt/parser/accuracy evaluation interface, and consolidated the final evaluation tables and report text. The final statistical, routing, and subject analyses and Figures 1–7 were produced by Dingwen and are reused with attribution. The paired-interval visualization in this handoff presents Dingwen's existing statistical outputs; it adds no new experiment.

