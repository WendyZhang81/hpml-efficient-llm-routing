# Learned Router: Final Offline Analysis

## Evidence and validation

All eight recovered ZIPs passed CRC checks and safe path checks before extraction. The six final-test archive SHA256 values match the committed results report. The handoff checksum file (9 entries) and sweep checksum file (108 entries) were verified. Both recovered frozen binaries have SHA256 `857d36bdf7166a9d79ab4b93bcc1e23991eca15b82fa65732ddce3ea027b1864`. The loaded artifact has threshold 0.70 and `threshold_status=validation_selected`. Its fitted pipeline is unchanged from the original TRAIN artifact, and its training provenance, handoff metadata, sweep selection, final learned-run metadata, and prior W&B selection record agree.

The audit recomputed all 16 runs: the validation Always-Large control, nine candidate runs, and six final-test runs. Each validation pass has 200 official questions; each test pass has the same ordered 500 official questions. Request IDs, parser outputs, correctness, per-subject evaluator reports, per-pass latency/throughput statistics, and aggregate means/SDs were checked. Recorded allocator peaks were checked against repetition files; they were not independently remeasured. Frozen-pipeline probability predictions reproduced saved validation and test scores on CPU, without fitting.

The nine rows in the previous W&B-derived CSV match the recovered local selection and raw-log recomputations. Figures 1-4 remain accurate and are preserved without modification. Candidate pass SDs and the same-sweep baseline metrics are now available in supplemental CSV/JSON outputs. No corrected validation plot is needed.

The recovered same-protocol validation Always-Large mean latency is 99.301 +/- 1.987 ms. The selected 0.70 candidate is 101.625 +/- 1.023 ms, approximately 2.34% slower than that control. Selection was still correct under the recorded rule: minimize mean latency among candidates satisfying accuracy >=61.5%, with lower threshold breaking exact ties. The eligible 0.70, 0.80, and 0.90 candidates have mean latencies 101.625, 105.266, and 105.563 ms. The rule does not require beating the router-free latency control. The validation evidence therefore does not establish a speedup.

## Routing Decision Analysis

The frozen learned router selects small for 41/500 questions (8.2%) and large for 459/500 (91.8%). Of the small selections, 33 are correct and 8 wrong: observed small-selection precision is 80.49%. Across all questions, Always-Small is correct on 291/500 (58.2%). Thus the selected subset is enriched for observed small-model correctness. This is descriptive evidence of useful selection, not proof of generalization or an estimate of objective question difficulty.

| Fixed-model outcomes | Questions | Learned selects small | Learned selects large |
|---|---:|---:|---:|
| Both correct | 245 | 28 | 217 |
| Small wrong, large correct | 88 | 4 | 84 |
| Small correct, large wrong | 46 | 5 | 41 |
| Both wrong | 121 | 4 | 117 |

On small-wrong/large-correct questions, learned successfully selects large for 84/88 (95.45%). However, it already selects large for 91.8% of all questions; the high success rate must be interpreted alongside this conservative overall allocation. On small-correct/large-wrong questions it selects small for 5/46 (10.87%) and misses the remaining 41 opportunities.

Among the 459 large selections, small would also be correct on 258 (56.21%): both models are correct on 217 and only small is correct on 41. These are retrospective counterfactual categories established by aligned fixed-model predictions, not information a deployed router can observe at decision time. Small-correct recall is only 33/291 (11.34%). A higher precision among selected requests and low coverage can coexist.

For all routed policies and all three passes, the raw selected-model output matches the corresponding fixed-model control output on every question. This directly supports these counterfactual joins under the recorded model conditions. Three passes have identical raw answers, correctness, routing scores, and model choices, so accuracy analysis uses one outcome per unique question.

## Learned versus Matched Random

Random p_small=0.075 was fixed from validation; test realized budgets are not exactly matched. Learned selects small 41 times; seeds 42/43/44 select it 35/38/54 times. Their selected-small correct/wrong counts are 19/16, 22/16, and 34/20, compared with learned's 33/8. The corresponding selected-small correctness rates are 54.29%, 57.89%, and 62.96%, compared with 80.49% for learned. This favors learned's selection quality descriptively, while different allocations and the small sample of selected requests limit stronger conclusions.

| Policy | Test correct | Accuracy | Small fraction | Mean E2E (ms) | Timing pass SD (ms) |
|---|---:|---:|---:|---:|---:|
| Learned | 334 | 66.8% | 8.2% | 108.279 | 5.022 |
| Random seed 42 | 332 | 66.4% | 7.0% | 112.588 | 1.183 |
| Random seed 43 | 330 | 66.0% | 7.6% | 113.814 | 2.125 |
| Random seed 44 | 332 | 66.4% | 10.8% | 112.833 | 2.122 |

Across the three random policies, mean accuracy is 66.267% with sample SD 0.231 percentage points; mean latency is 113.078 ms with across-seed SD 0.649 ms; small fraction is 8.467% with SD 2.043 percentage points. These cross-seed SDs describe three random policies on the same questions. They are distinct from within-policy timing-pass SDs and do not create additional independent questions.

## Statistical Analysis

The primary paired comparison is learned versus Always-Large. Both are correct on 329 questions and both wrong on 162; learned alone is correct on 5 and Always-Large alone on 4. The net difference is +0.20 percentage points (334 versus 333 correct). The two-sided exact McNemar test conditions on these 9 discordant pairs and gives p=1.000. There is no evidence of an accuracy improvement.

The paired accuracy-difference interval is [-1.968, 2.357] percentage points. This is a deliberately conservative interval with coverage at least 95% under exchangeable paired sampling: construct separate 97.5% Clopper-Pearson intervals for the probabilities of a learned-only win and a comparator-only win, then use [lower_win - upper_loss, upper_win - lower_loss]. Bonferroni guarantees simultaneous coverage >=95% without assuming independence of the two mutually exclusive categories. It is not an independent-proportions interval or a timing confidence interval.

| Comparator | Learned-only wins | Comparator-only wins | Accuracy difference (pp) | Exact McNemar p |
|---|---:|---:|---:|---:|
| always_large | 5 | 4 | +0.20 | 1.000000 |
| random_seed_42 | 9 | 7 | +0.40 | 0.803619 |
| random_seed_43 | 10 | 6 | +0.80 | 0.454498 |
| random_seed_44 | 12 | 10 | +0.40 | 0.831812 |

All four intervals include zero. The random-seed comparisons are exploratory; their p-values are not multiplicity-adjusted, and no significant result is claimed. The confidence intervals quantify a sampling model for this fixed project subset, not uncertainty for full MMLU or new deployment domains. Questions were sampled across 57 subjects; small per-subject counts and possible within-subject dependence further limit population interpretation.

The exact McNemar implementation uses `scipy.stats.binomtest(wins, wins+losses, p=0.5, alternative="two-sided")`. See the [statsmodels exact McNemar documentation](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html), [SciPy binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html), and [Clopper-Pearson interval documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html).

### Latency variability and fair comparison

All six final policies use the same recorded T4, software stack, model revisions, official 500-question list and order, FP16, batch size 1, greedy generation, max_new_tokens=8, both-model residency, ten warm-ups per loaded model, three measured passes, and E2E timing scope. Every source hash and the official notebook hash match the current implementation. Config differences are intentional: fixed controls have no router, learned loads the frozen artifact, and random varies seed while fixing p_small=0.075. Unused CLI defaults (such as small_probability on a fixed/learned run) do not define actual routing. Model loading is outside E2E. Validation disables W&B while final uses offline tracking; logging occurs after measurement.

Learned test mean E2E is 108.279 +/- 5.022 ms versus Always-Large 114.403 +/- 4.269 ms, an observed 5.35% reduction. Learned's three pass means are 102.841, 112.741, and 109.255 ms; Always-Large's are 109.512, 117.380, and 116.317 ms. These are sequential passes within separate policy runs, not randomized paired sessions. No causal speedup significance test or cross-session latency CI is justified by these data. Figure 6 shows all pass means and SD whiskers, explicitly not confidence intervals.

## Subject-Level Analysis

Small is selected in 19 of 57 subjects; the remaining 38 have no small selections and learned accuracy equals Always-Large. High School US History receives 7/9 small selections and learned accuracy is 7/9 versus large's 9/9. High School World History receives 6/9 small selections and learned accuracy is 8/9 versus large's 7/9. Logical Fallacies receives 5/9 small selections and learned accuracy is 7/9 versus large's 8/9. Other differences and all 57 subject rows are preserved in the CSV. Figure 7 displays every subject with any small routing, with denominators; the omitted zero-routing subjects are explicitly identified in its caption.

These patterns suggest concentrated lexical selection, but do not prove that the subjects are easier or harder. Each subject has only 8 or 9 questions. No subject-wise significance claim, subject-driven threshold tuning, or generalization claim is made.

## Router Limitations and Limited Gains

1. **Conservative coverage.** Only 8.2% of requests use small, and 88.66% of small-correct questions are routed to large. Most requests still incur large-model inference.
2. **Target mismatch.** The classifier estimates small correctness, not the relative accuracy or latency advantage of small versus large. It misses 41 of the 46 small-only-correct opportunities while introducing four large-only-correct errors.
3. **Feature/data limits.** TF-IDF captures lexical patterns from only 500 TRAIN examples. The concentration of routing in a few subjects is consistent with limited lexical generalization, but no causal diagnosis or calibration guarantee follows from these observations.
4. **Nonzero overhead.** Final router time is approximately 0.960 ms inside E2E. With a low small routing fraction, overhead can consume a meaningful share of possible savings.
5. **No resident-memory removal.** Both models stay resident. Peak allocated memory remains approximately 8.72-8.75 GiB; this setup does not demonstrate removal of the large model's memory footprint.
6. **Runtime sensitivity.** The same-protocol validation comparison is slower than its Always-Large control, whereas test is faster. Dataset composition and runtime drift are plausible contributors, but this experiment does not isolate their causes.
7. **Small statistical differences.** Five gains and four losses nearly cancel. No paired accuracy comparison establishes a significant improvement over Always-Large or the three random policies.
8. **Scope and provenance limits.** Results concern the fixed 500-question subset, two Qwen models, and one T4 setup. ZIP-run Git commits are null, although code hashes are verified. Manifests retain `formal_benchmark=false` and `sirun-development-v1`; those labels were preserved, not rewritten.

The original TRAIN small-model accuracy of 63.2% remains label-generation accuracy, not learned-router predictive accuracy. Threshold 0.70 stays frozen. Test observations in this report are descriptive evaluation, not a basis for changing hyperparameters or selecting a new router. No additional training or GPU run was performed.
