"""Build English report text from verified aggregate analysis; no inference."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--results',type=Path,help='Verified analysis-results JSON; defaults to the committed provenance summary')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    result_path=a.results or (a.data.parent/'provenance/verification_summary.json')
    result=json.loads(result_path.read_text())
    def csvread(name):
        with (a.data/name).open() as f:return list(csv.DictReader(f))
    metrics=csvread('final_test_metrics.csv');random=csvread('matched_random_summary.csv')
    comp=result['paired_comparisons'];r=result['routing'];baseline=result['validation_baseline']
    text=f'''# Learned Router: Final Offline Analysis

## Evidence and validation

All eight recovered ZIPs passed CRC checks and safe path checks before extraction. The six final-test archive SHA256 values match the committed results report. The handoff checksum file (9 entries) and sweep checksum file (108 entries) were verified. Both recovered frozen binaries have SHA256 `{result['frozen_sha256']}`. The loaded artifact has threshold 0.70 and `threshold_status=validation_selected`. Its fitted pipeline is unchanged from the original TRAIN artifact, and its training provenance, handoff metadata, sweep selection, final learned-run metadata, and prior W&B selection record agree.

The audit recomputed all 16 runs: the validation Always-Large control, nine candidate runs, and six final-test runs. Each validation pass has 200 official questions; each test pass has the same ordered 500 official questions. Request IDs, parser outputs, correctness, per-subject evaluator reports, per-pass latency/throughput statistics, and aggregate means/SDs were checked. Recorded allocator peaks were checked against repetition files; they were not independently remeasured. Frozen-pipeline probability predictions reproduced saved validation and test scores on CPU, without fitting.

The nine rows in the previous W&B-derived CSV match the recovered local selection and raw-log recomputations. Figures 1-4 remain accurate and are preserved without modification. Candidate pass SDs and the same-sweep baseline metrics are now available in supplemental CSV/JSON outputs. No corrected validation plot is needed.

The recovered same-protocol validation Always-Large mean latency is {baseline['latency_mean_ms_mean']:.3f} +/- {baseline['latency_mean_ms_std']:.3f} ms. The selected 0.70 candidate is 101.625 +/- 1.023 ms, approximately 2.34% slower than that control. Selection was still correct under the recorded rule: minimize mean latency among candidates satisfying accuracy >=61.5%, with lower threshold breaking exact ties. The eligible 0.70, 0.80, and 0.90 candidates have mean latencies 101.625, 105.266, and 105.563 ms. The rule does not require beating the router-free latency control. The validation evidence therefore does not establish a speedup.

## Routing Decision Analysis

The frozen learned router selects small for {r['small_count']}/500 questions (8.2%) and large for {r['large_count']}/500 (91.8%). Of the small selections, {r['small_selected_correct']} are correct and {r['small_selected_wrong']} wrong: observed small-selection precision is {100*r['small_precision']:.2f}%. Across all questions, Always-Small is correct on 291/500 (58.2%). Thus the selected subset is enriched for observed small-model correctness. This is descriptive evidence of useful selection, not proof of generalization or an estimate of objective question difficulty.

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

The paired accuracy-difference interval is [{100*comp[0]['ci95_low']:.3f}, {100*comp[0]['ci95_high']:.3f}] percentage points. This is a deliberately conservative interval with coverage at least 95% under exchangeable paired sampling: construct separate 97.5% Clopper-Pearson intervals for the probabilities of a learned-only win and a comparator-only win, then use [lower_win - upper_loss, upper_win - lower_loss]. Bonferroni guarantees simultaneous coverage >=95% without assuming independence of the two mutually exclusive categories. It is not an independent-proportions interval or a timing confidence interval.

| Comparator | Learned-only wins | Comparator-only wins | Accuracy difference (pp) | Exact McNemar p |
|---|---:|---:|---:|---:|
'''
    for c in comp:
        text+=f"| {c['second']} | {c['first_only_correct']} | {c['second_only_correct']} | {100*c['accuracy_difference']:+.2f} | {c['exact_mcnemar_p']:.6f} |\n"
    text+='''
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
'''
    (a.output/'router_final_analysis.md').write_text(text)
    captions='''# Figure Captions

**Figure 1. Validation accuracy across thresholds.** Nine validation candidates from the original selection metadata, now cross-checked against recovered raw logs. Always-Large accuracy is 64.5%; the minimum acceptable accuracy is 61.5%. The selected threshold is 0.70. This original figure is preserved unchanged.

**Figure 2. Validation mean E2E latency across thresholds.** Existing candidate means only; no baseline from another residency or protocol is included. Original export preserved. Recovered pass SDs and the same-protocol control are supplied separately: 0.70 is 101.625 +/- 1.023 ms and router-free Always-Large is 99.301 +/- 1.987 ms. The selected candidate does not beat that control on validation.

**Figure 3. Validation routing fractions.** At threshold 0.70, 15/200 (7.5%) requests use small and 185/200 (92.5%) use large. Original export preserved unchanged.

**Figure 4. Validation accuracy-latency trade-off.** Nine candidate thresholds, distinguished by whether accuracy is at least 61.5%. Threshold 0.70 is the lowest-latency eligible candidate. Original export preserved unchanged; this criterion does not require latency below the router-free control.

**Figure 5. Learned routing decision breakdown.** Counts over 500 unique test questions, partitioned by the correctness of the two fixed-model controls. Blue and gray segments show learned small/large decisions. Five small-only-correct gains and four large-only-correct losses yield one net additional correct answer versus Always-Large. Correctness is observed model behavior, not objective question difficulty.

**Figure 6. Learned versus validation-matched random.** (a) Accuracy on the same 500 test questions; (b) E2E latency, with mean +/- sample SD across three sequential timing passes and small dots for the individual pass means; (c) realized small routing fractions. Dashed references in (a) and (b) are the same-residency Always-Large control. SD whiskers are not confidence intervals. Random p_small=0.075 was fixed on validation, but realized test budgets differ. Repeated passes are not independent accuracy samples.

**Figure 7. Subject-level routing and accuracy differences.** All 19 subjects with any small routing, sorted by small count. Left: small fraction with explicit count/denominator. Right: learned minus Always-Large accuracy in percentage points. The other 38 subjects have no small routing and zero accuracy difference. Each subject has only 8 or 9 questions; these are descriptive results without subject-level significance claims. All 57 subjects are included in the accompanying CSV.
'''
    (a.output/'figure_captions.md').write_text(captions)
    table='# Verified Final Test Summary\n\n| Policy | Accuracy (%) | Mean E2E +/- pass SD (ms) | P95 +/- pass SD (ms) | Throughput (req/s) | Small (%) | Peak allocated (GiB) |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for m in metrics:
        table+=f"| {m['policy']} | {float(m['accuracy_mean'])*100:.2f} | {float(m['latency_mean_ms_mean']):.3f} +/- {float(m['latency_mean_ms_std']):.3f} | {float(m['latency_p95_ms_mean']):.3f} +/- {float(m['latency_p95_ms_std']):.3f} | {float(m['requests_per_second_mean']):.3f} | {float(m['small_fraction'])*100:.1f} | {float(m['peak_allocated_bytes_max'])/2**30:.3f} |\n"
    table+='\nEach policy has 500 unique questions, three identical-outcome timing passes, both models resident. Accuracy SD across passes is zero; that does not eliminate sampling uncertainty. P95 is averaged across pass-specific P95s, not pooled over 1500 independent questions.\n'
    (a.output/'summary_tables.md').write_text(table)
    print('Wrote English report analysis, captions, and summary table from verified data.')


if __name__=='__main__':
    main()
