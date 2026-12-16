# Figure Captions

**Figure 1. Validation accuracy across thresholds.** Nine validation candidates from the original selection metadata, now cross-checked against recovered raw logs. Always-Large accuracy is 64.5%; the minimum acceptable accuracy is 61.5%. The selected threshold is 0.70. This original figure is preserved unchanged.

**Figure 2. Validation mean E2E latency across thresholds.** Existing candidate means only; no baseline from another residency or protocol is included. Original export preserved. Recovered pass SDs and the same-protocol control are supplied separately: 0.70 is 101.625 +/- 1.023 ms and router-free Always-Large is 99.301 +/- 1.987 ms. The selected candidate does not beat that control on validation.

**Figure 3. Validation routing fractions.** At threshold 0.70, 15/200 (7.5%) requests use small and 185/200 (92.5%) use large. Original export preserved unchanged.

**Figure 4. Validation accuracy-latency trade-off.** Nine candidate thresholds, distinguished by whether accuracy is at least 61.5%. Threshold 0.70 is the lowest-latency eligible candidate. Original export preserved unchanged; this criterion does not require latency below the router-free control.

**Figure 5. Learned routing decision breakdown.** Counts over 500 unique test questions, partitioned by the correctness of the two fixed-model controls. Blue and gray segments show learned small/large decisions. Five small-only-correct gains and four large-only-correct losses yield one net additional correct answer versus Always-Large. Correctness is observed model behavior, not objective question difficulty.

**Figure 6. Learned versus validation-matched random.** (a) Accuracy on the same 500 test questions; (b) E2E latency, with mean +/- sample SD across three sequential timing passes and small dots for the individual pass means; (c) realized small routing fractions. Dashed references in (a) and (b) are the same-residency Always-Large control. SD whiskers are not confidence intervals. Random p_small=0.075 was fixed on validation, but realized test budgets differ. Repeated passes are not independent accuracy samples.

**Figure 7. Subject-level routing and accuracy differences.** All 19 subjects with any small routing, sorted by small count. Left: small fraction with explicit count/denominator. Right: learned minus Always-Large accuracy in percentage points. The other 38 subjects have no small routing and zero accuracy difference. Each subject has only 8 or 9 questions; these are descriptive results without subject-level significance claims. All 57 subjects are included in the accompanying CSV.
