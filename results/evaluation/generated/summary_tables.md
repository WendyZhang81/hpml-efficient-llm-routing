# Final evaluation summary

| Policy | Correct | Accuracy (%) | Mean E2E ± pass SD (ms) | P95 (ms) | Requests/s | Peak GiB | Small (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always Small | 291/500 | 58.20 | 74.205 ± 0.354 | 100.919 | 13.476 | 8.724 | 100.0 |
| Always Large | 333/500 | 66.60 | 114.403 ± 4.269 | 178.094 | 8.749 | 8.748 | 0.0 |
| Learned | 334/500 | 66.80 | 108.279 ± 5.022 | 147.984 | 9.249 | 8.724 | 8.2 |
| Random (42) | 332/500 | 66.40 | 112.588 ± 1.183 | 183.713 | 8.883 | 8.748 | 7.0 |
| Random (43) | 330/500 | 66.00 | 113.814 ± 2.125 | 181.510 | 8.788 | 8.748 | 7.6 |
| Random (44) | 332/500 | 66.40 | 112.833 ± 2.122 | 185.907 | 8.865 | 8.748 | 10.8 |

T4; FP16; batch 1; greedy; max_new_tokens=8; both models resident; 10 generation warm-ups per model, 10 feature warm-ups for routers, 3 passes. Variable question-specific input lengths; no measured token range in these aggregates.

Mean/P95/rate are means of pass statistics; SD is across pass means, not a CI. Peak GiB includes resident weights. Repetitions do not increase the 500-question sample.

Statistical outputs and input aggregates: Dingwen's final-router-analysis branch. This script validates aggregates and exact p-values; it does not audit raw logs or recompute confidence interval endpoints.
