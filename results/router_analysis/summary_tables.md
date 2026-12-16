# Verified Final Test Summary

| Policy | Accuracy (%) | Mean E2E +/- pass SD (ms) | P95 +/- pass SD (ms) | Throughput (req/s) | Small (%) | Peak allocated (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| always_small | 58.20 | 74.205 +/- 0.354 | 100.919 +/- 1.671 | 13.476 | 100.0 | 8.724 |
| always_large | 66.60 | 114.403 +/- 4.269 | 178.094 +/- 14.528 | 8.749 | 0.0 | 8.748 |
| learned | 66.80 | 108.279 +/- 5.022 | 147.984 +/- 9.529 | 9.249 | 8.2 | 8.724 |
| random_seed_42 | 66.40 | 112.588 +/- 1.183 | 183.713 +/- 3.037 | 8.883 | 7.0 | 8.748 |
| random_seed_43 | 66.00 | 113.814 +/- 2.125 | 181.510 +/- 2.169 | 8.788 | 7.6 | 8.748 |
| random_seed_44 | 66.40 | 112.833 +/- 2.122 | 185.907 +/- 1.657 | 8.865 | 10.8 | 8.748 |

Each policy has 500 unique questions, three identical-outcome timing passes, both models resident. Accuracy SD across passes is zero; that does not eliminate sampling uncertainty. P95 is averaged across pass-specific P95s, not pooled over 1500 independent questions.
