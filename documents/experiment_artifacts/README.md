# HPML Experiment Archives

Team experiment inputs and the completed evaluation handoff, available on public
`main` after integration from `dingwen/final-router-analysis`. Every ZIP retains its original filename and
bytes. No training, GPU inference, threshold changes or experiment regeneration
was performed for this publication.

## Choose a download

Start with `dingwen_router_evaluation_handoff_20261213.zip` for evaluation: it already
contains the experiment data from all nine original packages, plus the aligned
500-row join and usage instructions. The nine original ZIPs remain separate for
those who want an original download. They are source archives, not additional
experiments; do not combine duplicate rows. The six original final-test ZIPs also
retain W&B offline/debug files omitted from the prepared handoff. No extra copies
of extracted data are committed here.

All links below are publicly accessible without repository membership. Open the ZIP link and select **Download raw file**. For frozen-router download, checksum verification, extraction and the benchmark path, follow [the root README commands](../../README.md#63-baseline-and-optimized-runs).

| Archive | Bytes | Purpose |
|---|---:|---|
| [dingwen_router_evaluation_handoff_20261213.zip](dingwen_router_evaluation_handoff_20261213.zip?raw=true) | 4385727 | Recommended complete evaluation package: six test runs, validation, frozen router, training lineage, 500-row ID join and checksums. |
| [final_test_002_always_large.zip](final_test_002_always_large.zip?raw=true) | 65922 | Original always_large held-out run: 500 IDs, three timing passes, manifests, predictions and W&B offline records. |
| [final_test_002_always_small.zip](final_test_002_always_small.zip?raw=true) | 66789 | Original always_small held-out run: 500 IDs, three timing passes, manifests, predictions and W&B offline records. |
| [final_test_002_learned.zip](final_test_002_learned.zip?raw=true) | 112187 | Original learned held-out run: 500 IDs, three timing passes, manifests, predictions and W&B offline records. |
| [final_test_002_random_seed_42.zip](final_test_002_random_seed_42.zip?raw=true) | 101335 | Original random_seed_42 held-out run: 500 IDs, three timing passes, manifests, predictions and W&B offline records. |
| [final_test_002_random_seed_43.zip](final_test_002_random_seed_43.zip?raw=true) | 101111 | Original random_seed_43 held-out run: 500 IDs, three timing passes, manifests, predictions and W&B offline records. |
| [final_test_002_random_seed_44.zip](final_test_002_random_seed_44.zip?raw=true) | 101535 | Original random_seed_44 held-out run: 500 IDs, three timing passes, manifests, predictions and W&B offline records. |
| [dingwen_frozen_router_handoff.zip](dingwen_frozen_router_handoff.zip?raw=true) | 273571 | Original frozen router and selection/provenance metadata; threshold 0.70. |
| [dingwen_learned_router_train_001.zip](dingwen_learned_router_train_001.zip?raw=true) | 354188 | Original TRAIN router, 500 training label rows, environment and checksums. |
| [dingwen_validation_sweep_001.zip](dingwen_validation_sweep_001.zip?raw=true) | 3285756 | Original validation logs, nine threshold candidates, baseline and frozen selection. |

## Integrity and use

[`SHA256SUMS.txt`](SHA256SUMS.txt) lists the full SHA256 of every ZIP; sizes above are
exact bytes. From this directory on macOS:

```bash
shasum -a 256 -c SHA256SUMS.txt
unzip -t dingwen_router_evaluation_handoff_20261213.zip
unzip dingwen_router_evaluation_handoff_20261213.zip -d team-handoff
```

Extract each original into its own directory if needed. Use the handoff README and
[request fields, ID joins and evaluation rules](../../results/router_analysis/RAW_EVALUATION_HANDOFF.md).
The prepared handoff has 182 members; its `SHA256SUMS.json` verifies the other 181.
Its `zip_integrity.json` identifies eight original source archives; the ninth,
TRAIN, is included under `training/` and is recorded independently in this directory.
All data-file contents in the nine originals were matched by SHA256 to handoff
members; only the final-test W&B files are additional. Join by question ID. Keep
three timing passes and random seeds separate; accuracy uses 500 unique test
questions. Frozen threshold remains **0.70**. Follow the recorded CPU environment
when using the frozen router. Serialized joblib objects were inspected without
loading or executing them during this publication review.

## Review and provenance

The initial archive review took place while the repository was private; the repository and these archives are now public on `main`. The review record preserves that historical context. All ten ZIPs passed
CRC, safe-path and size checks. Every member was scanned, including binary bytes
and decompressed joblib payloads; nested archives were checked by signature and
none were found. Credential/provider-token, private-key, credential-file, personal
path and email checks, plus supplementary token/PII checks and field/log review,
found no credential or personal-information risk. Generic password/security terms
belong to benchmark questions and the fitted vocabulary. Scanning cannot prove
absence of every possible secret. See [the review record](ARCHIVE_REVIEW.json).

The training labels contain public MMLU question text and choices, not private
user requests. The [cais/mmlu dataset card](https://huggingface.co/datasets/cais/mmlu/blob/main/README.md)
identifies its license as MIT. The [upstream MMLU license](https://github.com/hendrycks/test/blob/master/LICENSE)
is reproduced in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), alongside the
unchanged ZIPs. Preserve this notice when sharing the data. No model weights,
external proprietary datasets or personal documents were found in these archives.
GitHub's [regular Git limit](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
is 100 MiB per file; each archive is below 5 MB.

## Omitted items

None of the ten identified archives was omitted or altered. Only the explicitly
listed archives and accompanying documentation are published. Other Downloads,
local analysis work, extracted directories and tool state remain local.
