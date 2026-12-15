"""Check the diagnostic CSVs and traces after a Colab run."""
import json
from pathlib import Path
import pandas as pd
import numpy as np

folder = Path("runs/stage_results")
df = pd.read_csv(folder / "requests.csv")
means = pd.read_csv(folder / "means.csv", index_col="policy")
stages = ["route", "prepare", "tokenize", "transfer", "generate", "decode_parse"]
assert len(df) == 900
assert (df[stages] >= 0).all().all()
np.testing.assert_allclose(df[stages].sum(axis=1), df.total)
np.testing.assert_allclose(df.groupby("policy")[stages+["total"]].mean(), means.loc[["large","learned","small"]])
ids = df.question_id.iloc[:100].tolist()
assert len(set(ids)) == 100
for policy in ["small", "large", "learned"]:
    for rep in [1, 2, 3]:
        rows = df[(df.policy == policy) & (df.rep == rep)]
        assert rows.question_id.tolist() == ids
        if policy != "learned":
            assert (rows.selected == policy).all()
    events = json.loads((folder / (policy + ".json")).read_text())["traceEvents"]
    annotations = {x["name"] for x in events if x.get("cat") == "user_annotation"}
    assert set(stages if policy == "learned" else stages[1:]) <= annotations
    kernels = sum(x.get("cat") == "kernel" for x in events)
    assert kernels > 0
    print(policy, kernels, "CUDA kernels")
learned = df[df.policy == "learned"]
assert learned.groupby("question_id").selected.nunique().max() == 1
print("Generation share (%)")
print((100 * means.generate / means.total).round(2))
print("All checks passed")
