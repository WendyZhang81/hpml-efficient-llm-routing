"""Build final evaluation tables/plot from Dingwen's curated CSVs (stdlib only).

No model inference, fitting, threshold selection, or raw-log audit is performed.
Run from the repository root:
    python results/evaluation/code/summarize_evaluation.py
"""
import argparse
import csv
from fractions import Fraction
import hashlib
from html import escape
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
POLICIES = ("always_small", "always_large", "learned",
            "random_seed_42", "random_seed_43", "random_seed_44")
NAMES = dict(zip(POLICIES, ("Always Small", "Always Large", "Learned",
                          "Random (42)", "Random (43)", "Random (44)")))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    require(math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-9),
            f"{label}: {actual} != {expected}")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def exact_mcnemar(wins, losses):
    """Two-sided binomial test at p=.5, computed with exact rational arithmetic."""
    n = wins + losses
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2 ** n)))


def validate(data):
    metrics = read_csv(data / "final_test_metrics.csv")
    require(len(metrics) == 6 and {r["policy"] for r in metrics} == set(POLICIES),
            "Expected exactly six final policies")
    by_policy = {r["policy"]: r for r in metrics}
    subjects = read_csv(data / "subject_metrics.csv")
    require(len(subjects) == 57 and len({r["subject"] for r in subjects}) == 57,
            "Expected 57 distinct subjects")
    n = sum(int(r["n"]) for r in subjects)
    require(n == 500, "Expected 500 question denominators")
    for row in subjects:
        count = int(row["n"])
        require(count in (8, 9), "Unexpected subject denominator")
        require(0 <= int(row["learned_small_count"]) <= count, "Invalid routing count")
        close(row["learned_small_fraction"], int(row["learned_small_count"]) / count,
              "subject small fraction")
        for policy in POLICIES:
            field = {"always_small": "small_accuracy",
                     "always_large": "large_accuracy"}.get(policy, policy + "_accuracy")
            value = float(row[field])
            require(0 <= value <= 1, "Invalid subject accuracy")
            close(value * count, round(value * count), "subject correct count")
        if int(row["learned_small_count"]) == 0:
            close(row["learned_accuracy"], row["large_accuracy"], "unrouted subject")
    correct = {}
    for policy in POLICIES:
        field = {"always_small": "small_accuracy",
                 "always_large": "large_accuracy"}.get(policy, policy + "_accuracy")
        correct[policy] = sum(round(float(r[field]) * int(r["n"])) for r in subjects)
        close(by_policy[policy]["accuracy_mean"], correct[policy] / n, policy + " accuracy")
        for key in ("latency_mean_ms_mean", "latency_p95_ms_mean",
                    "requests_per_second_mean", "peak_allocated_bytes_max"):
            require(math.isfinite(float(by_policy[policy][key])) and
                    float(by_policy[policy][key]) > 0, "Invalid performance metric")
    small = sum(int(r["learned_small_count"]) for r in subjects)
    close(by_policy["learned"]["small_fraction"], small / n, "learned small fraction")
    paired = read_csv(data / "paired_accuracy_comparisons.csv")
    require(len(paired) == 4 and {r["second"] for r in paired} ==
            {"always_large", "random_seed_42", "random_seed_43", "random_seed_44"},
            "Expected four paired comparisons")
    for row in paired:
        require(row["first"] == "learned" and int(row["n"]) == n, "Invalid paired sample")
        wins, losses = int(row["first_only_correct"]), int(row["second_only_correct"])
        both, neither = int(row["both_correct"]), int(row["both_wrong"])
        require(min(wins, losses, both, neither) >= 0 and
                wins + losses + both + neither == n, "Invalid paired counts")
        require(both + wins == correct["learned"] and
                both + losses == correct[row["second"]], "Paired totals disagree")
        close(row["accuracy_difference"], (wins - losses) / n, "paired difference")
        close(row["exact_mcnemar_p"], exact_mcnemar(wins, losses), "exact McNemar p")
        require(-1 <= float(row["ci95_low"]) <= float(row["accuracy_difference"]) <=
                float(row["ci95_high"]) <= 1, "Invalid interval endpoints")
    breakdown = read_csv(data / "routing_breakdown.csv")
    require(len(breakdown) == 4 and len({r["category"] for r in breakdown}) == 4,
            "Expected four fixed-model outcome categories")
    require(sum(int(r["total"]) for r in breakdown) == n, "Invalid routing total")
    for row in breakdown:
        require(int(row["learned_small"]) + int(row["learned_large"]) == int(row["total"]),
                "Invalid routing category")
    require(sum(int(r["learned_small"]) for r in breakdown) == small,
            "Routing categories disagree with subjects")
    return by_policy, paired, correct, small


def plot_svg(paired):
    def x(value):
        return 300 + (value + 4) / 8 * 560
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="530" '
             'viewBox="0 0 1100 530"><rect width="1100" height="530" fill="white"/>'
             '<g font-family="Arial, sans-serif" fill="#17202a">'
             '<text x="30" y="38" font-size="25" font-weight="bold">'
             'Paired accuracy difference: Learned minus comparator</text>'
             '<text x="30" y="70" font-size="16">500 unique questions; threshold 0.70; '
             'existing Dingwen statistical outputs</text>'
             f'<line x1="{x(0)}" x2="{x(0)}" y1="105" y2="365" '
             'stroke="#777" stroke-dasharray="6 5"/>']
    for i, row in enumerate(paired):
        y = 145 + 65 * i
        lo, hi = float(row["ci95_low"]) * 100, float(row["ci95_high"]) * 100
        value, p = float(row["accuracy_difference"]) * 100, float(row["exact_mcnemar_p"])
        require(-4 <= lo <= hi <= 4, "Interval outside plot bounds; expand axis")
        parts.append(f'<text x="30" y="{y+5}" font-size="17">{escape(NAMES[row["second"]])}</text>'
                     f'<line x1="{x(lo)}" x2="{x(hi)}" y1="{y}" y2="{y}" '
                     'stroke="#21618c" stroke-width="4"/>')
        for end in (lo, hi):
            parts.append(f'<line x1="{x(end)}" x2="{x(end)}" y1="{y-7}" y2="{y+7}" '
                         'stroke="#21618c" stroke-width="2"/>')
        parts.append(f'<circle cx="{x(value)}" cy="{y}" r="6" fill="#154360"/>'
                     f'<text x="890" y="{y+5}" font-size="15">{value:.2f} pp; p={p:.3f}</text>')
    parts.append('<line x1="300" x2="860" y1="385" y2="385" stroke="#333"/>')
    for tick in (-4, -2, 0, 2, 4):
        parts.append(f'<text x="{x(tick)}" y="415" text-anchor="middle" font-size="15">{tick}</text>')
    parts.append('<text x="580" y="446" font-size="17" text-anchor="middle">'
                 'Accuracy difference (percentage points)</text>'
                 '<text x="30" y="480" font-size="14">Bars: conservative at least 95% '
                 'paired-difference intervals; exact McNemar p-values.</text>'
                 '<text x="30" y="503" font-size="14">All intervals include zero. Random '
                 'comparisons are exploratory and unadjusted. No equivalence claim.</text></g></svg>')
    return "".join(parts) + "\n"


def build(data, output):
    by_policy, paired, correct, small = validate(data)
    output.mkdir(parents=True, exist_ok=True)
    columns = ("policy", "correct", "n", "accuracy_percent", "mean_e2e_ms",
               "pass_sd_ms", "p95_mean_ms", "requests_per_second",
               "peak_allocated_gib", "small_percent", "router_mean_ms")
    rows = []
    table = ["# Final evaluation summary", "",
             "| Policy | Correct | Accuracy (%) | Mean E2E ± pass SD (ms) | P95 (ms) | Requests/s | Peak GiB | Small (%) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for policy in POLICIES:
        r = by_policy[policy]
        row = dict(policy=policy, correct=correct[policy], n=500,
                   accuracy_percent=float(r["accuracy_mean"]) * 100,
                   mean_e2e_ms=float(r["latency_mean_ms_mean"]),
                   pass_sd_ms=float(r["latency_mean_ms_std"]),
                   p95_mean_ms=float(r["latency_p95_ms_mean"]),
                   requests_per_second=float(r["requests_per_second_mean"]),
                   peak_allocated_gib=float(r["peak_allocated_bytes_max"]) / 2**30,
                   small_percent=float(r["small_fraction"]) * 100,
                   router_mean_ms=r["router_latency_mean_ms_mean"])
        rows.append(row)
        table.append(f'| {NAMES[policy]} | {row["correct"]}/500 | {row["accuracy_percent"]:.2f} | '
                     f'{row["mean_e2e_ms"]:.3f} ± {row["pass_sd_ms"]:.3f} | '
                     f'{row["p95_mean_ms"]:.3f} | {row["requests_per_second"]:.3f} | '
                     f'{row["peak_allocated_gib"]:.3f} | {row["small_percent"]:.1f} |')
    table += ["", "T4; FP16; batch 1; greedy; max_new_tokens=8; both models resident; "
              "10 generation warm-ups per model, 10 feature warm-ups for routers, 3 passes. "
              "Variable question-specific input lengths; no measured token range in these aggregates.",
              "", "Mean/P95/rate are means of pass statistics; SD is across pass means, not a CI. "
              "Peak GiB includes resident weights. Repetitions do not increase the 500-question sample.",
              "", "Statistical outputs and input aggregates: Dingwen's final-router-analysis branch. "
              "This script validates aggregates and exact p-values; it does not audit raw logs "
              "or recompute confidence interval endpoints."]
    (output / "summary_tables.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    with (output / "final_comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (output / "accuracy_paired_intervals.svg").write_text(plot_svg(paired), encoding="utf-8")
    receipt = dict(question_count=500, subject_count=57, correct_counts=correct,
                   learned_small_count=small,
                   exact_pvalues={r["second"]: exact_mcnemar(int(r["first_only_correct"]),
                                                           int(r["second_only_correct"])) for r in paired},
                   confidence_intervals="Reused endpoints; not independently recomputed",
                   scope="Curated aggregate validation; no raw audit, training, GPU run or online W&B access",
                   input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(data.glob("*.csv"))})
    (output / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    print(json.dumps(build(args.data, args.output), indent=2))


if __name__ == "__main__":
    main()

