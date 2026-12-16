"""Extract the saved W&B selection metadata and plot existing measurements only.

Usage: python plot_validation_sweep.py --output NEW_DIRECTORY
Requires matplotlib. No project imports, training, inference, or network calls.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1]/"provenance/wandb_learned_run.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    source = json.loads(raw)
    run = source["graphql_response"]["data"]["project"]["run"]
    config = {k: v["value"] for k, v in json.loads(run["config"]).items()}
    selection = config["router_training_metadata"]["threshold_selection"]
    rows = sorted(selection["results"], key=lambda r: r["threshold"])
    assert run["name"] == "c8emniiv" and run["state"] == "finished"
    assert len(rows) == 9 and [r["threshold"] for r in rows] == selection["candidate_thresholds"]
    assert config["threshold"] == selection["selected_threshold"] == 0.70
    assert config["router_training_metadata"]["threshold_status"] == "validation_selected"
    baseline = selection["always_large_validation_accuracy"]
    minimum = baseline - 0.03
    assert math.isclose(baseline, 0.645)
    for row in rows:
        assert 0 <= row["accuracy"] <= 1 and row["mean_e2e_latency"] > 0
        assert math.isclose(row["small_fraction"] + row["large_fraction"], 1)
        assert row["peak_gpu_memory"] > 0 and row["router_overhead"] >= 0
    chosen = next(r for r in rows if r["threshold"] == 0.70)
    eligible = [r for r in rows if r["accuracy"] >= minimum - 1e-12]
    assert min(eligible, key=lambda r: (r["mean_e2e_latency"], r["threshold"])) == chosen
    assert math.isclose(chosen["small_fraction"], 0.075)
    args.output.mkdir(parents=True, exist_ok=False)
    fields = {
        "threshold": "threshold", "accuracy": "validation_accuracy",
        "mean_e2e_latency": "mean_e2e_latency_ms", "p95_e2e_latency": "p95_e2e_latency_ms",
        "throughput": "throughput_requests_per_second", "router_overhead": "router_overhead_ms",
        "small_fraction": "small_model_routing_fraction", "large_fraction": "large_model_routing_fraction",
        "peak_gpu_memory": "peak_allocated_gpu_memory_bytes",
    }
    extra = ["peak_allocated_gpu_memory_gib", "accuracy_drop", "satisfies_accuracy_constraint",
             "selected", "across_pass_standard_deviations", "source_url", "source_field"]
    with (args.output / "validation_sweep.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields.values()) + extra)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{target: row.get(key, "MISSING") for key, target in fields.items()},
                "peak_allocated_gpu_memory_gib": row["peak_gpu_memory"] / 2**30,
                "accuracy_drop": row["accuracy_drop"],
                "satisfies_accuracy_constraint": row in eligible,
                "selected": row == chosen, "across_pass_standard_deviations": "MISSING",
                "source_url": source["source_url"],
                "source_field": "config.router_training_metadata.threshold_selection.results"})
    provenance = {
        "source_url": source["source_url"], "source_snapshot_sha256": hashlib.sha256(raw).hexdigest(),
        "retrieved_at_utc": source["retrieved_at_utc"], "local_raw_measurement_crosscheck": "MISSING",
        "data_origin": "Existing W&B learned-run selection metadata; not rerun measurements",
        "always_large_validation_accuracy": baseline, "minimum_validation_accuracy": minimum,
        "selected_threshold": 0.70, "constraint_satisfying_thresholds": [r["threshold"] for r in eligible],
        "missing_metrics": ["candidate across-pass SDs", "same-sweep baseline latency and other performance metrics"],
        "aggregation": "Per-pass latency, P95, throughput and router means averaged over three passes; memory is maximum.",
        "baseline_latency_in_figures": "None; no single-residency control mixed into these figures.",
    }
    (args.output / "data_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 14,
        "axes.labelsize": 12, "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    blue, orange, green = "#25608A", "#C55B28", "#187452"
    thresholds = [r["threshold"] for r in rows]
    accuracy = [r["accuracy"] for r in rows]
    latency = [r["mean_e2e_latency"] for r in rows]
    def canvas(title, xlabel, ylabel, threshold_axis=True):
        fig, ax = plt.subplots(figsize=(7.4, 5.1), layout="constrained")
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
        if threshold_axis:
            ax.set_xticks(thresholds)
            ax.axvline(0.70, color=green, linewidth=1, linestyle=":", alpha=0.7)
        return fig, ax
    def save(fig, name):
        fig.savefig(args.output / (name + ".png"), dpi=300)
        fig.savefig(args.output / (name + ".pdf"))
        plt.close(fig)
    def constraints(ax):
        ax.axhline(baseline, color="#555555", linestyle="--", label="Always-Large accuracy (64.5%)")
        ax.axhline(minimum, color=orange, linestyle=":", label="Minimum accuracy (61.5%)")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig, ax = canvas("Validation Accuracy Across Router Thresholds", "Routing threshold", "Validation accuracy")
    ax.plot(thresholds, accuracy, "o-", color=blue, label="Learned-router candidates")
    constraints(ax)
    ax.scatter([0.70], [chosen["accuracy"]], marker="*", s=220, color=green, zorder=5, label="Selected threshold (0.70)")
    ax.annotate("0.70: 65.0%", (0.70, chosen["accuracy"]), xytext=(-55, 15), textcoords="offset points", color=green)
    ax.set_ylim(0.55, 0.68)
    ax.legend(loc="center right")
    save(fig, "figure_1_threshold_accuracy")
    fig, ax = canvas("Validation Mean End-to-End Latency", "Routing threshold", "Mean E2E latency (ms)")
    ax.plot(thresholds, latency, "o-", color=blue, label="Learned-router candidates")
    ax.scatter([0.70], [chosen["mean_e2e_latency"]], marker="*", s=220, color=green, zorder=5, label="Selected threshold (0.70)")
    ax.annotate("0.70: 101.63 ms", (0.70, chosen["mean_e2e_latency"]), xytext=(-105, 17), textcoords="offset points", color=green)
    ax.set_ylim(65, 113)
    ax.legend(loc="upper left")
    save(fig, "figure_2_threshold_latency")
    fig, ax = canvas("Model Routing Fractions Across Thresholds", "Routing threshold", "Fraction of validation requests")
    for key, label, color, marker in [("small_fraction", "Small model", blue, "o"), ("large_fraction", "Large model", orange, "s")]:
        ax.plot(thresholds, [r[key] for r in rows], marker=marker, color=color, label=label)
        ax.scatter([0.70], [chosen[key]], marker="*", s=200, color=green, zorder=5)
    ax.annotate("0.70: 7.5% small", (0.70, 0.075), xytext=(-110, 22), textcoords="offset points", color=green)
    ax.annotate("0.70: 92.5% large", (0.70, 0.925), xytext=(-125, -32), textcoords="offset points", color=green)
    ax.plot([], [], marker="*", linestyle="none", color=green, markersize=11, label="Selected threshold (0.70)")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(-0.05, 1.12)
    ax.legend(loc="upper center", ncol=3)
    save(fig, "figure_3_threshold_routing_fraction")
    fig, ax = canvas("Validation Accuracy-Latency Trade-off", "Mean E2E latency (ms)", "Validation accuracy", False)
    for feasible, label, color, marker in [(False, "Fails accuracy constraint", orange, "x"), (True, "Meets accuracy constraint", blue, "o")]:
        points = [r for r in rows if (r in eligible) == feasible]
        ax.scatter([r["mean_e2e_latency"] for r in points], [r["accuracy"] for r in points], color=color, marker=marker, s=65, label=label)
    constraints(ax)
    offsets = [(5, 18), (35, 0), (-28, -28), (38, -30), (13, -12), (35, 20), (-60, 30), (-38, -30), (25, 15)]
    for row, offset in zip(rows, offsets):
        ax.annotate(f'{row["threshold"]:.2f}', (row["mean_e2e_latency"], row["accuracy"]), xytext=offset,
            textcoords="offset points", fontsize=9, arrowprops={"arrowstyle": "-", "color": "#777777", "linewidth": 0.7})
    ax.scatter([chosen["mean_e2e_latency"]], [chosen["accuracy"]], marker="*", s=240, color=green, zorder=5, label="Selected threshold (0.70)")
    ax.set(xlim=(65, 112), ylim=(0.54, 0.685))
    ax.legend(loc="center right", fontsize=8)
    save(fig, "figure_4_accuracy_latency_tradeoff")
    print(f"Validated nine candidates and generated CSV, provenance, four PNGs and four PDFs in {args.output}")


if __name__ == "__main__":
    main()
