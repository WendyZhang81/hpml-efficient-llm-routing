"""Regenerate saved tables, report text and seven figure pairs on CPU only."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/reproduced_results"))
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = ROOT / "results/router_analysis/data"
    commands = [
        ["results/evaluation/code/summarize_evaluation.py", "--output", str(output / "evaluation")],
        ["results/router_analysis/code/write_report.py", "--data", str(data), "--output", str(output / "router_text")],
        ["results/router_analysis/code/plot_validation_sweep.py", "--output", str(output / "validation_figures")],
        ["results/router_analysis/code/plot_routing.py", "--data", str(data), "--output", str(output / "router_figures")],
    ]
    for command in commands:
        subprocess.run([sys.executable, *command], cwd=ROOT, check=True)
    print("Saved CPU-only reproductions to", output)


if __name__ == "__main__":
    main()
