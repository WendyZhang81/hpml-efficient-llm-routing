"""Print the six recorded benchmark commands; GPU execution requires --execute."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/repro_final_test"))
    parser.add_argument("--execute", action="store_true", help="Actually run GPU benchmarks")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/final_test.json").read_text())
    # Resolve relative inputs against the same root as the legacy benchmark CLI.
    artifact = (ROOT / args.router_artifact).resolve()
    output = (ROOT / args.output).resolve()
    if args.execute:
        if output.exists():
            parser.error("Use a new output directory")
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != config["frozen_router"]["sha256"]:
            parser.error("Frozen-router hash mismatch")
        if hashlib.sha256((ROOT / config["questions"]).read_bytes()).hexdigest() != config["questions_sha256"]:
            parser.error("Test-split hash mismatch")
    print("# Run from the repository root; default is print-only.", flush=True)
    for policy in config["policies"]:
        command = [sys.executable, "benchmark.py"]
        if "model" in policy:
            command += ["--model", policy["model"]]
        else:
            command += ["--router", policy["router"]]
            if policy["router"] == "learned":
                command += ["--router-artifact", str(artifact)]
            if policy["router"] == "random":
                command += ["--small-probability", str(policy["small_probability"])]
        for key in ["questions", "residency", "warmup", "repetitions", "wandb_mode"]:
            command += ["--" + key.replace("_", "-"), str(config[key])]
        command += ["--seed", str(policy["seed"]), "--output", str(output / policy["name"])]
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
