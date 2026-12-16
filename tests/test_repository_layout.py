"""CPU-only checks for legacy entry points and the recorded six-policy config."""
import hashlib
import importlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]


class RepositoryLayoutTests(unittest.TestCase):
    def test_legacy_imports_share_globals_and_data_paths(self):
        # Data preparation remains optional: this check never loads a dataset.
        with patch.dict(sys.modules, {"datasets": types.SimpleNamespace(load_dataset=None)}):
            for name in ("gpu_smoke", "run_routed", "training_labels", "threshold_sweep", "prepare_mmlu"):
                with self.subTest(module=name):
                    legacy = importlib.import_module(name)
                    source = importlib.import_module("src.hpml." + name)
                    self.assertIs(legacy, source)
                    if hasattr(source, "DATA_DIR"):
                        self.assertEqual(source.DATA_DIR, ROOT / "data")
                    if name == "prepare_mmlu":
                        self.assertEqual(source.OUTPUT_DIR, ROOT / "data")

    def test_legacy_and_source_cli_help_match(self):
        for name in ("gpu_smoke", "run_routed", "training_labels", "threshold_sweep"):
            with self.subTest(module=name):
                legacy = subprocess.check_output([sys.executable, name + ".py", "--help"], cwd=ROOT, text=True)
                source = subprocess.check_output([sys.executable, "-m", "src.hpml." + name, "--help"], cwd=ROOT, text=True)
                self.assertEqual(legacy, source)

    def test_config_matches_archived_final_run_manifests(self):
        import model_api
        config = json.loads((ROOT / "configs/final_test.json").read_text())
        self.assertEqual(config["model_ids"], model_api.MODEL_IDS)
        self.assertEqual(config["generation_settings"], model_api.GENERATION_SETTINGS)
        self.assertEqual(hashlib.sha256((ROOT / config["questions"]).read_bytes()).hexdigest(), config["questions_sha256"])
        self.assertEqual(len(config["policies"]), 6)
        for policy in config["policies"]:
            with self.subTest(policy=policy["name"]):
                archive = ROOT / "documents/experiment_artifacts" / ("final_test_002_" + policy["name"] + ".zip")
                with zipfile.ZipFile(archive) as z:
                    names = [name for name in z.namelist() if name.endswith("/manifest.json")]
                    self.assertEqual(len(names), 1)
                    recorded = json.loads(z.read(names[0]))
                for key in ("model_ids", "generation_settings", "dtype", "batch_size", "residency", "repetitions", "wandb_mode"):
                    self.assertEqual(config[key], recorded[key], key)
                self.assertEqual(config["warmup"], recorded["warmup_per_loaded_model"])
                self.assertEqual(policy["seed"], recorded["seed"])
                self.assertEqual(policy.get("model"), recorded.get("model"))
                self.assertEqual(policy.get("router"), recorded.get("router"))
                if policy.get("router") == "learned":
                    self.assertEqual(config["frozen_router"]["sha256"], recorded["router_artifact_sha256"])
                    self.assertEqual(config["frozen_router"]["threshold"], recorded["threshold"])
                if policy.get("router") == "random":
                    self.assertEqual(policy["small_probability"], recorded["small_probability"])

    def test_final_runner_defaults_to_print_only(self):
        with tempfile.TemporaryDirectory() as folder:
            missing_artifact = Path(folder) / "not-loaded.joblib"
            output = Path(folder) / "not-created"
            result = subprocess.check_output([
                sys.executable, "scripts/run_final_test.py", "--router-artifact", str(missing_artifact),
                "--output", str(output)], cwd=ROOT, text=True)
            commands = [shlex.split(line) for line in result.splitlines() if not line.startswith("#")]
            self.assertEqual(len(commands), 6)
            self.assertFalse(output.exists())
            self.assertFalse(missing_artifact.exists())
            for command in commands:
                self.assertEqual(command[1], "benchmark.py")
                self.assertEqual(command[command.index("--repetitions") + 1], "3")
                self.assertEqual(command[command.index("--residency") + 1], "both")
            random = [c for c in commands if "random" in c]
            self.assertEqual([c[c.index("--seed") + 1] for c in random], ["42", "43", "44"])


if __name__ == "__main__":
    unittest.main()
