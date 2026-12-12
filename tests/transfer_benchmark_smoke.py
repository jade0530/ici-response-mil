"""End-to-end check of the audited, resumable benchmark command."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml

from SP_MoE.__main__ import sha256
from tests.transfer_smoke import cli, fixture, table


def run():
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = yaml.safe_load(Path("s0.yaml").read_text())
        model.update(n_hvg=8, epochs=1, eval_bags=1, seeds=[1])
        options = yaml.safe_load(Path("transfer.yaml").read_text())
        options.update(shots=[0, 1], support_seeds=[11], adaptation_epochs=1,
                       diagnostic_baselines=False, bootstrap_reps=0)
        model_path, options_path = root / "model.yml", root / "options.yml"
        model_path.write_text(yaml.safe_dump(model))
        options_path.write_text(yaml.safe_dump(options))
        input_file = fixture(root)
        args = ("benchmark", "--input", input_file, "--config", model_path, "--transfer-config",
                options_path, "--provenance", "Synthetic log1p fixture", "--globally-fitted", "no")
        audit_only = root / "audit-only"
        cli(*args, "--output", audit_only, "--audit-only")
        assert (audit_only / "plan/domain_audit/domain_eligibility.tsv").is_file()
        assert not (audit_only / "plan/results").exists()

        output = root / "benchmark"
        plan = output / "plan"

        def approve(prompt):
            assert (plan / "domain_audit/domain_eligibility.tsv").is_file()
            assert (plan / "few_shot_eligibility.tsv").is_file()
            assert not (plan / "results").exists()
            return "yes"

        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", side_effect=approve):
            cli(*args, "--output", output)

        saved = json.loads((plan / "plan.json").read_text())
        source_results = table(output / "summary/transfer_summary.tsv")
        few_shot_results = table(output / "summary/few_shot_summary.tsv")
        assert set(source_results.setting.str[:2]) == {"T1", "T2"}
        assert len(source_results) == saved["source_training_runs"]
        assert len(few_shot_results) == saved["few_shot_runs"]
        assert set(few_shot_results.strategy) == {"T3-0", "T3-1", "T3-2", "T3-3", "T3-4"}
        checkpoints = list(plan.glob("results/T3/*/*/*/*/*/*/source_checkpoint.json"))
        for path in checkpoints:
            source = json.loads(path.read_text())
            source_checkpoint = Path(source["path"])
            assert source_checkpoint.is_relative_to((plan / "results/T2").resolve())
            assert source_checkpoint.name == "best_checkpoint.pt"
            assert sha256(source_checkpoint) == source["sha256"]

        with patch("SP_MoE.transfer.benchmark.source_run", side_effect=AssertionError("source reran")), \
             patch("SP_MoE.transfer.benchmark.target_run", side_effect=AssertionError("adaptation reran")), \
             patch("SP_MoE.transfer.benchmark.summarize", side_effect=AssertionError("summary reran")):
            cli(*args, "--output", output, "--reviewed")

        options["threshold"] = 0.6
        options_path.write_text(yaml.safe_dump(options))
        try:
            cli(*args, "--output", output, "--reviewed")
        except ValueError as error:
            assert "Existing audit differs in transfer" in str(error)
        else:
            raise AssertionError("Benchmark reused an audit with changed settings")
    print("PASS: audit before execution, complete eligible grid, checkpoint reuse, and safe resume.")


if __name__ == "__main__":
    run()
