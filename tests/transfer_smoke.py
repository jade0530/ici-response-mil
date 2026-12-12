"""Synthetic T1, T2, and T3 CLI integration and leakage checks."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import torch
import yaml

from SP_MoE.data.dataset import ExpressionSource
from SP_MoE.data.feature_selection import select_hvgs
from SP_MoE.models.s0 import S0
from SP_MoE.transfer.__main__ import main
from SP_MoE.transfer.adaptation import STRATEGIES, parameter_groups
from SP_MoE.transfer.pipeline import fold_inputs
from SP_MoE.transfer.splits import few_shot


def cli(*args):
    with patch.object(sys, "argv", ["SP_MoE.transfer", *map(str, args)]):
        main()


def table(path):
    return pd.read_csv(path, sep="\t")


def fixture(root):
    rng = np.random.default_rng(2)
    records = []
    for study, cancer in [("C1", "A"), ("C2", "A"), ("C3", "B"), ("C4", "B"), ("C1", "B")]:
        for i in range(8):
            label = "NR" if i % 2 else "R"
            identifier = f"{cancer}-{i}"
            # Independently reused local IDs, plus one verified cross-cohort duplicate.
            global_id = "linked-A0" if cancer == "A" and i == 0 else ""
            for sample in range(2 if i == 0 else 1):
                base = dict(dataset_id=study, patient_id=identifier, global_patient_id=global_id,
                            sample_id=f"{identifier}-{sample}", Response=label,
                            **{"Cancer type": cancer, "Response definition": "RECIST",
                               "ICI treatment type": "PD1", "Technology": study})
                records.extend([base] * 11)
    obs = pd.DataFrame(records, index=[f"cell-{i}" for i in range(len(records))])
    x = rng.poisson(1, (len(obs), 45))
    x[obs.Response.eq("R"), :5] += 2
    data = ad.AnnData(csr_matrix(np.log1p(x).astype(np.float32)), obs=obs)
    path = root / "combined.h5ad"
    data.write_h5ad(path)
    return path


def run():
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = fixture(root)
        model = yaml.safe_load(Path("s0.yaml").read_text())
        model.update(n_hvg=12, epochs=1, eval_bags=2, seeds=[1])
        options = yaml.safe_load(Path("transfer.yaml").read_text())
        options.update(shots=[0, 1, 3], support_seeds=[11, 23], adaptation_epochs=1,
                       bootstrap_reps=3, small_domain_per_class=2, representation_probes=True,
                       support_modes=["balanced", "natural"])
        model_file, options_file = root / "model.yaml", root / "options.yaml"
        model_file.write_text(yaml.safe_dump(model))
        options_file.write_text(yaml.safe_dump(options))
        plan = root / "plan"
        cli("plan", "--input", data, "--config", model_file, "--transfer-config", options_file,
            "--output", plan, "--provenance", "Synthetic natural-log1p input",
            "--globally-fitted", "no", "--endpoint", "unrestricted", "matched")
        folds = table(plan / "experiment_manifest.tsv")
        def pick(setting, target):
            return folds.loc[folds.setting.eq(setting) & folds.target.eq(target)
                             & folds.endpoint_setting.eq("unrestricted"), "fold"].item()
        t1, t2, strict = pick("T1-A", "C1"), pick("T2-A", "A"), pick("T2-B", "A")
        for fold in (t1, t2, strict):
            _, info, _, (train, validation, target) = fold_inputs(plan, fold)
            keys = [set(x.patient_key) for x in (train, validation, target)]
            assert not keys[0] & keys[1] and not (keys[0] | keys[1]) & keys[2]
            if fold == t1:
                assert "global:linked-A0" in keys[2]
                assert "C1" not in set(train.cohort) | set(validation.cohort)
            if fold == t2:
                assert "A" not in set(train.cancer_type) | set(validation.cancer_type)
                assert "C1" in info["shared_cohorts"]
            if fold == strict:
                assert not info["shared_cohorts"]
        with ExpressionSource(data) as expression:
            _, _, _, (training, validation, target) = fold_inputs(plan, t2)
            with patch.object(expression, "sample", wraps=expression.sample) as reads:
                _, fitted = select_hvgs(training, expression, model["n_hvg"])
            actual = {calls.args[0].patient_key for calls in reads.call_args_list}
            assert actual == set(training.patient_key)
            assert fitted["n_training_cells"] == training.n_cells.sum()
            assert not actual & (set(target.patient_key) | set(validation.patient_key))
        schedules = list(few_shot(target, options, 11, "balanced"))
        repeat = list(few_shot(target, options, 11, "balanced"))
        assert len({frozenset(q.patient_key) for _, _, q, _ in schedules}) == 1
        previous = set()
        for (k, support, query, reason), (_, support_repeat, query_repeat, _) in zip(schedules, repeat):
            assert set(query.patient_key) == set(query_repeat.patient_key)
            if not reason:
                current = set(support.patient_key)
                assert current == set(support_repeat.patient_key)
                assert previous <= current and not current & set(query.patient_key)
                assert len(current) == 2 * k
                previous = current
        for method in STRATEGIES:
            net = S0(model)
            parameter_groups(net, method, options)
            trainable = {name for name, p in net.named_parameters() if p.requires_grad}
            if method == "T3-1":
                assert trainable == {"classifier.weight", "classifier.bias"}
            elif method == "T3-2":
                assert trainable == {name for name, _ in net.named_parameters()
                                     if name.startswith(("classifier.", "encoder.4.", "encoder.5."))}
            else:
                assert len(trainable) == len(list(net.parameters()))

        for fold in (t1, pick("T1-B", "C1"), t2):
            cli("run", "--plan", plan, "--fold", fold, "--seed", 1)
        source = plan / "results/T2" / t2 / "1"
        history = table(source / "training_history.tsv")
        source_val = json.loads((source / "source_validation_metrics.json").read_text())
        assert np.isclose(history.auprc.iloc[0], source_val["auprc"])
        assert (source / "representation_probes.tsv").exists()
        assert set(table(source / "baseline_metrics.tsv").model) == {"B0", "B1-clinical", "B1-technical", "B2"}
        unseen = table(plan / "results/T1" / t1 / "1" / "baseline_unseen_categories.tsv")
        assert unseen.loc[unseen.field.eq("cohort") & unseen.partition.eq("target"),
                          "patients_with_unseen_value"].item() > 0
        cli("adapt", "--plan", plan, "--fold", t2, "--seed", 1, "--support-seed", 11, "--shots", 0)
        cli("adapt", "--plan", plan, "--fold", t2, "--seed", 1, "--support-seed", 11, "--shots", 1)
        for method in STRATEGIES:
            path = plan / "results/T3" / t2 / "balanced/1/11" / method / "1"
            paired = table(path / "paired_query_predictions.tsv")
            assert {"zero_shot_probability", "target_only_probability"} <= set(paired)
            split = table(path / "support_query_manifest.tsv")
            assert split.groupby("patient_key").partition.nunique().max() == 1
            assert set(paired.patient_key) == set(split.loc[split.partition.eq("query"), "patient_key"])
        report = root / "summary"
        cli("summarize", "--plan", plan, "--output", report)
        assert len(table(report / "transfer_summary.tsv")) == 3
        assert len(table(report / "few_shot_summary.tsv")) == 5
        assert len(table(report / "t1_paired_differences.tsv")) == 1
        assert len(list(report.glob("*.svg"))) == 5
    print("PASS: source-only feature fitting, disjoint folds, linked patients, closed-set probes, "
          "diagnostic baselines, nested support, frozen parameters, paired query evaluation and reports.")


if __name__ == "__main__":
    run()
