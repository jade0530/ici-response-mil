"""Run with python -m tests.smoke from the repository root."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import torch
import yaml

from SP_MoE.data.dataset import Patients, load_manifest
from SP_MoE.data.sampling import bag_rng, select_cells
from SP_MoE.data.splits import assign
from SP_MoE.models.s0 import S0, masked_mean


def cli(*args):
    subprocess.run([sys.executable, "-m", "SP_MoE", *map(str, args)], check=True)


def main():
    torch.set_num_threads(1)
    config = yaml.safe_load(Path("s0.yaml").read_text())
    assert sum(p.numel() for p in S0(config).parameters()) == 785409
    config.update(epochs=2, lr=0.001, validation_fraction=0.33)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        rng = np.random.default_rng(815)
        records, split_rows = [], []
        names = [f"g{i:04d}" for i in range(3050)]
        for patient in range(12):
            for sample in range(2 if patient == 0 else 1):
                n = 20 + 21 * patient
                counts = rng.poisson(1, (n, len(names)))
                counts[:, :100] += 15 * (patient % 2)
                order = np.arange(len(names))[::(-1 if sample else 1)]
                identifier = f"s{patient}-{sample}"
                filename = f"{identifier}.h5ad"
                ad.AnnData(csr_matrix(np.log1p(counts[:, order]).astype(np.float32)),
                           var=pd.DataFrame(index=np.asarray(names)[order])).write_h5ad(root / filename)
                records.append(dict(cohort="synthetic", patient_id=f"p{patient}",
                                    sample_id=identifier, file=filename, n_cells=n,
                                    response="R" if patient % 2 else "NR"))
                split_rows.append(dict(cohort="synthetic", sample_id=identifier,
                                       partition="train" if patient < 8 else "validation"))
        pd.DataFrame(records).to_csv(root / "source.tsv", sep="\t", index=False)
        split_path = root / "split.tsv"
        pd.DataFrame(split_rows).to_csv(split_path, sep="\t", index=False)
        (root / "config.yaml").write_text(yaml.safe_dump(config))
        cli("prepare", "--config", root / "config.yaml", "--manifest",
                      root / "source.tsv", "--root", root, "--split", split_path,
                      "--provenance", "Synthetic natural-log1p fixture", "--output",
                      root / "prep")
        meta = json.loads((root / "prep/feature_selection_metadata.json").read_text())
        assert meta["n_training_cells"] == sum(row["n_cells"] for row in records[:9])
        original = (root / "prep/selected_hvgs.tsv").read_bytes()
        held_out = root / records[-1]["file"]
        held_out.unlink()
        cli("prepare", "--config", root / "config.yaml", "--manifest", root / "source.tsv",
            "--root", root, "--split", split_path, "--provenance", "Synthetic fixture",
            "--output", root / "prep2")
        assert original == (root / "prep2/selected_hvgs.tsv").read_bytes()
        ad.AnnData(csr_matrix(np.log1p(counts[:, order]).astype(np.float32)),
                   var=pd.DataFrame(index=np.asarray(names)[order])).write_h5ad(held_out)

        split_rows[1]["partition"] = "validation"
        pd.DataFrame(split_rows).to_csv(root / "leak.tsv", sep="\t", index=False)
        samples = load_manifest(root / "source.tsv")
        assigned, diagnostic = assign(samples, [], 8173, 0.33, root / "leak.tsv")
        assert diagnostic["existing_overlap"] and assigned.groupby("patient_key").partition.nunique().max() == 1
        genes = pd.read_csv(root / "prep/selected_hvgs.tsv", sep="\t").gene
        patients = Patients(samples, root, genes)
        key = next(iter(patients.groups))
        values, _ = patients.bag(key, bag_rng(1, key, 1), 128, "uniform")
        sample = ad.read_h5ad(root / records[1]["file"])
        np.testing.assert_array_equal(values[20:], sample[:, list(genes)].X.toarray())
        assert values.shape == (40, 3000)
        a = select_cells([200], bag_rng(1, key, 1), 128, "uniform")[0]
        b = select_cells([200], bag_rng(1, key, 2), 128, "uniform")[0]
        assert len(set(a)) == 128 and not np.array_equal(a, b)

        model = S0(config).eval()
        cells = torch.randn(2, 5, 3000)
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        logits, _ = model(cells, mask)
        torch.testing.assert_close(model(cells.flip(1), mask.flip(1))[0], logits)
        torch.testing.assert_close(model(cells[0:1, :3], mask[0:1, :3])[0], logits[:1])
        torch.testing.assert_close(masked_mean(torch.tensor([[[2.], [4.], [99.]]]),
                                               torch.tensor([[True, True, False]])),
                                   torch.tensor([[3.]]))
        logits.sum().backward()
        assert model.encoder[0].weight.grad.abs().sum() > 0

        for run in ("run", "repeat"):
            cli("train", "--prepared", root / "prep", "--seed", 1, "--output", root / run)
        history = pd.read_csv(root / "run/training_history.tsv", sep="\t")
        # Optimization sanity check on eight fixed bags with a known feature signal.
        torch.manual_seed(7)
        overfit = S0(config)
        optimizer = torch.optim.AdamW(overfit.parameters(), lr=0.001)
        x = torch.rand(8, 8, config["n_hvg"]) * 0.1
        y = torch.arange(8).remainder(2).float()
        x[:, :, :50] += 2 * y[:, None, None]
        valid_mask = torch.ones((8, 8), dtype=torch.bool)
        criterion = torch.nn.BCEWithLogitsLoss()
        initial_bce = criterion(overfit(x, valid_mask)[0], y).item()
        for _ in range(50):
            overfit.train()
            optimizer.zero_grad(set_to_none=True)
            criterion(overfit(x, valid_mask)[0], y).backward()
            optimizer.step()
        overfit.eval()
        final_logits = overfit(x, valid_mask)[0]
        final_bce = criterion(final_logits, y).item()
        assert final_bce < 0.1 * initial_bce and (final_logits.ge(0) == y.bool()).all()
        cli("evaluate", "--prepared", root / "prep", "--checkpoint",
            root / "run/best_checkpoint.pt", "--output", root / "evaluation")
        for name in ("training_history.tsv", "patient_predictions.tsv", "subgroup_metrics.tsv"):
            assert (root / "run" / name).read_bytes() == (root / "repeat" / name).read_bytes()
        assert (root / "run/patient_predictions.tsv").read_bytes() == (
            root / "evaluation/patient_predictions.tsv").read_bytes()
        result = json.loads((root / "run/metrics.json").read_text())
        print(json.dumps(dict(overfit_initial_bce=initial_bce, overfit_final_bce=final_bce,
                              first_train_bce=history.train_bce.iloc[0],
                              last_train_bce=history.train_bce.iloc[-1],
                              preparation_seconds=meta["elapsed_seconds"], **result), indent=2))


if __name__ == "__main__":
    main()
