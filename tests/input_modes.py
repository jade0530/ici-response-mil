"""Check source parity using sparse H5AD fixtures with interleaved sample cells."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import yaml

from SP_MoE.data.dataset import ExpressionSource, Patients
from SP_MoE.data.sampling import bag_rng
from tests.smoke import cli


def main():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        folder = root / "samples"
        folder.mkdir()
        rng = np.random.default_rng(71)
        datasets = []
        for i in range(20):
            for j in range(2 if i == 0 else 1):
                cohort = "study-a" if i < 10 else "study-b"
                sample = f"s{i % 10}-{j}"
                obs = pd.DataFrame({
                    "dataset_id": cohort, "patient_id": f"p{i % 10}",
                    "sample_id": sample, "Response": "NR" if i % 2 else "R",
                    "Cancer type": "A" if i < 10 else "B", "Tissue": "Tumor",
                    "ICI_phase": "pre",
                }, index=[f"c{i}-{j}-{k}" for k in range(27)])
                matrix = csr_matrix(np.log1p(rng.poisson(1, (27, 80))).astype(np.float32))
                data = ad.AnnData(matrix, obs=obs)
                datasets.append(data)
                if i == 0 and j == 0:
                    ad.AnnData(matrix).write_h5ad(folder / "0-0.h5ad")
                    obs.iloc[:1].assign(n_cells=len(obs)).to_csv(
                        folder / "0-0.metadata.csv", index=False)
                else:
                    data.write_h5ad(folder / f"{i}-{j}.h5ad")
        combined_path = root / "combined.h5ad"
        combined = ad.concat(datasets)
        # Interleave samples while preserving the within-sample row order.
        order = np.arange(combined.n_obs).reshape(len(datasets), 27).T.ravel()
        combined[order].write_h5ad(combined_path)
        config = yaml.safe_load(Path("s0.yaml").read_text())
        config.update(n_hvg=20, epochs=1, eval_bags=2)
        (root / "config.yaml").write_text(yaml.safe_dump(config))
        for name, source in (("folder", folder), ("combined", combined_path)):
            cli("prepare", "--config", root / "config.yaml", "--input", source,
                "--provenance", "Synthetic fixture", "--output", root / name)
        selected = pd.read_csv(root / "combined/selected_hvgs.tsv", sep="\t", dtype={"gene": str})
        pd.testing.assert_frame_equal(
            selected, pd.read_csv(root / "folder/selected_hvgs.tsv", sep="\t", dtype={"gene": str}))
        split = pd.read_csv(root / "combined/split_manifest.tsv", sep="\t")
        pd.testing.assert_frame_equal(
            split.drop(columns="file"),
            pd.read_csv(root / "folder/split_manifest.tsv", sep="\t").drop(columns="file"))
        assert split.groupby("patient_key").partition.nunique().max() == 1
        assert split.patient_key.nunique() == 20
        assert split.loc[split.partition == "validation"].drop_duplicates(
            "patient_key").cancer_type.value_counts().to_dict() == {"A": 2, "B": 2}
        assert split.loc[split.partition == "validation"].drop_duplicates(
            "patient_key").groupby(["cancer_type", "response"]).size().eq(1).all()
        with ExpressionSource(folder) as folder_source, ExpressionSource(combined_path) as combined_source:
            a = Patients(folder_source.samples(), folder_source, selected.gene)
            b = Patients(combined_source.samples(), combined_source, selected.gene)
            for key in a.groups:
                values, label = a.bag(key, bag_rng(1, key, 0), 30, "uniform")
                other_values, other_label = b.bag(key, bag_rng(1, key, 0), 30, "uniform")
                np.testing.assert_array_equal(values, other_values)
                assert label == other_label
        direct = ("train", "--input", combined_path, "--config", root / "config.yaml")
        cli(*direct, "--seed", 1, "--output", root / "run")
        cache, = (root / ".prepared").iterdir()
        artifacts = ["split_manifest.tsv", "selected_hvgs.tsv"]
        times = [(cache / name).stat().st_mtime_ns for name in artifacts]
        cli(*direct, "--seed", 42, "--output", root / "repeat")
        assert list((root / ".prepared").iterdir()) == [cache]
        assert [(cache / name).stat().st_mtime_ns for name in artifacts] == times
        for name in artifacts:
            expected = (root / "combined" / name).read_bytes()
            assert (root / "run" / name).read_bytes() == (root / "repeat" / name).read_bytes() == expected
        cli("evaluate", "--prepared", cache, "--checkpoint",
            root / "run/best_checkpoint.pt", "--output", root / "eval")
        assert (root / "run/patient_predictions.tsv").read_bytes() == (
            root / "eval/patient_predictions.tsv").read_bytes()
        report = json.loads((root / "combined/data_audit.json").read_text())
        assert report["expression_mode"] == "combined_h5ad"
        # A changed input must not reuse an explicitly pinned preparation.
        os.utime(combined_path, None)
        invalid = subprocess.run([sys.executable, "-m", "SP_MoE", *map(str, direct),
                                  "--seed", "43", "--output", str(root / "invalid"),
                                  "--prepared", str(cache)], capture_output=True, text=True)
        assert invalid.returncode and "does not match the current inputs" in invalid.stderr
        assert not (root / "invalid").exists()
        print("Both H5AD modes match. Direct training prepares once, reuses across seeds, "
              "and rejects a stale pinned cache.")


if __name__ == "__main__":
    main()
