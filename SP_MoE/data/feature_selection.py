import numpy as np
import pandas as pd

from .dataset import ExpressionSource


def select_hvgs(training_samples, root, n_hvg, chunk_size=512):
    """Stream Seurat dispersion statistics from natural-log1p normalized X."""
    source = root if isinstance(root, ExpressionSource) else ExpressionSource(root)
    genes = None
    n_cells = 0
    for row in training_samples.itertuples(index=False):
        with source.sample(row) as data:
            if genes is None:
                genes = data.var_names.copy()
                sums = np.zeros(len(genes))
                squares = np.zeros(len(genes))
            columns = data.var_names.get_indexer(genes)
            if len(data.var_names) != len(genes) or (columns < 0).any():
                raise ValueError("Expected a common harmonized vocabulary")
            for start in range(0, data.n_obs, chunk_size):
                x = data.read(slice(start, start + chunk_size), columns).astype(np.float64)
                if (x.data < 0).any() or not np.isfinite(x.data).all():
                    raise ValueError("Expected finite nonnegative log1p expression")
                # Undo log only in this calculation. The model still sees stored X.
                x.data = np.expm1(x.data)
                sums += np.asarray(x.sum(0)).ravel()
                squares += np.asarray(x.power(2).sum(0)).ravel()
                n_cells += x.shape[0]
    if n_cells < 2:
        raise ValueError("HVG fitting requires at least two training cells")
    if n_hvg is None:
        expressed = pd.DataFrame({"gene": genes[sums > 0], "source_unlogged_mean": sums[sums > 0] / n_cells})
        if expressed.empty:
            raise ValueError("No expressed genes in source training")
        expressed.insert(0, "feature_index", np.arange(len(expressed)))
        return expressed, {"method": "all source-expressed genes", "n_training_cells": n_cells,
                           "n_input_genes": len(genes), "chunk_size": chunk_size}
    mean = sums / n_cells
    variance = np.maximum(0, squares - sums * mean) / (n_cells - 1)
    stats = pd.DataFrame({"gene": genes, "mean_log1p": np.log1p(mean),
                          "variance_unlogged": variance})
    valid = (mean > 0) & (variance > 0)
    stats["log_dispersion"] = np.nan
    stats.loc[valid, "log_dispersion"] = np.log(variance[valid] / mean[valid])
    bins = pd.cut(stats.mean_log1p, bins=20)
    groups = stats.groupby(bins, observed=True).log_dispersion
    center, scale = groups.transform("mean"), groups.transform("std")
    stats["normalized_dispersion"] = (stats.log_dispersion - center) / scale
    stats.loc[groups.transform("count").eq(1) & valid, "normalized_dispersion"] = 1.0
    eligible = stats.dropna(subset=["normalized_dispersion"])
    if len(eligible) < n_hvg:
        raise ValueError(f"Only {len(eligible)} genes have finite dispersion")
    # Explicit tie break, with a stable input feature order shared by all runs.
    selected = eligible.sort_values(["normalized_dispersion", "gene"],
                                    ascending=[False, True]).head(n_hvg)
    selected = selected.reset_index(drop=True)
    selected.insert(0, "feature_index", np.arange(n_hvg))
    return selected, {"method": "streaming Seurat-style normalized log dispersion",
                      "n_training_cells": n_cells, "n_input_genes": len(genes),
                      "mean_bins": 20, "chunk_size": chunk_size}
