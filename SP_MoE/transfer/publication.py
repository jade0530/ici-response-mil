"""Headless figures from recovered cache tables only."""
from collections.abc import Mapping
import hashlib
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

COLORS = {"S0": "#D55E00", "B0": "#777777", "B1-clinical": "#CC79A7",
          "B1-technical": "#56B4E9", "B2": "#009E73",
          "T1-A": "#0072B2", "T1-B": "#D55E00", "T2-A": "#0072B2", "T2-B": "#D55E00",
          "T3-0": "#777777", "T3-1": "#0072B2", "T3-2": "#009E73", "T3-3": "#D55E00",
          "T3-4": "#AA4499", "R": "#0072B2", "NR": "#D55E00"}
STRATEGIES = {"T3-0": "Zero-shot", "T3-1": "Classifier only", "T3-2": "Partial fine-tuning",
              "T3-3": "Full fine-tuning", "T3-4": "Target only"}


def slug(value):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", str(value)).strip("-") or "unknown"


def palette(name):
    if name in COLORS:
        return COLORS[name]
    return ["#332288", "#88CCEE", "#44AA99", "#DDCC77"][int(hashlib.sha256(
        str(name).encode()).hexdigest()[:4], 16) % 4]


def study_id(study):
    return hashlib.sha256(str(study).encode()).hexdigest()[:8]


def filtered(data, column):
    if column not in data:
        return data.iloc[:0]
    return data[data[column].notna()]


class Figures:
    def __init__(self, summary, output, experiment_id=None, *, relative_only=False):
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        available = {font.name for font in font_manager.fontManager.ttflist}
        self.plt = plt
        plt.rcParams.update({"font.family": "Arial" if "Arial" in available else "DejaVu Sans",
                            "font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8,
                            "axes.spines.top": False, "axes.spines.right": False,
                            "legend.frameon": False, "figure.dpi": 120, "pdf.fonttype": 42,
                            "savefig.dpi": 300, "axes.axisbelow": True})
        self.summary = summary if isinstance(summary, Mapping) else Path(summary)
        self.output = Path(output)
        self.log = []
        self.experiment_id = experiment_id
        self.relative_only = relative_only

    def table(self, name):
        if isinstance(self.summary, Mapping):
            return pd.DataFrame(self.summary.get(name, []))
        path = self.summary / f"{name}.tsv"
        return pd.read_csv(path, sep="\t") if path.is_file() else pd.DataFrame()

    def record(self, name, state, reason=""):
        self.log.append(dict(figure=name, status=state, detail=reason))
        if state == "failed":
            warnings.warn(f"{name}: {reason}. The input cache is unchanged.", stacklevel=2)

    def save(self, figure, family, name):
        path = self.output / family / name
        files = [Path(f"{path}.{ext}") for ext in ("pdf", "png")]
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            for file in files:
                figure.savefig(file, dpi=300, bbox_inches="tight")
            self.record(f"{family}/{name}", "generated")
        except (OSError, RuntimeError, ValueError) as error:
            for file in files:
                file.unlink(missing_ok=True)
            self.record(f"{family}/{name}", "failed", str(error))
        finally:
            self.plt.close(figure)

    def domain(self):
        data = self.table("domain_inventory")
        if data.empty:
            self.record("diagnostics/domain_distribution", "unavailable", "No domain audit")
            return
        for study, frame in data.groupby("study"):
            cohort, cancer = (frame[frame.axis.eq(key)].sort_values("patients", ascending=False)
                              for key in ("cohort", "cancer_type"))
            fig, axes = self.plt.subplots(2, 2, figsize=(9.4, max(5, .34 * (len(cohort) + len(cancer)))),
                                           layout="constrained", gridspec_kw={"width_ratios": [1.45, 1]})
            for i, (label, subset) in enumerate((("Cohort", cohort), ("Cancer type", cancer))):
                count, prevalence = axes[i]
                y = np.arange(len(subset))
                count.barh(y, subset.R, color=COLORS["R"], label="Responders")
                count.barh(y, subset.NR, left=subset.R, color=COLORS["NR"], label="Non-responders")
                count.set(yticks=y, yticklabels=subset.target, xlabel="Patients", ylabel=label)
                prevalence.barh(y, subset.prevalence, color=COLORS["R"])
                prevalence.set(yticks=y, yticklabels=[], xlim=(0, 1), xlabel="Responder prevalence")
                for ax in (count, prevalence):
                    ax.invert_yaxis()
                    ax.grid(axis="x", alpha=.22)
                if i == 0:
                    count.legend(loc="lower right")
            self.save(fig, "diagnostics", f"domain_distribution_{study_id(study)}")

        contingency = self.table("domain_contingency_tables")
        for study, frame in contingency.groupby("study") if not contingency.empty else []:
            for column, title in (("cohort", "Cohort"), ("response_definition", "Response definition")):
                name = f"cancer_type × {column} × response"
                c = frame[frame.table.eq(name)]
                if c.empty:
                    self.record(f"diagnostics/{column}_heatmap", "unavailable", "No contingency rows")
                    continue
                cells = c.pivot_table(values="eligible_patients", index="cancer_type", columns=column,
                                      aggfunc="sum", fill_value=0).sort_index()
                fig, ax = self.plt.subplots(figsize=(max(5, .6 * len(cells.columns)),
                                                     max(3.3, .38 * len(cells) + 1.2)),
                                             layout="constrained")
                matrix = ax.imshow(cells, aspect="auto", cmap="Blues", vmin=0)
                ax.set(xticks=range(len(cells.columns)), xticklabels=cells.columns,
                       yticks=range(len(cells)), yticklabels=cells.index,
                       xlabel=title, ylabel="Cancer type")
                ax.tick_params(axis="x", labelrotation=45)
                high = cells.to_numpy().max()
                for (r, j), value in np.ndenumerate(cells.to_numpy()):
                    if value:
                        ax.text(j, r, str(int(value)), ha="center", va="center",
                                color="white" if value > .55 * high else "#202020", fontsize=8)
                fig.colorbar(matrix, ax=ax, label="Eligible patients")
                self.save(fig, "diagnostics", f"cancer_by_{column}_{study_id(study)}")

    def training(self):
        history, summary = self.table("T0_history"), self.table("T0_summary")
        if history.empty:
            if not summary.empty:
                summary = summary[summary.status.str.startswith("complete")]
            fields = [(name, label) for name, label in (("auprc", "Validation AP"),
                                                       ("auroc", "Validation AUROC"))
                      if not filtered(summary, name).empty]
            if not fields:
                self.record("T0/training_dynamics", "unavailable", "No T0 validation history or metrics")
                return
            for study, frame in summary.groupby("study", dropna=False):
                available = [(name, label) for name, label in fields if not filtered(frame, name).empty]
                if not available:
                    continue
                fig, axes = self.plt.subplots(1, len(available),
                                              figsize=(4 * len(available), max(2.5, .38 * len(frame))),
                                              layout="constrained", squeeze=False)
                for ax, (field, label) in zip(axes.ravel(), available):
                    labels = [f"Seed {int(row.training_seed)}" if pd.notna(row.training_seed)
                              else f"Run {row.experiment_id[:8]}" for row in frame.itertuples()]
                    y = np.arange(len(frame))
                    ax.scatter(frame[field], y, color=palette("S0"))
                    if field == "auprc" and "prevalence" in frame:
                        ax.scatter(frame.prevalence, y, marker="|", color="#333333", s=60,
                                   label="Responder prevalence")
                        ax.legend(loc="best")
                    ax.set(yticks=y, yticklabels=labels, xlabel=label, xlim=(0, 1.02))
                    ax.invert_yaxis()
                    ax.grid(axis="x", alpha=.22)
                self.save(fig, "T0", f"validation_scores_{study_id(study)}")
            return
        summary = summary.set_index("experiment_id")
        panels = [("train_bce", "Training BCE"), ("bce", "Validation BCE"),
                  ("auprc", "Validation average precision"), ("auroc", "Validation AUROC")]
        keys = ["experiment_id"]
        # Merge seed traces only when study, verified validation patients and model threshold match.
        keys_by_run = {}
        for identifier, row in summary.iterrows():
            pop = row.get("population_id")
            keys_by_run[identifier] = (row.get("study"), pop, row.get("threshold")) if pd.notna(pop) else (identifier,)
        labels = {key: study_id(value) for key, value in keys_by_run.items()}
        labelled = history.assign(analysis_group=history.experiment_id.map(labels))
        for name, chunk in labelled.groupby("analysis_group"):
            fig, axes = self.plt.subplots(2, 2, figsize=(8.6, 5.2), layout="constrained")
            traces = list(chunk.groupby(keys[0], sort=False))
            seeds = [part.training_seed.iloc[0] for _, part in traces]
            if len(traces) > 1 and (pd.isna(seeds).any() or len(set(seeds)) != len(seeds)):
                traces_for_avg = []
            else:
                traces_for_avg = traces
            for ax, (field, axis_label) in zip(axes.ravel(), panels):
                if filtered(chunk, field).empty:
                    ax.set_axis_off()
                    continue
                for i, (key, part) in enumerate(traces):
                    seed = seeds[i]
                    label = f"Seed {int(seed)}" if pd.notna(seed) else "Seed unavailable"
                    ax.plot(part.epoch, part[field], color=palette("S0" if len(traces) == 1 else label),
                            alpha=.85, linewidth=1.2, label=label)
                    selected = part[part.epoch.eq(part.selected_epoch)]
                    if not selected.empty and selected[field].notna().any():
                        ax.scatter(selected.epoch, selected[field], facecolor="white",
                                   edgecolor="#212121", s=26, zorder=4, label="Best recorded AP epoch"
                                   if i == 0 else None)
                if len(traces_for_avg) > 1:
                    epochs = chunk.groupby("epoch")[field].agg(["mean", "count"])
                    common = epochs[epochs["count"].eq(len(traces_for_avg))]
                    ax.plot(common.index, common["mean"], color="#222222", label="Seed mean", linewidth=1.8)
                if field == "auprc" and "no_skill_ap" in chunk:
                    prevalence = chunk.no_skill_ap.dropna().unique()
                    if len(prevalence) == 1:
                        ax.axhline(prevalence[0], color="#666666", linestyle=":", label="Responder prevalence")
                ax.set(xlabel="Epoch", ylabel=axis_label)
                ax.grid(alpha=.22)
                if field in {"auprc", "auroc"}:
                    ax.set_ylim(0, 1.02)
                if field in {"train_bce", "auprc"}:
                    ax.legend(loc="best")
            self.save(fig, "T0", f"validation_dynamics_{name}")

    def transfer(self, family):
        summary = self.table(f"{family}_summary")
        if summary.empty:
            self.record(f"{family}/target_evaluation", "unavailable", "No validated target evaluations")
            return
        data = summary[summary.status.str.startswith("complete")].copy()
        if data.empty:
            self.record(f"{family}/target_evaluation", "unavailable", "No complete target evaluations")
            return
        data["population_id"] = data.population_id.fillna(data.experiment_id)
        tags = ["study", "setting", "endpoint_setting", "endpoint_status", "architecture", "threshold"]
        for setting, rows in data.groupby(tags, dropna=False):
            rows = rows.sort_values(["target", "population_id", "training_seed"], na_position="last")
            duplicates = rows.duplicated(["target", "population_id", "training_seed"], keep=False)
            rows = rows[~duplicates | rows.training_seed.isna()]
            if rows.empty:
                continue
            groups = list(rows.groupby(["target", "population_id"], sort=False))
            names = [f"{target}  (n={int(r.n.iloc[0])}, seeds={r.training_seed.nunique()})"
                     for (target, _), r in groups]
            fields = [("auprc", "Target average precision"), ("auroc", "Target AUROC"),
                      ("auprc_minus_prevalence", "AP minus prevalence"),
                      ("source_minus_target_auprc", "Source validation AP minus target AP")]
            fig, axes = self.plt.subplots(2, 2, figsize=(9.5, max(4.4, .49 * len(groups) + 2.3)),
                                          layout="constrained")
            color = palette(setting[1])
            for ax, (field, name) in zip(axes.ravel(), fields):
                if filtered(rows, field).empty:
                    ax.set_axis_off()
                    continue
                for i, (_, sample) in enumerate(groups):
                    if field in sample:
                        values = sample[field].dropna()
                        positions = i + np.linspace(-.11, .11, len(values)) if len(values) > 1 else [i] * len(values)
                        ax.scatter(values, positions, s=13, color=color, alpha=.5)
                        if len(values):
                            ax.errorbar(values.mean(), i, xerr=values.std() if len(values) > 1 else None,
                                        fmt="o", color=color, markersize=5, capsize=2.5, zorder=4)
                    if field == "auprc" and pd.notna(sample.prevalence.iloc[0]):
                        ax.scatter(sample.prevalence.iloc[0], i, marker="|", color="#222222",
                                   s=80, label="Responder prevalence" if i == 0 else None)
                ax.set(yticks=range(len(names)), yticklabels=names, xlabel=name)
                ax.invert_yaxis()
                ax.grid(axis="x", alpha=.22)
                if field in {"auprc", "auroc"}:
                    ax.set_xlim(0, 1.02)
                else:
                    ax.axvline(0, color="#777777", linestyle=":", linewidth=.8)
                if field == "auprc" and ax.get_legend_handles_labels()[0]:
                    ax.legend(loc="best")
            prefix = "_".join(slug(s) for s in setting[1:]) + "_" + study_id(setting[0])
            self.save(fig, family, f"target_performance_{prefix}")
            pairs = [name for name in ("auprc", "auroc")
                     if {name, f"source_{name}"} <= set(rows)
                     and rows[[name, f"source_{name}"]].notna().all(axis=1).any()]
            if pairs:
                fig, axes = self.plt.subplots(1, 2, figsize=(7.2, 3.6), layout="constrained")
                for ax, name, title in zip(axes, ("auprc", "auroc"), ("Average precision", "AUROC")):
                    if name not in pairs:
                        ax.set_axis_off()
                        continue
                    ax.scatter(rows[f"source_{name}"], rows[name], color=color, alpha=.65)
                    ax.plot([0, 1], [0, 1], linestyle=":", color="#777777")
                    ax.set(xlabel=f"Source validation {title}", ylabel=f"Target {title}",
                           xlim=(0, 1.02), ylim=(0, 1.02))
                self.save(fig, family, f"source_vs_target_{prefix}")
    def paired_transfer(self, family):
        paired = self.table("paired_source_comparisons")
        if paired.empty or not paired.family.eq(family).any():
            self.record(f"{family}/matched_contrasts", "unavailable", "No identical target populations")
            return
        for keys, subset in paired[paired.family.eq(family)].groupby(["study", "comparison"]):
            fields = [key for key in ("delta_auprc", "delta_auroc") if not filtered(subset, key).empty]
            if not fields:
                continue
            fig, axes = self.plt.subplots(1, len(fields),
                                          figsize=(4 * len(fields), max(3, subset.target.nunique() * .38)),
                                          layout="constrained", squeeze=False)
            names = sorted(subset.target.unique())
            for ax, field in zip(axes.ravel(), fields):
                for i, target in enumerate(names):
                    values = subset[subset.target.eq(target)].get(field, pd.Series(dtype=float)).dropna()
                    ax.scatter(values, [i] * len(values), color="#0072B2", alpha=.75)
                ax.axvline(0, color="#777777", linestyle=":")
                ax.set(xlabel=field.replace("delta_", "Δ ").upper(), yticks=range(len(names)), yticklabels=names)
            fig.suptitle(keys[1])
            self.save(fig, family, f"paired_{slug(keys[1])}_{study_id(keys[0])}")

    def adaptation(self):
        data = self.table("T3_aggregated")
        if not self.relative_only:
            self.adaptation_scores_without_query()
        if data.empty:
            self.record("T3/few_shot_curves", "unavailable", "No verified query populations for curves")
            return
        group = ["study", "setting", "endpoint_setting", "support_mode", "target", "architecture", "threshold"]
        fields = [("auprc_mean", "Query average precision"), ("auroc_mean", "Query AUROC"),
                  ("delta_auprc_vs_zero_mean", "Δ AP vs paired zero-shot"),
                  ("delta_auroc_vs_zero_mean", "Δ AUROC vs paired zero-shot"),
                  ("delta_auprc_vs_target_only_mean", "Δ AP vs paired target-only"),
                  ("auprc_sd_between_support", "AP SD across support repetitions")]
        if self.relative_only:
            fields = [field for field in fields if field[0].startswith("delta_")]
            data = data[~data.strategy.eq("T3-0")]
        generated = False
        for keys, frame in data.groupby(group, dropna=False):
            available = [(name, title) for name, title in fields if not filtered(frame, name).empty]
            if not available:
                continue
            cols = min(3, len(available))
            rows = (len(available) + cols - 1) // cols
            fig, axes = self.plt.subplots(rows, cols, figsize=(4 * cols, 3.25 * rows),
                                          layout="constrained", squeeze=False)
            for ax, (field, title) in zip(axes.ravel(), available):
                for strategy, method in frame.sort_values("shots").groupby("strategy"):
                    method = filtered(method, field)
                    if len(method):
                        ax.plot(method.shots, method[field], "o-", color=palette(strategy),
                                label=STRATEGIES.get(strategy, strategy), markersize=4)
                        if strategy == "T3-0" and field in {"auprc_mean", "auroc_mean"}:
                            ax.axhline(method[field].iloc[0], linestyle=":", color=palette(strategy))
                ax.set(xlabel="Patients per class" if keys[3] == "balanced" else "Half the support size",
                       ylabel=title, xticks=sorted(frame.shots.unique()))
                ax.grid(alpha=.22)
                if title.startswith("Δ"):
                    ax.axhline(0, color="#777777", linestyle=":")
            if axes[0, 0].get_legend_handles_labels()[0]:
                axes[0, 0].legend(loc="best")
            for ax in axes.ravel()[len(available):]:
                ax.set_axis_off()
            filename = "_".join(slug(s) for s in keys[1:]) + "_" + study_id(keys[0])
            stem = "paired_adaptation" if self.relative_only else "adaptation"
            self.save(fig, "T3", f"{stem}_{filename}")
            generated = True
        if self.relative_only:
            if not generated:
                self.record("T3/paired_adaptation", "unavailable", "No paired query comparisons")
            return
        macro = self.table("T3_macro_curves")
        if macro.empty:
            self.record("T3/macro_curves", "unavailable", "No strategy-complete comparable domain groups")
            return
        for keys, rows in macro.groupby([k for k in group if k != "target"] + ["coverage"], dropna=False):
            fig, axes = self.plt.subplots(1, 2, figsize=(8.6, 3.5), layout="constrained")
            for ax, field, label in zip(axes, ("auprc_mean", "auroc_mean"), ("Average precision", "AUROC")):
                for strategy, method in rows.sort_values("shots").groupby("strategy"):
                    method = filtered(method, field)
                    if not method.empty:
                        ax.plot(method.shots, method[field], "o-", color=palette(strategy),
                                label=STRATEGIES.get(strategy, strategy), markersize=4)
                ticks = rows.groupby("shots").domain_count.max()
                ax.set(xlabel="Support shot size (domains)", ylabel=f"Macro {label}",
                       xticks=ticks.index, xticklabels=[f"{k:g} ({n})" for k, n in ticks.items()])
                ax.grid(alpha=.22)
            if axes[0].get_legend_handles_labels()[0]:
                axes[0].legend(loc="best")
            filename = "_".join(slug(s) for s in keys[1:]) + "_" + study_id(keys[0])
            self.save(fig, "T3", f"macro_{filename}")

    def adaptation_scores_without_query(self):
        data = self.table("T3_summary")
        if data.empty or "population_id" not in data:
            return
        data = data[data.status.str.startswith("complete") & data.population_id.isna()].dropna(
            subset=["shots", "strategy"])
        keys = ["study", "setting", "endpoint_setting", "support_mode", "target", "architecture", "threshold"]
        for key, frame in data.groupby(keys, dropna=False):
            fields = [(name, label) for name, label in (("auprc", "Cached query AP"),
                                                        ("auroc", "Cached query AUROC"))
                      if not filtered(frame, name).empty]
            if not fields:
                continue
            fig, axes = self.plt.subplots(1, len(fields), figsize=(4 * len(fields), 3.4),
                                          layout="constrained", squeeze=False)
            for ax, (name, label) in zip(axes.ravel(), fields):
                for strategy, rows in filtered(frame, name).groupby("strategy"):
                    ax.scatter(rows.shots, rows[name], s=28, alpha=.65, color=palette(strategy),
                               label=STRATEGIES.get(strategy, strategy))
                ax.set(xlabel="Patients per class" if key[3] == "balanced" else "Support shot size",
                       ylabel=label, xticks=sorted(frame.shots.unique()), ylim=(0, 1.02))
                ax.grid(alpha=.22)
            axes[0, 0].legend(loc="best")
            stem = "_".join(slug(value) for value in key[1:]) + "_" + study_id(key[0])
            self.save(fig, "T3", f"unpaired_query_scores_{stem}")

    def baselines(self):
        data = self.table("baseline_comparison")
        if data.empty:
            self.record("diagnostics/baselines", "unavailable", "No verified identical target patient sets")
            return
        for keys, frame in data.groupby(["study", "setting", "endpoint_setting", "population_id",
                                        "fold", "target"], dropna=False):
            sets = [set(g.model) for _, g in frame.groupby("experiment_id")]
            common = set.intersection(*sets)
            if len(common) < 2:
                continue
            display = frame[frame.model.isin(common)]
            if self.relative_only:
                if "S0" not in common:
                    continue
                scores = ["auprc", "auroc"]
                anchor = display[display.model.eq("S0")].set_index("experiment_id")[scores]
                display = display[~display.model.eq("S0")].join(
                    anchor.add_suffix("_s0"), on="experiment_id", validate="many_to_one")
                display[scores] = display[scores].to_numpy() - display[
                    [f"{name}_s0" for name in scores]].to_numpy()
                common.remove("S0")
                if not display[scores].notna().any().any():
                    continue
            fig, axes = self.plt.subplots(1, 2, figsize=(7.4, 3.6), layout="constrained")
            names = [key for key in COLORS if key in common] + sorted(common - set(COLORS))
            for ax, field, label in zip(axes, ("auprc", "auroc"), ("Target average precision", "Target AUROC")):
                if filtered(display, field).empty:
                    ax.set_axis_off()
                    continue
                for i, model in enumerate(names):
                    x = display[display.model.eq(model)][field].dropna()
                    ax.scatter(x, [i] * len(x), color=palette(model), alpha=.65)
                    if len(x):
                        ax.scatter(x.mean(), i, marker="D", s=22, color=palette(model))
                if self.relative_only:
                    ax.axvline(0, color="#777777", linestyle=":")
                    ax.set_xlabel(f"Δ {label.lower()} vs S0")
                else:
                    ax.set(xlabel=label, xlim=(0, 1.03))
                ax.set(yticks=range(len(names)), yticklabels=names)
                ax.invert_yaxis()
                ax.grid(axis="x", alpha=.22)
            stem = "paired_baselines" if self.relative_only else "baselines"
            self.save(fig, "diagnostics", f"{stem}_{slug(keys[1])}_{slug(keys[2])}_{keys[3]}_"
                      f"{study_id((keys[0], keys[4], keys[5]))}")

    def errors(self):
        data = self.table("transfer_patient_predictions")
        if data.empty:
            self.record("diagnostics/patient_probabilities", "unavailable", "No complete patient predictions")
            return
        # One prespecified representative run per family/setting. No seed or bag pooling.
        if self.experiment_id:
            selected = data[data.experiment_id.eq(self.experiment_id)]
        else:
            primary = data[data.model.eq("S0") | data.model.isin(STRATEGIES)]
            selected_ids = primary.sort_values(["training_seed", "experiment_id"], na_position="last"
                                               ).groupby(["study", "family", "setting"], dropna=False
                                                         ).experiment_id.first()
            selected = primary[primary.experiment_id.isin(selected_ids)]
        if selected.empty:
            self.record("diagnostics/patient_probabilities", "unavailable", "No selected run with predictions")
            return
        for (identifier, model), frame in selected.groupby(["experiment_id", "model"]):
            y, p = frame.label.to_numpy(), frame.probability.to_numpy()
            cutoff = float(frame.threshold.iloc[0])
            fig, axes = self.plt.subplots(2, 3, figsize=(10.8, 6.5), layout="constrained")
            probability, roc, pr, confusion, calibration, bags = axes.ravel()
            for label, color in ((0, "NR"), (1, "R")):
                if np.any(y == label):
                    probability.hist(p[y == label], np.linspace(0, 1, 11), alpha=.57,
                                     color=COLORS[color], label=color)
            probability.set(xlabel="Response probability", ylabel="Patients")
            probability.legend()
            if len(np.unique(y)) == 2:
                fpr, tpr, _ = roc_curve(y, p)
                prec, rec, _ = precision_recall_curve(y, p)
                roc.plot(fpr, tpr, color=palette(model))
                roc.plot([0, 1], [0, 1], color="#777777", linestyle=":")
                pr.step(rec, prec, where="post", color=palette(model))
                pr.axhline(y.mean(), color="#777777", linestyle=":")
            else:
                for ax in (roc, pr):
                    ax.text(.5, .5, "Single response class", ha="center", transform=ax.transAxes)
            roc.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
            pr.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
            matrix = np.asarray([[np.sum((y == i) & ((p >= cutoff) == j)) for j in (0, 1)] for i in (0, 1)])
            confusion.imshow(matrix, cmap="Blues")
            for (i, j), value in np.ndenumerate(matrix):
                confusion.text(j, i, str(value), ha="center", va="center",
                               color="white" if value > .55 * matrix.max() else "#222222")
            confusion.set(xticks=[0, 1], xticklabels=["NR", "R"], yticks=[0, 1],
                          yticklabels=["NR", "R"], xlabel="Predicted", ylabel="Observed")
            bins = np.minimum((p * 10).astype(int), 9)
            reliability = frame.assign(bin=bins).groupby("bin").agg(
                predicted=("probability", "mean"), observed=("label", "mean"), n=("label", "size"))
            calibration.plot([0, 1], [0, 1], color="#777777", linestyle=":")
            calibration.scatter(reliability.predicted, reliability.observed,
                                s=12 + 6 * reliability.n, color=palette(model))
            calibration.set(xlabel="Mean predicted probability", ylabel="Observed responder fraction",
                            xlim=(0, 1), ylim=(0, 1.02))
            if "bag_probability_sd" in frame and frame.bag_probability_sd.notna().any():
                bags.hist(frame.bag_probability_sd.dropna(), bins="auto", color=palette(model))
                bags.set(xlabel="Within-patient bag probability SD", ylabel="Patients")
            else:
                bags.set_axis_off()
            self.save(fig, "diagnostics", f"probabilities_{identifier}_{slug(model)}")
