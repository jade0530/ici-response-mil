# T1–T3 domain transfer for S0

Run these commands from the repository root. The transfer CLI is independent of the S0 development run directories.

## Run the benchmark in one command

```sh
python -m SP_MoE.transfer benchmark \
  --input /path/to/combined.h5ad \
  --provenance "$VERIFIED_EXPRESSION_PROVENANCE" --globally-fitted no \
  --endpoint unrestricted matched --device cuda \
  --output transfer_results/benchmark
```

The command writes the domain audit and eligible schedules under
`transfer_results/benchmark/plan` before asking for interactive approval.
After you review the audit and smoke tests, answer `yes` to run. It completes
all eligible T1 and T2 fits first, then runs feasible T3 episodes against the
matching T2 best checkpoints. The final numerical tables are under
`transfer_results/benchmark/summary`. Omit `matched` to run only the
unrestricted endpoint setting, or use `--device cpu` for CPU execution.
Model and adaptation grids come from `s0.yaml` and `transfer.yaml` by default.

For batch execution, add `--audit-only` to write and review the plan, then
submit the same command with `--reviewed` in place of `--audit-only`. A
non-interactive run without `--reviewed` stops after the audit. To resume,
use the same input, settings, and output directory. Completed runs are
reused. If a run stopped partway through an output directory, the command
reports its location so you can preserve it elsewhere before retrying.

## Audit and plan

```sh
# Metadata-only feasibility audit. The sample TSV can come from tumor_pre_manifest.py.
python -m SP_MoE.transfer plan --manifest /path/to/tumor_pre.tsv \
  --endpoint unrestricted matched --output transfer_results/metadata_audit

# Executable plan for a combined file, or a directory of sample H5ADs.
python -m SP_MoE.transfer plan --input /path/to/combined.h5ad \
  --provenance "$VERIFIED_EXPRESSION_PROVENANCE" --globally-fitted no \
  --endpoint unrestricted matched --output transfer_results/plan
```

Use `--globally-fitted no` once the preprocessing lineage has been verified. The CLI expects sparse, natural-log1p normalized `.X` and applies no additional normalization. Known globally fitted preprocessing prevents execution. Use `unknown` to record unresolved provenance for exploratory runs. The CLI does not infer normalization from the H5AD. The manifest may select an audited subset. Supply verified `global_patient_id` values in `.obs` for combined input or in the manifest for folder input. Otherwise identities are cohort-qualified. A conflict in a verified cross-cohort linkage excludes the patient from all folds.

Review `domain_audit/domain_eligibility.tsv`, `domain_audit/domain_contingency_tables.tsv`, `experiment_manifest.tsv`, `excluded_domains.tsv`, and `few_shot_eligibility.tsv` before launching jobs. The defaults require at least two R and two NR target patients and flag fewer than five patients in either class. Setting `min_target_per_class: 0` permits descriptive single-class folds. Blank/undefined JSON metrics are null, and undefined TSV scores are NA.

## Run one reviewed fold

```sh
PLAN=transfer_results/plan
T1A=$(awk -F '\t' '$2=="T1-A" && $3=="GSE246613" && $4=="unrestricted" {print $1}' "$PLAN/experiment_manifest.tsv")
T1B=$(awk -F '\t' '$2=="T1-B" && $3=="GSE246613" && $4=="unrestricted" {print $1}' "$PLAN/experiment_manifest.tsv")
T2A=$(awk -F '\t' '$2=="T2-A" && $3=="TNBC" && $4=="unrestricted" {print $1}' "$PLAN/experiment_manifest.tsv")
T2B=$(awk -F '\t' '$2=="T2-B" && $3=="TNBC" && $4=="unrestricted" {print $1}' "$PLAN/experiment_manifest.tsv")

python -m SP_MoE.transfer run --plan "$PLAN" --fold "$T1A" --seed 1 --device cuda
python -m SP_MoE.transfer run --plan "$PLAN" --fold "$T1B" --seed 1 --device cuda
python -m SP_MoE.transfer run --plan "$PLAN" --fold "$T2A" --seed 1 --device cuda
python -m SP_MoE.transfer run --plan "$PLAN" --fold "$T2B" --seed 1 --device cuda
```

Use `--device cpu` where appropriate. Substitute other eligible targets and seeds from the plan. Each outer fold has one frozen feature panel. S0 checkpoints are selected exclusively by source validation AUPRC and then scored on held-out patients. The model reports observed cancer coverage for mixed T1 targets and shared cohort/platform metadata for T2. Endpoint-restricted folds filter source samples by the target definitions. A fold with multiple endpoints remains heterogeneous even when the endpoint sets match. Unrestricted mismatched or heterogeneous results are exploratory.

## Adapt the completed T2 checkpoint

```sh
python -m SP_MoE.transfer adapt --plan "$PLAN" --fold "$T2A" --seed 1 \
  --support-seed 11 --shots 3 --support-mode balanced --device cuda

python -m SP_MoE.transfer summarize --plan "$PLAN" --output transfer_results/summary
```

A nonzero shot command runs T3-1 through T3-4 and obtains the paired T3-0 predictions from the same query set. A separate `--shots 0` run is optional. Balanced K-shot includes K patients per class. Each repetition reserves 50% of each class, rounded up, with at least two per class for the query. Support is drawn from the remainder using nested prefixes. To add naturally distributed support, include `natural` in `support_modes` before planning. In that mode K indexes 2K support patients, and the observed response counts are saved. Each adaptation uses the fixed epoch schedule in `transfer.yaml`. T3-2 updates the final projection and its LayerNorm plus the classifier. The randomly initialized T3-4 shares the source feature panel and support budget. The original source checkpoint stays in the T2 directory and each T3 run records its path and hash.

## Interpretation and outputs

- Source runs write `source_validation_metrics.json`, `target_metrics.json`, split and feature manifests, the training history and two checkpoints, embeddings, patient predictions, and subgroup reports. Target metrics report the source-minus-target gap and target AUPRC minus responder prevalence.
- B0 uses source training prevalence. B1 separates clinical and technical features, learns categories on source training, and logs unseen categories encoded as all-zero. B2 uses the exact cell-weighted patient mean across eligible samples and the same source panel. Optional representation probes fit on source training embeddings and report source validation and target results on categories known during probe training, alongside dropped counts.
- T3 runs write `query_metrics.json`, the support/query manifest, adaptation history, embeddings, and paired predictions. Comparisons use identical query patients. Confidence intervals resample patients within response classes from one prediction row per patient. They are conditional on the observed prevalence and omitted for small groups. Neither seeds nor bags are used as extra patients.
- The summarizer writes long-form per-run outputs, paired T1-A/B differences, domain-level macro means/worst values/SDs after averaging seeds within each domain, T3 variability across support and model seeds. The `transfer_patient_predictions.tsv` file retains fold, strategy and seed keys for repeated predictions on a patient.
- S0 is the registered architecture. A future model factory can supply a `(cells, mask) -> (logits, embeddings)` module for source training and scoring. T3 additionally uses `encoder`, `classifier`, and `transfer_tail()` to select trainable parameters. The feature and split manifests are architecture independent.
- Result directories reject overwrites. Source, adaptation and reporting commands can be scheduled after review using the rows in the two plan manifests. Start with T1/T2 and reuse the T2 checkpoints for T3.

## Recover cached results without executing models

On the machine that holds the cache, pass its directory directly to the plotter:

```sh
python scripts/plot_transfer.py /path/to/transfer_results/benchmark
```

This also accepts a `plan` directory, a `results` directory, a single run,
an S0-compatible history folder, or a recovery snapshot. It finds the cached
files, validates the available evidence, and writes only PDF and 300-DPI PNG
figures beside the input directory. For example, `benchmark` produces
`benchmark-figures`. Use `--output-dir` to choose a location. The command
skips unsupported plots and performs any intermediate summaries in memory.

Pass `--relative-only` to export matched score differences for T1/T2 contrasts,
T3 adaptation, and model baselines. Those plots require identical patient IDs
and labels, verified from the cache. A history-only cache can produce training
curves in the default mode. A metrics-only cache can supply absolute evaluation
plots even when paired comparisons or probability diagnostics are unavailable.

Training and evaluation persist their own results. The built-in summary
and one-command benchmark produce numerical tables without importing a
plotting backend. To recover or update a snapshot of finished cache files,
including in a partly completed plan:

```sh
python scripts/summarize_transfer.py \
  --results-dir /path/to/transfer_results/benchmark \
  --t0-dir /path/to/runs/seed_1 \
  --output-dir /path/to/new_summary
```

Repeat `--results-dir` for another result or plan directory and `--t0-dir`
for a standalone S0 history or run. Omit `--t0-dir` if there are none. For
verified scheduler information, optionally supply `--scheduler-status`
with a TSV containing `run_dir` and `state` (`running` or `failed`). A
metadata plan alone records eligible and excluded settings. A history-only
cache supplies development validation values by epoch with unknown provenance
explicitly marked. Run again with a new summary destination while jobs finish.

Install only the plotting dependency into the numerical environment, then
generate figures from the recovered tables as a separate stage:

```sh
python -m pip install -r requirements-plotting.txt
python scripts/plot_transfer.py \
  --summary-dir /path/to/new_summary --output-dir /path/to/new_summary/figures
```

This uses Matplotlib's `Agg` backend and needs no Seaborn. The output
inventory records figures omitted for lack of evidence. Diagnostic probability
panels use one representative run per study, family and setting by default.
Use `--experiment-id` for another cached run. Metrics, predictions, and
checkpoints are read in place. The recovery pathway never loads a model or
regenerates patient predictions.
