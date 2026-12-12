# ICI Response MIL

`SP_MoE` implements S0 for patient-level ICI response prediction from pretreatment tumour scRNA-seq. The default cell encoder is 3000 → 256 → 64 with LayerNorm, GELU and 0.1 dropout between the two linear projections. A masked mean and linear patient classifier produce one logit per bag. The default model has **785,409 trainable parameters**. Training uses unweighted patient-level BCE and AdamW. The only inputs to the model are expression and a padding mask.

## Train directly from a combined H5AD

From the repository root, run:

```sh
python -m SP_MoE train --input /path/to/combined.h5ad \
  --seed 1 --device cuda --output runs/seed_1
```

The first run creates the patient split and fits HVGs on the training cells.
Later runs with the same input and preparation options reuse both artifacts.
Give each seed a new output directory under the same parent, such as
`runs/seed_42` and `runs/seed_43`. The default preparation directory is
`.prepared/` under that parent, with a subdirectory keyed to the input
file, config, and any manifest, split, or provenance options. Set
`--prepared DIR` with `--input` to choose an explicit location.

The command uses `s0.yaml` by default. Use `--config PATH` to override it,
`--split PATH` to reuse a historical allocation, or `--manifest PATH` to
select an audited sample subset. The H5AD must already contain natural-log1p
normalized expression in sparse `.X`. You can record its preprocessing
history with `--provenance "…"`. S0 leaves expression on its stored scale
and does not verify how it was normalized.

## Prepare from H5AD separately

Point `--input` to either the combined H5AD or the directory containing one
H5AD per sample. Use Python 3.11 or later and install dependencies with
`python -m pip install -r requirements.txt`.

```sh
python -m SP_MoE prepare --config s0.yaml --input /path/to/combined.h5ad \
  --provenance "$VERIFIED_EXPRESSION_PROVENANCE" --output runs/prepared
```

For a sample folder, replace `/path/to/combined.h5ad` with the directory path.
`--root` remains an alias for `--input`. The CLI reads sparse expression from
`.X`, gene names from `.var_names`, and identifiers and labels from `.obs`.
The expected metadata columns are `dataset_id` (or `cohort`), `patient_id`,
`sample_id`, `Response` (or `response`, with R/NR values), and
`Cancer type` (or `cancer_type`). If present, `Tissue` and `ICI_phase`
restrict automatic discovery to pretreatment tumour cells. For folder inputs,
a matching one-row `*.metadata.csv` sidecar takes precedence over `.obs`.
If neither supplies the necessary metadata, supply `--manifest`. A manifest with combined
input may select a verified subset by cohort and sample, with matching patient
IDs, labels and cell counts. Expression is read from the combined file in place.

When no saved split is supplied, S0 allocates the validation fraction in
proportion to **patient counts in each cancer type × response stratum**,
using largest-remainder rounding as in the HTG FI branch. A newly generated
seed-8173 split can differ from a historical allocation if the cohort, sample
eligibility or splitting rules differ. Supply the historical manifest for a
matched comparison.
Patients are keyed by cohort and patient ID, and every sample from that patient
stays in the same partition. A patient with conflicting labels is excluded.
The split preserves both response classes in each fold when feasible, using a
patient swap if needed. Rare cancers may have zero validation patients. The
audit records patient counts by cancer and partition. Set `split_seed` and
`validation_fraction` in the YAML to control new allocations.

## Prepare the matched development cohort

Use Python 3.11 or later. Install dependencies in your environment with `python -m pip install -r requirements.txt`. Set the shell variables to the existing exports and a new output directory. `HISTORICAL_SPLIT` is the cohort-qualified seed-8173 FI baseline `split.json`. The local audit found two historical allocations carrying seed 8173. Use the cohort-qualified allocation for comparisons against that FI baseline. Its split covers 247 of the 257 exported samples and omits ten GSE205506 samples.

```sh
python scripts/tumor_pre_manifest.py "$SAMPLE_TABLE" runs/samples.tsv \
  --historical-split "$HISTORICAL_SPLIT" \
  --split-output runs/split8173.tsv --allow-subset

python -m SP_MoE prepare --config s0.yaml --manifest runs/samples.tsv \
  --root "$EXPRESSION_ROOT" --split runs/split8173.tsv \
  --provenance "$VERIFIED_EXPRESSION_PROVENANCE" --output runs/prepared8173
```

The adapter maps sample IDs one-to-one, checks cohort-qualified identities and response labels against the historical split, and derives relative H5AD paths from the metadata export. The base manifest accepts one row per eligible sample. Required columns are `cohort`, `patient_id`, `sample_id`, `response` (R/NR), `file` and `n_cells`. Optional audit columns are `cancer_type`, `drug_type`, `tissue`, `platform` and `response_definition`. Reconcile any known cross-cohort duplicates upstream.

For another allocation, supply a TSV with `cohort`, `sample_id` and `partition` (train/validation/test), or omit `--split` to explicitly generate a new cancer-proportional patient split. Development overlap triggers a separate, fixed patient-grouped split. Any existing test overlap triggers an error. Conflicting response labels exclude the entire patient. A declared test partition is kept out of fitting and development scoring.

Each sample H5AD must have sparse `X` with natural-log1p normalized expression and the harmonized reference vocabulary. Verify the expression lineage before setting `VERIFIED_EXPRESSION_PROVENANCE`. The union exporter aligns features and inserts zeros for unmeasured genes, so ascertain which normalization occurred upstream. The adapter only converts metadata. Feature fitting streams training rows, computes Seurat-style mean-binned normalized dispersion, and saves ordered genes and statistics. It temporarily computes arithmetic moments on the inverse-log scale without altering stored or model inputs. The selected panel is shared by all seeds. Gene names align input columns even when file order differs. The default selects 3,000 genes.

## Train after audit and smoke review

```sh
for seed in 1 42 43; do
  python -m SP_MoE train --prepared runs/prepared8173 --seed "$seed" \
    --device cuda --output "runs/seed_$seed" || exit 1
done

python -m SP_MoE summarize runs/seed_1 runs/seed_42 runs/seed_43 \
  --output runs/seed_summary.tsv
```

Use `--device cpu` for CPU execution. Training uniformly samples up to 128 distinct cells from all eligible samples per patient and redraws each epoch. The optional `sample_balanced` policy allocates cells as evenly as available across samples. Development validation averages probabilities over ten deterministic bags per patient, shared across training seeds. At 0.5, predictions are classified as positive. The validation average-precision maximum chooses the checkpoint, with the first checkpoint retained on ties.

Each run saves the prepared input artifacts, resolved config and seed, checkpoints, logs, history, patient predictions, embeddings, per-bag probabilities, subgroups and metrics. Subgroup metrics are descriptive. Single-class and low-class-count groups are flagged, and mixed metadata values form a combined category. GPU peak memory records PyTorch allocated bytes on CUDA. To repeat evaluation from a saved checkpoint:

```sh
python -m SP_MoE evaluate --prepared runs/prepared8173 \
  --checkpoint runs/seed_1/best_checkpoint.pt --device cuda --output runs/eval_seed_1
```

`SP_MoE/data` handles cohort preparation and sampling. `SP_MoE/models` defines the encoder, pooling and classifier. `SP_MoE/training` handles the patient objective and checkpoint selection. `SP_MoE/evaluation` handles prediction and descriptive scoring. Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tests.smoke` for the original synthetic checks. Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tests.input_modes` to check folder/combined parity and combined-input training and evaluation.

The [domain transfer guide](TRANSFER.md) covers auditing, T1/T2 generalisation, T3 few-shot adaptation, and reporting.
