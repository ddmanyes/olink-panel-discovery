# One run, start to finish

A new dataset, from arrival to report. Every step is usable on its own — nothing
here assumes you ran the step before it.

## 1. Load it, and reject anything that does not meet the contract

```python
from olink_panel.contracts import from_long

data = from_long(long_df, metadata)     # filters assay_qc == PASS
print(data.group_counts())              # look at the real n per arm first
```

`from_long()` expects a long-format export with `sample_id`, `assay`, `npx`, and by
default an `assay_qc` column it filters to `PASS`. Pass `qc_column=None` only when
the export genuinely has no per-assay QC flag — and record that, because without it
you cannot reproduce vendor QC filtering.

Metadata is indexed by the same `sample_id` and must carry `group`. Anything else
(batch, plate, age, sex, medication) is passed through and available as a covariate.

A contract failure raises. It is never worked around with a silent fallback: an
analysis that quietly proceeds on data it did not understand produces numbers
nobody can defend later.

## 2. Ask about batch before asking about biology

```python
from olink_panel.validation import batch_only_control

batch_only_control(data, batch_column="plate").auc
```

This comes first deliberately. If batch is more predictable than the outcome, every
number after it has to be read differently.

## 3. Differential abundance, crude and adjusted together

```python
from olink_panel.differential import compare

table = compare(data, case="PA", control="EH", covariates=["age", "sex", "bp_meds"])
hits = table[table["survives_adjustment"]].index.tolist()
```

## 4. What the hits mean

```python
from olink_panel.enrichment import ranking_from_contrast, gsea_prerank, go_ora

gsea_prerank(ranking_from_contrast(table), gene_sets=my_gene_sets)
go_ora(hits, background=data.matrix.columns.tolist(), gene_sets=my_gene_sets)
```

The background is your panel, never the genome, and the gene sets are trimmed to it
before testing.

## 5. Generate candidates three ways, keep the agreement

```python
from olink_panel.selection import lasso_select, stability_select, boruta_select, consensus

sels = [lasso_select(data, positive="PA"),
        stability_select(data, positive="PA"),
        boruta_select(data, positive="PA")]
candidates = consensus(*sels, min_agreement=2)
```

## 6. Estimate performance honestly — this is the step that matters

```python
from olink_panel.validation import nested_cv, optimism_gap
from olink_panel.resampling import bootstrap_auc, permutation_null, random_panel_null

result = nested_cv(data, positive="PA")
gap = optimism_gap(data, positive="PA")
ci = bootstrap_auc(result.predictions["y_true"], result.predictions["y_score"])

score = lambda d: nested_cv(d, positive="PA").auc
permutation_null(data, score)
random_panel_null(data, score, panel_size=10, observed=result.auc)
```

## 7. If samples crossed plates: analyse within, then compare across

```python
from olink_panel.stratified import split_by, effect_concordance, transfer

transfer(data, column="plate", positive="PA")
```

Inside one plate the plate effect is zero by construction, so this needs none of the
assumptions a plate covariate would. The cost is halved n per arm, which is why the
comparison across plates should be about direction and ranking rather than about how
many assays reached significance.

## 8. Figures and the report

```python
from olink_panel import plots
from olink_panel.report import Report

rep = Report(title="Cohort 2 discovery")
rep.set_evidence_level("internal")
rep.add_section("Performance").add_figure(plots.optimism(gap), name="optimism")
rep.cannot_claim("No independent cohort; nothing here is external validation.")
rep.needs("A third batch", "No panel claim stands without one.")
rep.save("reports/cohort2.md")
```

`render()` raises without an evidence level and at least one `cannot_claim()`.

## Everything, in one table

| Task | Call | You get back |
| --- | --- | --- |
| Load a long-format NPX export and check it against a contract | `contracts.from_long()` | A validated `NPXDataset`, or a `ContractError` naming what failed |
| Find assays that differ between two groups | `differential.crude_contrast()` | Per-assay effect size, p-value, BH q-value |
| Repeat that contrast adjusting for age, sex, medication, plate… | `differential.adjusted_contrast()` | Per-assay beta, p-value, BH q-value |
| See which hits survive adjustment | `differential.compare()` | Both tables joined, plus a `survives_adjustment` flag |
| Ask which GO/KEGG terms a hit list is enriched for | `enrichment.go_ora()` | Over-representation table, gene sets trimmed to the panel first |
| Ask the same without picking a cutoff | `enrichment.gsea_prerank()` | GSEA table over the full ranked assay list |
| Ask whether a set of proteins can classify at all | `validation.nested_cv()` | Pooled outer-fold AUC, per-fold AUCs, per-sample scores, selection frequency |
| Measure how much of your AUC was selection bias | `validation.optimism_gap()` | Honest AUC, optimistic AUC, and the gap between them |
| Check whether your signal is really the batch | `validation.batch_only_control()` | AUC for predicting batch instead of outcome |
| Put a confidence interval on an AUC | `resampling.bootstrap_auc()` | Stratified percentile interval, class balance held fixed |
| Ask what the statistic looks like with no signal | `resampling.permutation_null()` | A reference band the observation sits above, inside or below |
| Ask whether an arbitrary panel does as well | `resampling.random_panel_null()` | The same band, drawn from random same-size panels |
| Analyse within plates and compare across them | `stratified.split_by()`, `.effect_concordance()` | Rank correlation plus directional agreement, reported both ways |
| Select in one stratum and score in another | `stratified.transfer()` | Within-stratum AUC, transfer AUC, the drop, and selection overlap |
| Generate candidates three independent ways | `selection.lasso_select()`, `.stability_select()`, `.boruta_select()` | Each selector's picks and scores |
| Keep only what the selectors agree on | `selection.consensus()` | Per-method votes for every surviving assay |
| Draw the report figures | `plots.volcano()`, `.group_boxplot()`, `.heatmap()`, `.roc()`, `.calibration()`, `.optimism()`, `.selection_frequency()` | A `CaptionedFigure` whose caption already carries the n, the statistic and the evidence level |
| Assemble a report that cannot omit its limits | `report.Report` | Markdown that refuses to render without an evidence level and a "cannot claim" section |
| Lay out an analysis project so data cannot reach git | `layout.ProjectLayout` | The conventional directories and a `.gitignore` |
| Try any of the above with no real data | `synth.make_dataset()` | A dataset with a known ground truth |
