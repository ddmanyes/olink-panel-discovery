# Design notes

Decisions that will surprise someone eventually, written down so they surprise
nobody twice.

## Statistics

**Rank-based tests by default.** NPX on a few dozen subjects per arm rarely earns a
parametric assumption, and the t-test's extra power is not worth the risk.

**`compare()` returns crude and adjusted side by side.** Not so you can pick one. If
adjustment removes every hit, that is the result.

**ORA needs a panel background, not a genome background** — and the gene sets need
trimming to it. If a GO term has 200 genes and 6 are on your panel, the term as
tested has 6 members, not 200. `restrict_to_background()` does that trimming and
drops sets left too small to test; `go_ora()` and `gsea_prerank()` both call it for
you, because forgetting is the default outcome. Hits outside the background are
rejected rather than silently ignored.

**Selection frequency is not a locked panel.** `NestedCVResult.selection_frequency`
records how often each assay was chosen across outer folds. It generates the next
hypothesis. It is not a panel, and the AUC it came from is not that panel's AUC.

**Boruta refuses a round count that cannot decide anything.** Bonferroni over every
assay means the best attainable p-value is `2 * 0.5**rounds`; below the round count
that clears the bound, nothing can ever be confirmed. Rather than return an empty
selection with no explanation, `boruta_select()` raises and names the minimum.

## Agent skills

`skills/` holds two optional skills for coding agents. They are documentation, not
code — nothing in `src/` depends on them and the package works without them.

- **`npx-analysis`** — classify the evidence level before running anything; keep
  supervised steps inside the fold; report both AUCs and the batch control.
- **`npx-figures`** — the caption contract, raw versus FDR-adjusted significance, and
  the rule that a figure may never upgrade the evidence level it depicts.

They cover the part of the work that happens outside the API: deciding what a result
is allowed to claim.

## What it does not do

Stated explicitly, so nobody discovers these the hard way.

- **No normalization, bridging or plate correction.** It assumes you already hold
  QC-passed NPX. Cross-batch harmonisation is a separate problem and is not solved
  here — `batch_only_control()` only tells you whether you have one.
- **No model persistence or deployment.** `nested_cv()` estimates how well a
  *procedure* performs. Locking a panel — fixed features, preprocessing,
  coefficients, threshold and missing-data policy — is a separate step this package
  does not take for you, and no pre-trained model ships with it.
- **Binary outcomes only.** No multi-class, survival, or paired/longitudinal designs.
- **No forest, Venn, SHAP or decision-curve plots.** The seven in `plots` are the
  ones a discovery report needs; anything beyond that you draw yourself.
- **No run provenance.** Nothing records input hashes, a run id or a cohort flow. If
  you need an auditable trail, wrap these calls in your own.

## Test coverage

96% overall. `contracts`, `enrichment`, `layout` and `synth` at 100%; `cli` and
`plots` at 98%; `resampling`, `selection`, `stratified` and `validation` at 96%;
`differential` at 91%; `report` at 85%. The remaining gaps are in rendering rather
than in statistics.
