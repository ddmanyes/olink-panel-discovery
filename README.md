# olink-panel-discovery

*[中文版說明](README.zh-TW.md)*

Find candidate protein biomarkers in Olink NPX data — differential abundance,
GO/GSEA enrichment, classification performance — built so the AUC you report is the
one that survives a second cohort.

```bash
pip install git+https://github.com/ddmanyes/olink-panel-discovery.git
olink-panel init ~/analysis/my-cohort   # lay out the project directories
olink-panel demo                        # run end to end on synthetic data
```

## Why it exists

Small-cohort proteomics has a characteristic failure. Rank thousands of assays on
every sample you have, pick the best few, cross-validate, publish an AUC above 0.95.
The held-out fold was never held out — it helped choose the features. The number
does not replicate, and by the time you find out you have a paper, a panel, and a
problem.

This package makes that failure **measurable** rather than avoidable-in-principle.

```python
from olink_panel import synth
from olink_panel.validation import optimism_gap, batch_only_control

data = synth.make_dataset(n_true_signal=0, effect_size=0.0)   # contains no signal

optimism_gap(data, positive="case")
# {'honest_auc': 0.52, 'optimistic_auc': 0.86, 'optimism_gap': 0.34}
```

Both numbers, always. The optimistic one is what a leaky pipeline reports on data
containing nothing at all.

```python
batch_only_control(data, batch_column="batch").auc
```

The same pipeline pointed at batch membership instead of the outcome. If batch is
more predictable than biology, the finding is technical. Run this whenever samples
crossed more than one plate, run or site.

`olink-panel demo --batch-effect 2` rehearses exactly that: the outcome AUC stays
respectable while the batch control reaches 0.999, and the CLI says so.

## Modules

| Module | Purpose |
| --- | --- |
| `contracts` | The input contract, checked once, up front |
| `differential` | Per-assay contrasts with BH FDR, crude **and** covariate-adjusted |
| `enrichment` | GO over-representation against a panel background, and prerank GSEA |
| `validation` | Nested CV, the deliberate leaky comparator, the batch negative control |
| `resampling` | Stratified bootstrap intervals; permutation and random-panel reference bands |
| `stratified` | Split by plate or site, concordance across strata, cross-stratum transfer |
| `selection` | LASSO, stability selection, Boruta, and the rule that they must agree |
| `plots` | Seven report figures, each bound to a caption that travels with it |
| `report` | A Markdown skeleton that will not render without its limitations |
| `layout` | The conventional project directories, and a `.gitignore` that keeps data out |
| `synth` | Synthetic data with known ground truth; every example and test uses it |

The modules are independent. None assumes another was called first, none holds state
between calls, and only `report.save()`, `CaptionedFigure.save()` and
`ProjectLayout.create()` touch the filesystem — so you can take one function or
compose the lot.

Optional extras: `[viz]` for figures, `[enrichment]` for GO/GSEA.

## Documentation

| | |
| --- | --- |
| [One run, start to finish](docs/pipeline.md) | The eight steps, the input contract, and every entry point in one table |
| [Figures](docs/figures.md) | The seven plots, why the caption is a separate file, and the conventions they enforce |
| [Project layout](docs/project-layout.md) | Where raw data, results, figures and reports go — and which of them reach git |
| [Design notes](docs/design-notes.md) | Statistical decisions, the agent skills, what the package deliberately does not do |

## No real data, ever

Every example here is synthetic. `tools/check_no_data.py` runs in CI — before the
tests, because a leak is worse than a failing test — and as a pre-commit hook. It
fails on any data-shaped tracked file and on study-specific identifiers in source.
`.gitignore` is the convenience; that script is the gate.

## Licence

Apache-2.0. Copyright 2026 Chan Chi Ru. See `LICENSE` and `NOTICE`.

Authored independently. Contains no data, results, sample identifiers, protein
panels, vendor names or study designs belonging to any employer or client.
