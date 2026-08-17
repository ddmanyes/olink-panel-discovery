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

### The trap almost every small-cohort paper walks into

You have 40 cases and 40 controls, 5,000 assays each, and you want the markers that
separate the groups. The standard route is four steps:

1. Rank every assay by p-value **across all 80 subjects**, keep the best 20
2. Fit a model on those 20
3. Cross-validate, get AUC 0.96
4. Publish

Step 3 looks rigorous — every fold holds out test subjects who took no part in
training. **But step 1 already looked at all 80.**

Those 20 assays were chosen *because* they separated **these 80 people**, and every
fold's test subjects come from those same 80. So the test data was never really held
out: it had already helped decide which assays were worth looking at.

Here is why that matters. Among 5,000 assays of pure noise, dozens will separate your
particular 80 subjects by chance alone. Selecting them is selecting coincidences.
**Change the subjects and the coincidences are gone.**

### What this package does about it

Not "be careful" — it **measures the overstatement for you**.

Take a dataset with **no signal at all**: every assay is random numbers, and the two
groups genuinely do not differ.

```python
from olink_panel import synth
from olink_panel.validation import optimism_gap

data = synth.make_dataset(n_true_signal=0, effect_size=0.0)

optimism_gap(data, positive="case")
```

Three values come back:

| Value | What it is |
| --- | --- |
| `optimistic_auc` | What the four steps above would have reported — **it looks good** |
| `honest_auc` | With assay selection moved *inside* the cross-validation — **it lands near a coin flip** |
| `optimism_gap` | The difference: the part manufactured purely by choosing after seeing the answer |

There is nothing in the data, and the first number is still publishable-looking.
**A single AUC is therefore not interpretable on its own** — so every performance
number here comes in a pair.

### The trap that gets overlooked even more often

The same procedure, pointed at *which plate a sample was run on* rather than at the
subject's group:

```python
from olink_panel.validation import batch_only_control

batch_only_control(data, batch_column="plate").auc
```

If **the plate is more predictable than the disease**, what you found is the
instrument, not the biology. Run this whenever samples crossed more than one plate,
run or site.

`olink-panel demo --batch-effect 2` rehearses precisely that case: the outcome AUC
stays respectable while the batch control comes out **near-perfect**, and the CLI
says so outright:

```text
batch is more predictable than the outcome — treat any finding as technical
```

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
