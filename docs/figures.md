# Figures that carry their own caption

```python
from olink_panel import plots

fig = plots.roc(result)
fig.save("figures/roc.png")     # writes roc.png and roc.png.caption.txt
```

Needs the viz extra: `pip install 'olink-panel-discovery[viz]'`.

## Why the caption is a file

A figure is read faster than the text around it, quoted more often, and outlives the
report it shipped in. Once it is a PNG in someone's slide deck, the sample size, the
multiple-testing rule and the evidence level are gone — and those three decide
whether the picture means anything.

So `save()` writes the caption beside the image as a sidecar. Separating the two
then takes a deliberate act rather than a moment of inattention.

Every caption states the n actually plotted, the statistic, how the axes were
scaled, and what the figure may **not** be read as:

> Pooled out-of-fold ROC, n=80 (40 positive), 300 assays, 5 outer folds. Pooled AUC
> 0.971 … All imputation, scaling, feature selection and tuning occurred inside the
> outer-training split. **Internal validation — not external validation.**

## The seven

| Function | Shows |
| --- | --- |
| `volcano()` | Effect against significance. Filled circles pass FDR; open squares reach raw p only |
| `group_boxplot()` | NPX by group, every observation drawn, per-assay n in the caption |
| `heatmap()` | Assays by sample, ordered by group and **not clustered** |
| `roc()` | Pooled out-of-fold ROC, held-out predictions only |
| `calibration()` | Predicted against observed, with the subject count behind each point |
| `optimism()` | Honest AUC beside the leaked one, and the batch control |
| `selection_frequency()` | How often each assay was chosen across outer folds |

## Conventions the figures enforce

**Grayscale is a requirement, not a courtesy.** Significance is encoded by marker
shape and fill as well as by colour, so a photocopy still reads. The heatmap is the
honest exception — there colour *is* the value — so it uses a diverging map centred
at zero and always shows its colourbar with units.

**Axes are not truncated.** `optimism()` spans the full 0–1 range, because a
truncated y-axis is how a small gap is made to look large. Where panels legitimately
carry different scales, as in `group_boxplot()`, the caption says so: panel heights
are not comparable between assays.

**Counts are per assay, not shared.** Missingness differs between assays, so
`group_boxplot()` reports the non-missing n for each one rather than quoting a single
figure that would be wrong for some of them.

**`heatmap()` never clusters silently.** A dendrogram that reorders samples can
manufacture the block structure a reader then interprets as biology, so samples stay
in group order and the caption records that.
