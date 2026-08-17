---
name: npx-figures
description: Create or audit figures for an NPX biomarker analysis so the graphic cannot claim more than the underlying result supports. Use for volcano plots, ROC and calibration curves, paired or longitudinal graphics, forest plots, and figure captions.
---

# NPX Figures

A figure is a claim. It is read faster than the text, quoted more often, and
survives longer — so it must not imply an evidence level the analysis does not
support.

## Before drawing

Identify the source artifact, the cohort and its actual n, the comparison, the
statistic, and the evidence level the underlying result was assigned. If any of the
five is unknown, resolve it before drawing rather than after.

## While drawing

- Label axes with the variable, the scale and the unit.
- **Distinguish raw p-values from FDR-adjusted values** in every annotation, legend
  and caption. Conflating the two is the most common way a figure overstates.
- Show uncertainty when the result supports it. Omit it when the n cannot carry it,
  rather than drawing a band that implies precision the data lacks.
- Preserve pairing for longitudinal data; never imply pairing for independent
  observations.
- Never truncate an axis without disclosing it, add smoothing the analysis did not
  do, or plot training performance where a reader will assume validated performance.
- Check the figure in grayscale. Colour must not be the only carrier of meaning.

## Caption contract

Every caption states: the cohort and the **actual n plotted** (after exclusions),
the comparison or outcome, the statistic and its uncertainty or FDR rule, the
evidence level, the source artifact, and any exclusions or sensitivity samples.

A caption that would still be true if the numbers changed is not specific enough.

## Do not

- Let a figure upgrade exploratory, internal or longitudinal evidence into external
  validation — through its caption, its title, or by sitting beside one that is.
- Plot a candidate selected from a sweep without saying it was selected from a sweep.
- Resolve a mismatch between a figure and its source artifact by editing the figure.

## Completion criteria

- Every plotted value traces to a source artifact.
- Plotted counts reconcile against that artifact.
- The caption carries all seven elements above.
- Raw and adjusted significance are visually distinguishable.
- The rendered image has no clipping, overlap or illegible text, and reads in
  grayscale.
- The evidence level shown is the evidence level assigned.
