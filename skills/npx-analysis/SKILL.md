---
name: npx-analysis
description: Run, extend, or audit an NPX biomarker analysis so the reported performance survives a second cohort. Use when analysing a new proteomics cohort, screening for differential proteins, evaluating a candidate panel, or deciding what evidence level a result actually supports.
---

# NPX Analysis

Performance numbers from small-cohort proteomics are only meaningful alongside the
design that produced them. This skill exists to keep that design honest before the
numbers exist, because afterwards is too late.

## Classify the request first

Decide which of these the work is, and say so in writing before running anything:

| Level | What it means |
| --- | --- |
| Exploratory | Hypothesis generation. No performance claim survives outside this cohort. |
| Internal validation | Held-out estimation within one cohort. Not external validation, however clean the folds. |
| Locked external validation | A frozen model applied unchanged to independent subjects. |

If work at any level causes feature reselection, threshold tuning, preprocessing
changes or model refitting, it is **development or model updating — not external
validation**. Relabel it and downgrade the claim. This reclassification is the most
common thing a reviewer catches, and the easiest thing to get right in advance.

## Freeze the design before looking

Fix the outcome, exclusions, covariates, preprocessing, seeds and validation design,
and record them, before inspecting any performance on the target contrast. A design
chosen after seeing the answer is not a design.

## While running

- Every supervised step — imputation, scaling, feature selection, hyperparameter
  tuning — belongs **inside** the cross-validation fold. `validation.nested_cv()`
  enforces this; hand-rolled loops usually do not.
- Report `validation.optimism_gap()`, not a single AUC. A flattering number with no
  companion is not interpretable, and the gap is the part a reader needs.
- If samples crossed more than one plate, run or site, run
  `validation.batch_only_control()`. If batch is more predictable than the outcome,
  the finding is technical until proven otherwise. Report the control either way,
  including when it is reassuring.
- Report `differential.compare()` rather than the crude contrast alone. If covariate
  adjustment removes every hit, **that is the result** — do not go looking for a
  covariate set that restores them.
- Enrichment needs the assayed panel as background, never the genome. A targeted
  panel was not a random draw from the genome.

## Do not

- Quote `NestedCVResult.selection_frequency` as a panel. It ranks hypotheses for the
  next study; it is not a locked feature set, and the AUC it came from is not that
  panel's AUC.
- Pick the best-performing candidate from a sweep and report its own cross-validated
  performance as the panel's performance. Selecting the maximum is itself a fitting
  step, and it is not free.
- Overwrite an existing run directory or a raw input.

## Completion criteria

- The evidence level is stated explicitly and matches what was actually done.
- Every supervised transformation happened inside a fold.
- Honest and optimistic AUCs both appear, with the gap between them.
- A batch control accompanies any multi-batch result.
- Crude and adjusted contrasts are both shown.
- Conclusions cite the artifact they came from, not a number typed from memory.
- Deviations from the frozen design are documented and downgrade the claim.
