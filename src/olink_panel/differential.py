"""Per-assay differential abundance, reported crude and adjusted together.

A crude group contrast answers "do these two groups differ", which is rarely the
question. If the groups also differ in age, sex, medication or plate, the crude
hit list is partly a list of those. This module therefore returns both estimates
side by side rather than letting a caller quote whichever is more favourable —
and when adjustment removes every hit, that is the finding, not a bug to route
around.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from olink_panel.contracts import NPXDataset


def _bh(pvalues: pd.Series) -> pd.Series:
    """Benjamini-Hochberg q-values over the assays actually testable."""
    usable = pvalues.notna()
    q = pd.Series(np.nan, index=pvalues.index, dtype=float)
    if usable.any():
        q.loc[usable] = multipletests(pvalues[usable], method="fdr_bh")[1]
    return q


def crude_contrast(dataset: NPXDataset, *, case: str, control: str) -> pd.DataFrame:
    """Mann-Whitney U per assay, with BH q-values and effect sizes.

    Rank-based by default: NPX on a few dozen subjects per arm rarely earns a
    parametric assumption, and the t-test's extra power is not worth the risk.
    """
    groups = dataset.metadata["group"]
    case_rows = dataset.matrix[groups == case]
    control_rows = dataset.matrix[groups == control]
    if case_rows.empty or control_rows.empty:
        raise ValueError(f"contrast {case} vs {control} has an empty arm")

    records = []
    for assay in dataset.matrix.columns:
        a = case_rows[assay].dropna().to_numpy()
        b = control_rows[assay].dropna().to_numpy()
        if len(a) < 3 or len(b) < 3:
            records.append((assay, len(a), len(b), np.nan, np.nan))
            continue
        statistic, pvalue = stats.mannwhitneyu(a, b, alternative="two-sided")
        # Rank-biserial correlation: bounded, and readable without the sample size.
        effect = 2.0 * statistic / (len(a) * len(b)) - 1.0
        records.append((assay, len(a), len(b), float(effect), float(pvalue)))

    frame = pd.DataFrame(
        records, columns=["assay", "n_case", "n_control", "effect", "p_value"]
    ).set_index("assay")
    frame["q_value"] = _bh(frame["p_value"])
    return frame.sort_values("p_value")


def adjusted_contrast(
    dataset: NPXDataset, *, case: str, control: str, covariates: list[str]
) -> pd.DataFrame:
    """The same contrast as a linear model with covariates, refitted per assay."""
    import statsmodels.api as sm

    groups = dataset.metadata["group"]
    keep = groups.isin([case, control])
    design = dataset.metadata.loc[keep, covariates].copy()
    design = pd.get_dummies(design, drop_first=True).astype(float)
    design.insert(0, "group_is_case", (groups[keep] == case).astype(float))
    design = sm.add_constant(design, has_constant="add")

    records = []
    for assay in dataset.matrix.columns:
        y = dataset.matrix.loc[keep, assay]
        usable = y.notna() & design.notna().all(axis=1)
        if usable.sum() < design.shape[1] + 3:
            records.append((assay, np.nan, np.nan))
            continue
        fit = sm.OLS(y[usable], design[usable]).fit()
        records.append((assay, float(fit.params["group_is_case"]), float(fit.pvalues["group_is_case"])))

    frame = pd.DataFrame(records, columns=["assay", "beta", "p_value"]).set_index("assay")
    frame["q_value"] = _bh(frame["p_value"])
    return frame.sort_values("p_value")


def compare(
    dataset: NPXDataset, *, case: str, control: str, covariates: list[str], alpha: float = 0.05
) -> pd.DataFrame:
    """Crude and adjusted in one table. This is the table that belongs in a report."""
    crude = crude_contrast(dataset, case=case, control=control)
    adjusted = adjusted_contrast(dataset, case=case, control=control, covariates=covariates)
    merged = crude.join(adjusted, how="outer", rsuffix="_adjusted")
    merged["survives_adjustment"] = (merged["q_value"] < alpha) & (
        merged["q_value_adjusted"] < alpha
    )
    return merged.sort_values("p_value")
