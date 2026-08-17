"""Intervals and reference bands, so a single number is never quoted alone.

An AUC of 0.68 is uninterpretable on its own. Three things make it readable, and
all three are resampling:

* how precise it is — :func:`bootstrap_auc`, stratified so class balance survives
  every resample;
* what it would look like with no signal at all — :func:`permutation_null`, which
  shuffles the outcome and recomputes the same statistic;
* what an arbitrary set of assays of the same size achieves — :func:`random_panel_null`,
  the control a "discovered" panel most often fails.

Bands are reported as percentile intervals rather than p-values, so a reader can
see where the observation sits without first agreeing with you about a threshold.

Every function here takes plain arrays or a dataset and returns a small frozen
result. Nothing is written, nothing is cached, and no function assumes another was
called first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from olink_panel.contracts import NPXDataset


@dataclass(frozen=True)
class Interval:
    """A point estimate with a percentile confidence interval."""

    point: float
    lower: float
    upper: float
    level: float
    n_resamples: int

    def __str__(self) -> str:
        return (
            f"{self.point:.3f} "
            f"({self.level:.0%} CI {self.lower:.3f}-{self.upper:.3f}, "
            f"{self.n_resamples} resamples)"
        )


@dataclass(frozen=True)
class ReferenceBand:
    """An observed statistic beside the distribution it is judged against."""

    observed: float
    lower: float
    median: float
    upper: float
    n_draws: int
    label: str

    @property
    def exceeds(self) -> bool:
        """True when the observation sits above the band entirely."""
        return self.observed > self.upper

    @property
    def inside(self) -> bool:
        """True when the observation is indistinguishable from the reference."""
        return self.lower <= self.observed <= self.upper

    def __str__(self) -> str:
        verdict = "above" if self.exceeds else ("inside" if self.inside else "below")
        return (
            f"{self.observed:.3f} sits {verdict} the {self.label} band "
            f"[{self.lower:.3f}, {self.upper:.3f}] "
            f"(median {self.median:.3f}, {self.n_draws} draws)"
        )


def _percentiles(draws: np.ndarray, level: float) -> tuple[float, float]:
    tail = (1.0 - level) / 2.0
    return (
        float(np.percentile(draws, 100 * tail)),
        float(np.percentile(draws, 100 * (1.0 - tail))),
    )


def bootstrap_auc(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
    *,
    level: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 0,
) -> Interval:
    """Stratified bootstrap percentile interval for a ROC AUC.

    Resampling happens within each class rather than over all subjects at once. An
    unstratified bootstrap of 40 cases and 40 controls will occasionally draw a
    replicate with a badly skewed balance — or, at small n, one with a single class,
    where AUC is undefined. Holding the per-class counts fixed removes a source of
    variance that has nothing to do with the question.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        raise ValueError("AUC needs both classes present")

    rng = np.random.default_rng(seed)
    positive = np.flatnonzero(y_true == 1)
    negative = np.flatnonzero(y_true == 0)

    draws = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        take = np.concatenate(
            (
                rng.choice(positive, size=len(positive), replace=True),
                rng.choice(negative, size=len(negative), replace=True),
            )
        )
        draws[index] = roc_auc_score(y_true[take], y_score[take])

    lower, upper = _percentiles(draws, level)
    return Interval(
        point=float(roc_auc_score(y_true, y_score)),
        lower=lower,
        upper=upper,
        level=level,
        n_resamples=n_resamples,
    )


def permutation_null(
    dataset: NPXDataset,
    statistic: Callable[[NPXDataset], float],
    *,
    n_permutations: int = 200,
    level: float = 0.95,
    seed: int = 0,
) -> ReferenceBand:
    """Where ``statistic`` lands when the outcome carries no information.

    Group labels are shuffled and the whole statistic recomputed — not just the
    final score. If the statistic includes feature selection, the selection is
    redone on every permutation, which is the point: a null that skips the
    selection step is not a null for a pipeline that has one.
    """
    rng = np.random.default_rng(seed)
    groups = dataset.metadata["group"].to_numpy()

    draws = np.empty(n_permutations, dtype=float)
    for index in range(n_permutations):
        shuffled = dataset.metadata.assign(group=rng.permutation(groups))
        draws[index] = statistic(NPXDataset(matrix=dataset.matrix, metadata=shuffled))

    lower, upper = _percentiles(draws, level)
    return ReferenceBand(
        observed=float(statistic(dataset)),
        lower=lower,
        median=float(np.median(draws)),
        upper=upper,
        n_draws=n_permutations,
        label="permutation null",
    )


def random_panel_null(
    dataset: NPXDataset,
    statistic: Callable[[NPXDataset], float],
    *,
    panel_size: int,
    observed: float,
    n_panels: int = 200,
    level: float = 0.95,
    seed: int = 0,
) -> ReferenceBand:
    """What an arbitrary panel of the same size achieves on the same data.

    If drawing ``panel_size`` assays at random does as well as the panel you
    selected, the selection contributed nothing: the performance belongs to the
    sample size and to how separable the outcome was, not to those assays.

    ``observed`` is supplied rather than recomputed, so the comparison uses the
    real panel's performance however it was arrived at.
    """
    if panel_size > dataset.n_assays:
        raise ValueError(f"panel_size {panel_size} exceeds {dataset.n_assays} assays")

    rng = np.random.default_rng(seed)
    assays = np.asarray(dataset.matrix.columns)

    draws = np.empty(n_panels, dtype=float)
    for index in range(n_panels):
        chosen = rng.choice(assays, size=panel_size, replace=False)
        subset = NPXDataset(matrix=dataset.matrix[list(chosen)], metadata=dataset.metadata)
        draws[index] = statistic(subset)

    lower, upper = _percentiles(draws, level)
    return ReferenceBand(
        observed=float(observed),
        lower=lower,
        median=float(np.median(draws)),
        upper=upper,
        n_draws=n_panels,
        label=f"random {panel_size}-assay panel",
    )
