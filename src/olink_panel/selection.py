"""Three feature-selection methods, and the rule that they must agree.

Any single selector, run on a few dozen subjects against thousands of assays, will
return a confident list — and a different selector will return a different
confident list. Requiring agreement between methods that fail in different ways (a
sparse linear penalty, resampling stability, a tree-based comparison against noise)
discards the assays only one of them liked.

That is a filter on the *candidate list*, not a validation. A consensus set still
has to earn its performance estimate inside a cross-validation fold like anything
else; see :mod:`olink_panel.validation`.

Boruta is implemented here rather than taken from the ``boruta`` package, which is
unmaintained and pins old scikit-learn versions. The algorithm is short, and having
it in the repository means this project's tests cover it.

Each selector is independent: call one, or all three and combine them with
:func:`consensus`. Nothing is written and no call order is assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from olink_panel.contracts import NPXDataset


@dataclass(frozen=True)
class Selection:
    """What one selector chose, and how strongly."""

    method: str
    assays: tuple[str, ...]
    scores: pd.Series = field(repr=False)

    def __len__(self) -> int:
        return len(self.assays)


def _prepared(dataset: NPXDataset, positive: str) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """Impute and scale. Callers cross-validating must do this inside the fold."""
    X = dataset.matrix.to_numpy(dtype=float)
    X = SimpleImputer(strategy="median").fit_transform(X)
    X = StandardScaler().fit_transform(X)
    return X, dataset.labels(positive), dataset.matrix.columns


def lasso_select(
    dataset: NPXDataset, *, positive: str, C: float = 0.1, seed: int = 0
) -> Selection:
    """L1-penalised logistic regression; assays with a non-zero coefficient.

    ``C`` is inverse regularisation — smaller is sparser. It is deliberately not
    tuned here: tuning it against the outcome is a supervised step and belongs
    inside a fold, not in a candidate-generation helper.
    """
    X, y, assays = _prepared(dataset, positive)
    model = LogisticRegression(
        l1_ratio=1.0, C=C, solver="liblinear", max_iter=5000, random_state=seed
    ).fit(X, y)

    coefficients = pd.Series(np.abs(model.coef_[0]), index=assays)
    chosen = coefficients[coefficients > 0].sort_values(ascending=False)
    return Selection(method="lasso", assays=tuple(chosen.index), scores=chosen)


def stability_select(
    dataset: NPXDataset,
    *,
    positive: str,
    n_resamples: int = 100,
    subsample: float = 0.75,
    threshold: float = 0.75,
    C: float = 0.1,
    seed: int = 0,
) -> Selection:
    """How often LASSO keeps an assay across subsamples of the subjects.

    A coefficient surviving one fit on one sample says little. Refitting on many
    subsamples and keeping only assays chosen in at least ``threshold`` of them
    drops those that depended on a handful of subjects — which, at these sample
    sizes, is most of them.
    """
    X, y, assays = _prepared(dataset, positive)
    rng = np.random.default_rng(seed)
    counts = np.zeros(len(assays), dtype=float)
    size = max(round(subsample * len(y)), 4)

    completed = 0
    for _ in range(n_resamples):
        take = rng.choice(len(y), size=size, replace=False)
        if len(np.unique(y[take])) < 2:  # a subsample can lose a class entirely
            continue
        model = LogisticRegression(
            l1_ratio=1.0, C=C, solver="liblinear", max_iter=5000
        ).fit(X[take], y[take])
        counts += (np.abs(model.coef_[0]) > 0).astype(float)
        completed += 1

    if completed == 0:
        raise ValueError("every subsample lost a class; lower subsample or raise n")

    frequency = pd.Series(counts / completed, index=assays)
    chosen = frequency[frequency >= threshold].sort_values(ascending=False)
    return Selection(method="stability", assays=tuple(chosen.index), scores=chosen)


def boruta_select(
    dataset: NPXDataset,
    *,
    positive: str,
    n_estimators: int = 200,
    max_rounds: int = 50,
    alpha: float = 0.05,
    seed: int = 0,
) -> Selection:
    """All-relevant selection against shadow features.

    Each round duplicates every assay, shuffles the copy to destroy its
    relationship with the outcome, and fits a forest on the doubled matrix. A real
    assay scores a hit when it beats the best shadow that round. Across rounds the
    hits are tested against a fair coin with Bonferroni correction: significantly
    above it confirms the assay, significantly below rejects it, and the rest stay
    undecided until the rounds run out.

    Unlike LASSO this keeps correlated assays carrying the same signal — which is
    what you want in a candidate list, and not what you want in a final model.
    """
    X, y, assays = _prepared(dataset, positive)

    # Bonferroni over every assay means the best attainable p-value is 2 * 0.5**rounds.
    # Below the round count where that clears the bound, nothing can ever be confirmed
    # and the caller would silently receive an empty selection. Say so instead.
    minimum_rounds = math.ceil(math.log2(2 * len(assays) / alpha))
    if max_rounds < minimum_rounds:
        raise ValueError(
            f"max_rounds={max_rounds} cannot confirm any assay: with {len(assays)} assays "
            f"at alpha={alpha}, even a perfect hit record only reaches "
            f"p=2*0.5**{max_rounds}, above the Bonferroni bound {alpha / len(assays):.2e}. "
            f"Use max_rounds >= {minimum_rounds}."
        )

    rng = np.random.default_rng(seed)
    hits = np.zeros(len(assays), dtype=int)
    undecided = np.ones(len(assays), dtype=bool)
    confirmed = np.zeros(len(assays), dtype=bool)
    completed = 0

    for round_index in range(max_rounds):
        if not undecided.any():
            break
        active = np.flatnonzero(undecided)
        real = X[:, active]
        shadow = np.column_stack([rng.permutation(real[:, i]) for i in range(real.shape[1])])

        forest = RandomForestClassifier(
            n_estimators=n_estimators, random_state=seed + round_index, n_jobs=-1
        ).fit(np.hstack([real, shadow]), y)
        importance = forest.feature_importances_
        ceiling = importance[real.shape[1]:].max()
        hits[active] += (importance[: real.shape[1]] > ceiling).astype(int)
        completed += 1

        # Two-sided binomial test against a fair coin, Bonferroni over live assays.
        bound = alpha / max(int(undecided.sum()), 1)
        for index in np.flatnonzero(undecided):
            if stats.binomtest(int(hits[index]), completed, 0.5).pvalue >= bound:
                continue
            undecided[index] = False
            confirmed[index] = hits[index] > completed / 2

    scores = pd.Series(hits / max(completed, 1), index=assays)
    chosen = scores[confirmed].sort_values(ascending=False)
    return Selection(method="boruta", assays=tuple(chosen.index), scores=chosen)


def consensus(*selections: Selection, min_agreement: int = 2) -> pd.DataFrame:
    """Assays chosen by at least ``min_agreement`` of the selectors.

    The returned frame keeps the per-method votes rather than only the surviving
    names, so a reader can tell whether an assay scraped through on the minimum or
    was picked by everything.
    """
    if len(selections) < min_agreement:
        raise ValueError(f"min_agreement={min_agreement} needs at least that many selections")

    votes = pd.DataFrame(
        {
            selection.method: pd.Series(1, index=list(selection.assays), dtype="int64")
            for selection in selections
        }
    ).fillna(0).astype(int)

    votes["n_methods"] = votes.sum(axis=1)
    survivors = votes[votes["n_methods"] >= min_agreement]
    return survivors.sort_values("n_methods", ascending=False)
