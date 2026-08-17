"""Nested cross-validation, and the two controls that keep it honest.

The failure this module exists to prevent: select features on the full dataset,
tune on the full dataset, then cross-validate and report the resulting AUC. Every
sample has already influenced which features exist, so the "held-out" fold is not
held out. On a few hundred subjects against thousands of assays this reliably
produces AUCs above 0.95 that do not survive contact with a second cohort.

The defence has three parts, and all three ship here:

1. ``nested_cv`` — imputation, scaling, selection and tuning all happen inside the
   outer-training split. The outer test fold influences nothing.
2. ``naive_cv`` — deliberately makes the mistake above, so you can measure it. The
   difference between the two is the optimism gap. Report both numbers, always;
   a single flattering AUC is not interpretable on its own.
3. ``batch_only_control`` — runs the same pipeline against batch membership
   instead of the outcome. If the features predict which batch a sample came from
   as well as they predict the outcome, the finding is technical, not biological.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from olink_panel.contracts import NPXDataset

DEFAULT_GRID: dict[str, list] = {
    "select__k": [5, 10, 20, 50],
    "model__C": [0.01, 0.1, 1.0, 10.0],
}


@dataclass(frozen=True)
class NestedCVResult:
    """Pooled outer-fold performance and the evidence behind it."""

    auc: float
    n_samples: int
    n_assays: int
    fold_aucs: tuple[float, ...]
    predictions: pd.DataFrame
    selection_frequency: pd.Series = field(repr=False)

    def summary(self) -> str:
        folds = ", ".join(f"{value:.3f}" for value in self.fold_aucs)
        return (
            f"pooled outer AUC {self.auc:.3f} over {len(self.fold_aucs)} folds "
            f"[{folds}] on n={self.n_samples}, {self.n_assays} assays"
        )


def _pipeline() -> Pipeline:
    """Every fitted step lives here, so cloning it per fold refits all of them."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("select", SelectKBest(score_func=f_classif)),
            ("model", LogisticRegression(max_iter=5000, solver="liblinear")),
        ]
    )


def _capped_grid(grid: dict[str, list], n_assays: int) -> dict[str, list]:
    """Drop k values larger than the feature space, keeping at least one."""
    capped = dict(grid)
    if "select__k" in capped:
        usable = [k for k in capped["select__k"] if k <= n_assays]
        capped["select__k"] = usable or [min(n_assays, 5)]
    return capped


def nested_cv(
    dataset: NPXDataset,
    *,
    positive: str,
    outer_splits: int = 5,
    inner_splits: int = 4,
    grid: dict[str, list] | None = None,
    seed: int = 0,
) -> NestedCVResult:
    """Honest performance: nothing fitted on a sample is used to score that sample.

    The returned AUC is pooled across outer test folds rather than averaged, so
    small folds do not get equal weight with large ones.
    """
    X = dataset.matrix.to_numpy(dtype=float)
    y = dataset.labels(positive)
    features = dataset.matrix.columns
    search_grid = _capped_grid(grid or DEFAULT_GRID, dataset.n_assays)

    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    rows: list[dict[str, object]] = []
    fold_aucs: list[float] = []
    chosen: list[str] = []

    for fold, (train_index, test_index) in enumerate(outer.split(X, y)):
        inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
        search = GridSearchCV(
            _pipeline(), search_grid, scoring="roc_auc", cv=inner, n_jobs=-1, refit=True
        )
        # Fit sees outer-training rows only. This single line is the whole point.
        search.fit(X[train_index], y[train_index])

        scores = search.predict_proba(X[test_index])[:, 1]
        fold_aucs.append(float(roc_auc_score(y[test_index], scores)))
        selector = search.best_estimator_.named_steps["select"]
        chosen.extend(features[selector.get_support()].tolist())

        rows.extend(
            {
                "sample_id": dataset.matrix.index[index],
                "outer_fold": fold,
                "y_true": int(label),
                "y_score": float(score),
            }
            for index, label, score in zip(test_index, y[test_index], scores)
        )

    predictions = pd.DataFrame(rows)
    frequency = (
        pd.Series(chosen, dtype=str).value_counts() / outer_splits
        if chosen
        else pd.Series(dtype=float)
    )
    return NestedCVResult(
        auc=float(roc_auc_score(predictions["y_true"], predictions["y_score"])),
        n_samples=dataset.n_samples,
        n_assays=dataset.n_assays,
        fold_aucs=tuple(fold_aucs),
        predictions=predictions,
        selection_frequency=frequency,
    )


def naive_cv(
    dataset: NPXDataset,
    *,
    positive: str,
    k: int = 20,
    splits: int = 5,
    seed: int = 0,
) -> float:
    """The mistake, made on purpose, so its size can be quoted.

    Features are ranked once on every sample, then the same samples are used for
    cross-validation. Never report this number alone; report it beside
    ``nested_cv`` so the reader can see how much of the performance was selection.
    """
    X = dataset.matrix.to_numpy(dtype=float)
    y = dataset.labels(positive)

    imputed = SimpleImputer(strategy="median").fit_transform(X)
    scaled = StandardScaler().fit_transform(imputed)
    # Leakage on purpose: the selector sees the labels of every sample.
    selected = SelectKBest(f_classif, k=min(k, dataset.n_assays)).fit_transform(scaled, y)

    folds = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    scores = np.zeros(len(y), dtype=float)
    for train_index, test_index in folds.split(selected, y):
        model = LogisticRegression(max_iter=5000, solver="liblinear")
        model.fit(selected[train_index], y[train_index])
        scores[test_index] = model.predict_proba(selected[test_index])[:, 1]
    return float(roc_auc_score(y, scores))


def optimism_gap(dataset: NPXDataset, *, positive: str, seed: int = 0) -> dict[str, float]:
    """Both numbers and their difference, which is what belongs in a report."""
    honest = nested_cv(dataset, positive=positive, seed=seed).auc
    optimistic = naive_cv(dataset, positive=positive, seed=seed)
    return {
        "honest_auc": honest,
        "optimistic_auc": optimistic,
        "optimism_gap": optimistic - honest,
    }


def batch_only_control(
    dataset: NPXDataset,
    *,
    batch_column: str = "batch",
    positive_batch: str | None = None,
    seed: int = 0,
) -> NestedCVResult:
    """Negative control: predict the batch, not the outcome.

    Run this whenever samples were assayed across more than one plate, run or
    site. A high AUC here does not mean the assay works — it means the features
    carry a technical fingerprint, and any outcome model built on them is at risk
    of having learned the same fingerprint. Compare it against the outcome AUC
    before claiming a biological finding.
    """
    if batch_column not in dataset.metadata.columns:
        raise KeyError(f"metadata has no {batch_column!r} column to control against")

    batches = dataset.metadata[batch_column]
    target = positive_batch if positive_batch is not None else min(batches.unique())
    shadow_metadata = dataset.metadata.assign(group=np.where(batches == target, "case", "control"))
    shadow = NPXDataset(matrix=dataset.matrix, metadata=shadow_metadata)
    return nested_cv(shadow, positive="case", seed=seed)
