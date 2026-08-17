"""Split the cohort, analyse each part alone, then ask whether they agree.

When samples were assayed across two plates, runs or sites, the usual move is to
put that factor in the model as a covariate. That assumes the technical shift is
the same size for every assay. Analysing within a stratum needs no such
assumption: inside one plate, the plate effect is zero by construction.

The cost is halved n per arm. So the comparison across strata should be about
*direction and ranking*, not about how many assays reached significance — with
half the subjects the hit count necessarily falls, and comparing it only misleads.

Two questions this module answers:

* :func:`effect_concordance` — do the strata rank the assays the same way?
* :func:`transfer` — does a panel chosen in one stratum still score in the other?

:func:`transfer` is the harsher of the two and usually the informative one. Every
function here is independent; combine them, or use one on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from olink_panel.contracts import NPXDataset


@dataclass(frozen=True)
class Concordance:
    """How far two strata agree about the same assays."""

    spearman: float
    n_assays: int
    hits_a: int
    hits_b: int
    direction_a_to_b: float
    direction_b_to_a: float

    def __str__(self) -> str:
        return (
            f"Spearman {self.spearman:+.3f} over {self.n_assays} assays; "
            f"direction agreement {self.direction_a_to_b:.0%} (A->B, {self.hits_a} hits) "
            f"and {self.direction_b_to_a:.0%} (B->A, {self.hits_b} hits)"
        )


def split_by(dataset: NPXDataset, column: str) -> dict[str, NPXDataset]:
    """One dataset per level of a metadata column, each a full ``NPXDataset``."""
    if column not in dataset.metadata.columns:
        raise KeyError(f"metadata has no {column!r} column")

    parts: dict[str, NPXDataset] = {}
    for level, rows in dataset.metadata.groupby(column, sort=True):
        parts[str(level)] = NPXDataset(matrix=dataset.matrix.loc[rows.index], metadata=rows)
    if len(parts) < 2:
        raise ValueError(f"{column!r} has fewer than two levels; nothing to compare")
    return parts


def effect_concordance(
    contrast_a: pd.DataFrame, contrast_b: pd.DataFrame, *, alpha: float = 0.05
) -> Concordance:
    """Rank correlation and directional agreement between two strata.

    Directional agreement is reported **both ways**. Taking the assays significant
    in A and asking how many point the same way in B is a different number from the
    reverse, and quoting only the flattering direction is a selection effect in
    itself.
    """
    effect = "effect" if "effect" in contrast_a.columns else "beta"
    shared = contrast_a.index.intersection(contrast_b.index)
    a = contrast_a.loc[shared]
    b = contrast_b.loc[shared]

    usable = a[effect].notna() & b[effect].notna()
    spearman = (
        float(stats.spearmanr(a.loc[usable, effect], b.loc[usable, effect]).statistic)
        if usable.sum() > 2
        else float("nan")
    )

    def agreement(source: pd.DataFrame, target: pd.DataFrame) -> tuple[int, float]:
        hits = source.index[source["p_value"] < alpha]
        if len(hits) == 0:
            return 0, float("nan")
        same = np.sign(source.loc[hits, effect]) == np.sign(target.loc[hits, effect])
        return len(hits), float(same.mean())

    hits_a, a_to_b = agreement(a, b)
    hits_b, b_to_a = agreement(b, a)
    return Concordance(
        spearman=spearman,
        n_assays=int(usable.sum()),
        hits_a=hits_a,
        hits_b=hits_b,
        direction_a_to_b=a_to_b,
        direction_b_to_a=b_to_a,
    )


def _pipeline(k: int, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("select", SelectKBest(f_classif, k=k)),
            ("model", LogisticRegression(max_iter=5000, solver="liblinear", random_state=seed)),
        ]
    )


def _fit_and_score(
    train: NPXDataset, test: NPXDataset, *, positive: str, k: int, seed: int
) -> tuple[float, tuple[str, ...]]:
    """Select and fit on ``train`` only, then score ``test`` once."""
    shared = train.matrix.columns.intersection(test.matrix.columns)
    pipeline = _pipeline(min(k, len(shared)), seed)
    pipeline.fit(train.matrix[shared].to_numpy(dtype=float), train.labels(positive))
    scores = pipeline.predict_proba(test.matrix[shared].to_numpy(dtype=float))[:, 1]
    chosen = shared[pipeline.named_steps["select"].get_support()]
    return float(roc_auc_score(test.labels(positive), scores)), tuple(chosen)


def _within(dataset: NPXDataset, *, positive: str, k: int, splits: int, seed: int) -> float:
    """Cross-validated AUC inside one stratum, selection refitted per fold."""
    X = dataset.matrix.to_numpy(dtype=float)
    y = dataset.labels(positive)
    folds = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    scores = np.zeros(len(y), dtype=float)
    for train_index, test_index in folds.split(X, y):
        pipeline = _pipeline(min(k, dataset.n_assays), seed)
        pipeline.fit(X[train_index], y[train_index])
        scores[test_index] = pipeline.predict_proba(X[test_index])[:, 1]
    return float(roc_auc_score(y, scores))


def transfer(
    dataset: NPXDataset,
    *,
    column: str,
    positive: str,
    k: int = 20,
    splits: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Select in one stratum, score in another, beside the within-stratum value.

    The within-stratum AUC is cross-validated, so it is already honest about
    selection — but both numbers come from the same subjects. The transfer AUC uses
    subjects the model never saw in any capacity, which is why it is usually much
    lower, and why the gap between them is the number worth reporting.

    ``overlap_with_test_selection`` counts assays common to the two strata's own
    selections. Zero overlap alongside a respectable transfer AUC means the strata
    found different routes to the same outcome — worth knowing before calling
    either selection a panel.
    """
    parts = split_by(dataset, column)
    within = {
        name: _within(part, positive=positive, k=k, splits=splits, seed=seed)
        for name, part in parts.items()
    }
    picks: dict[str, tuple[str, ...]] = {}

    rows: list[dict[str, object]] = []
    for train_name, train_part in parts.items():
        for test_name, test_part in parts.items():
            if train_name == test_name:
                continue
            auc, chosen = _fit_and_score(train_part, test_part, positive=positive, k=k, seed=seed)
            picks[train_name] = chosen
            rows.append(
                {
                    "train_stratum": train_name,
                    "test_stratum": test_name,
                    "n_train": train_part.n_samples,
                    "n_test": test_part.n_samples,
                    "within_train_auc": within[train_name],
                    "transfer_auc": auc,
                    "drop": within[train_name] - auc,
                    "assays_selected": len(chosen),
                }
            )

    frame = pd.DataFrame(rows)
    frame["overlap_with_test_selection"] = [
        len(set(picks.get(row["train_stratum"], ())) & set(picks.get(row["test_stratum"], ())))
        for _, row in frame.iterrows()
    ]
    return frame
