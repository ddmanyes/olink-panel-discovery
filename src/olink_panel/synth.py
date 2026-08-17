"""Synthetic NPX data, so the pipeline runs end to end with no real data.

Every example, test and doc in this project uses this generator. No real
measurement, subject or study design is distributed with this package.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from olink_panel.contracts import NPXDataset


def make_dataset(
    *,
    n_cases: int = 40,
    n_controls: int = 40,
    n_assays: int = 300,
    n_true_signal: int = 8,
    effect_size: float = 0.9,
    batch_effect: float = 0.0,
    missing_rate: float = 0.02,
    seed: int = 0,
) -> NPXDataset:
    """Draw a dataset with a known ground truth.

    ``n_true_signal`` assays are shifted by ``effect_size`` in cases. Everything
    else is noise, which is what makes this useful: a method that recovers far
    more than ``n_true_signal`` hits is overfitting, and you can see it happen.

    ``batch_effect`` adds a per-batch additive shift shared by all assays. Set it
    above zero to rehearse the failure this package is built to catch — a batch
    that predicts the outcome better than the biology does.
    """
    rng = np.random.default_rng(seed)
    n = n_cases + n_controls
    assays = [f"ASSAY_{i:04d}" for i in range(n_assays)]
    samples = [f"S{i:04d}" for i in range(n)]

    values = rng.normal(loc=5.0, scale=1.0, size=(n, n_assays))
    is_case = np.zeros(n, dtype=bool)
    is_case[:n_cases] = True
    values[is_case, :n_true_signal] += effect_size

    batch = np.where(np.arange(n) % 2 == 0, "B1", "B2")
    if batch_effect:
        values[batch == "B2"] += batch_effect

    if missing_rate:
        mask = rng.random(values.shape) < missing_rate
        values[mask] = np.nan

    matrix = pd.DataFrame(values, index=pd.Index(samples, name="sample_id"), columns=assays)
    metadata = pd.DataFrame(
        {
            "group": np.where(is_case, "case", "control"),
            "batch": batch,
            "age": rng.normal(55, 10, size=n).round(1),
            "sex": rng.choice(["F", "M"], size=n),
        },
        index=matrix.index,
    )
    return NPXDataset(matrix=matrix, metadata=metadata)


def true_signal_assays(n_true_signal: int = 8) -> list[str]:
    """The assays `make_dataset` actually shifted, for scoring a method."""
    return [f"ASSAY_{i:04d}" for i in range(n_true_signal)]
