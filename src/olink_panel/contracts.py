"""The input contract, checked once, up front.

A contract failure stops the analysis. It is never worked around with a silent
fallback: an analysis that quietly proceeds on data it did not understand
produces numbers nobody can defend later.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("sample_id", "assay", "npx")


class ContractError(ValueError):
    """Raised when input data does not meet the documented contract."""


@dataclass(frozen=True)
class NPXDataset:
    """A validated wide NPX matrix plus its sample metadata.

    ``matrix`` is samples x assays, indexed by ``sample_id``.
    ``metadata`` is indexed by the same ``sample_id`` and carries at least
    ``group``; optional columns (batch, plate, covariates) are passed through.
    """

    matrix: pd.DataFrame
    metadata: pd.DataFrame

    def __post_init__(self) -> None:
        if not self.matrix.index.equals(self.metadata.index):
            raise ContractError("matrix and metadata must share an identical sample index")
        if self.matrix.index.has_duplicates:
            raise ContractError("sample_id must be unique")
        if "group" not in self.metadata.columns:
            raise ContractError("metadata must carry a 'group' column")

    @property
    def n_samples(self) -> int:
        return len(self.matrix)

    @property
    def n_assays(self) -> int:
        return self.matrix.shape[1]

    def labels(self, positive: str) -> np.ndarray:
        """Binary outcome vector; 1 where group == positive."""
        if positive not in set(self.metadata["group"]):
            raise ContractError(f"group {positive!r} is absent from metadata")
        return (self.metadata["group"] == positive).to_numpy(dtype=int)

    def group_counts(self) -> pd.Series:
        return self.metadata["group"].value_counts()


def from_long(
    long_df: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    qc_column: str | None = "assay_qc",
    qc_pass: str = "PASS",
) -> NPXDataset:
    """Pivot a long-format NPX export into a validated dataset.

    ``qc_column`` is dropped to None only when the export genuinely has no
    per-assay QC flag. That is a real limitation of such an export and callers
    should record it: without it you cannot reproduce vendor QC filtering.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in long_df.columns]
    if missing:
        raise ContractError(f"long-format input is missing columns: {missing}")

    frame = long_df
    if qc_column is not None:
        if qc_column not in frame.columns:
            raise ContractError(
                f"qc_column {qc_column!r} not found; pass qc_column=None to opt out "
                "and record that vendor QC cannot be reproduced"
            )
        frame = frame[frame[qc_column] == qc_pass]

    matrix = frame.pivot_table(index="sample_id", columns="assay", values="npx")
    metadata = metadata.set_index("sample_id") if "sample_id" in metadata.columns else metadata

    shared = matrix.index.intersection(metadata.index)
    if len(shared) == 0:
        raise ContractError("no sample_id is present in both the NPX matrix and the metadata")
    return NPXDataset(matrix=matrix.loc[shared], metadata=metadata.loc[shared])
