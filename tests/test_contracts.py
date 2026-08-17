"""The front door: pivoting a vendor export, and every guard that stops a bad one.

Everything else in this package is tested against `synth.make_dataset`, which
builds an `NPXDataset` directly. These tests cover the path a real export takes
instead — and the contract failures that are supposed to stop an analysis before
it produces numbers nobody can defend.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from olink_panel.contracts import ContractError, NPXDataset, from_long

ASSAYS = ("ASSAY_A", "ASSAY_B")


def long_export(
    samples=("S001", "S002", "S003"), *, qc: dict[tuple[str, str], str] | None = None
) -> pd.DataFrame:
    """A minimal long-format export; ``qc`` overrides the flag for named cells."""
    qc = qc or {}
    rows = [
        {
            "sample_id": sample,
            "assay": assay,
            "npx": 5.0 + index + 0.5 * position,
            "assay_qc": qc.get((sample, assay), "PASS"),
        }
        for index, sample in enumerate(samples)
        for position, assay in enumerate(ASSAYS)
    ]
    return pd.DataFrame(rows)


def metadata_for(samples=("S001", "S002", "S003"), *, as_column: bool = True) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "sample_id": list(samples),
            "group": ["case", "control", "case"][: len(samples)],
            "age": [50.0, 61.0, 45.0][: len(samples)],
        }
    )
    return frame if as_column else frame.set_index("sample_id")


# --- the happy path --------------------------------------------------------


def test_from_long_pivots_to_one_row_per_sample():
    data = from_long(long_export(), metadata_for())
    assert data.n_samples == 3
    assert data.n_assays == 2
    assert list(data.matrix.columns) == list(ASSAYS)
    assert data.matrix.index.name == "sample_id"


def test_from_long_accepts_metadata_indexed_either_way():
    by_column = from_long(long_export(), metadata_for(as_column=True))
    by_index = from_long(long_export(), metadata_for(as_column=False))
    pd.testing.assert_frame_equal(by_column.matrix, by_index.matrix)
    pd.testing.assert_frame_equal(by_column.metadata, by_index.metadata)


def test_from_long_carries_extra_metadata_columns_through():
    data = from_long(long_export(), metadata_for())
    # Covariates must survive the pivot or adjusted_contrast has nothing to adjust for.
    assert "age" in data.metadata.columns
    assert data.metadata.loc["S002", "age"] == 61.0


# --- QC filtering ----------------------------------------------------------


def test_from_long_drops_rows_that_failed_vendor_qc():
    export = long_export(qc={("S002", "ASSAY_A"): "WARN"})
    data = from_long(export, metadata_for())
    assert np.isnan(data.matrix.loc["S002", "ASSAY_A"])
    assert not np.isnan(data.matrix.loc["S002", "ASSAY_B"])


def test_opting_out_of_qc_keeps_every_measurement():
    export = long_export(qc={("S002", "ASSAY_A"): "WARN"})
    data = from_long(export, metadata_for(), qc_column=None)
    assert not data.matrix.isna().any().any()


def test_naming_a_qc_column_that_is_absent_is_an_error():
    export = long_export().drop(columns=["assay_qc"])
    with pytest.raises(ContractError, match="qc_column"):
        from_long(export, metadata_for())


def test_the_qc_error_says_how_to_opt_out_and_what_that_costs():
    export = long_export().drop(columns=["assay_qc"])
    with pytest.raises(ContractError) as raised:
        from_long(export, metadata_for())
    # Silently skipping QC is the failure mode; the message must name the trade-off.
    assert "qc_column=None" in str(raised.value)
    assert "cannot be reproduced" in str(raised.value)


# --- guards on the export --------------------------------------------------


@pytest.mark.parametrize("column", ["sample_id", "assay", "npx"])
def test_a_missing_required_column_stops_the_analysis(column):
    with pytest.raises(ContractError, match="missing columns"):
        from_long(long_export().drop(columns=[column]), metadata_for())


def test_no_shared_sample_id_is_an_error_rather_than_an_empty_dataset():
    with pytest.raises(ContractError, match="no sample_id is present in both"):
        from_long(long_export(), metadata_for(samples=("X001", "X002")))


def test_only_samples_present_in_both_survive():
    # A partial overlap is normal — planned-but-not-assayed subjects sit in metadata.
    data = from_long(long_export(("S001", "S002")), metadata_for(("S001", "S002", "S003")))
    assert list(data.matrix.index) == ["S001", "S002"]
    assert list(data.metadata.index) == ["S001", "S002"]


# --- guards on the dataset itself ------------------------------------------


def test_matrix_and_metadata_must_share_one_index():
    matrix = pd.DataFrame({"A": [1.0, 2.0]}, index=["S001", "S002"])
    metadata = pd.DataFrame({"group": ["case", "control"]}, index=["S001", "S999"])
    with pytest.raises(ContractError, match="identical sample index"):
        NPXDataset(matrix=matrix, metadata=metadata)


def test_a_duplicated_sample_id_is_rejected():
    index = ["S001", "S001"]
    matrix = pd.DataFrame({"A": [1.0, 2.0]}, index=index)
    metadata = pd.DataFrame({"group": ["case", "control"]}, index=index)
    with pytest.raises(ContractError, match="sample_id must be unique"):
        NPXDataset(matrix=matrix, metadata=metadata)


def test_metadata_without_a_group_column_is_rejected():
    index = ["S001", "S002"]
    matrix = pd.DataFrame({"A": [1.0, 2.0]}, index=index)
    metadata = pd.DataFrame({"arm": ["case", "control"]}, index=index)
    with pytest.raises(ContractError, match="'group' column"):
        NPXDataset(matrix=matrix, metadata=metadata)


# --- labels and counts -----------------------------------------------------


def test_labels_marks_the_positive_group():
    data = from_long(long_export(), metadata_for())
    assert list(data.labels("case")) == [1, 0, 1]
    assert list(data.labels("control")) == [0, 1, 0]


def test_asking_for_a_group_that_does_not_exist_is_an_error():
    data = from_long(long_export(), metadata_for())
    # A typo here would otherwise produce an all-zero outcome and an AUC of 0.5.
    with pytest.raises(ContractError, match="absent from metadata"):
        data.labels("PA")


def test_group_counts_reports_what_is_actually_there():
    data = from_long(long_export(), metadata_for())
    counts = data.group_counts()
    assert counts["case"] == 2
    assert counts["control"] == 1
