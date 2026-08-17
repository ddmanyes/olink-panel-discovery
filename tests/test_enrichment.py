"""Enrichment, exercised offline against locally supplied gene sets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from olink_panel import synth
from olink_panel.differential import crude_contrast
from olink_panel.enrichment import (
    go_ora,
    gsea_prerank,
    ranking_from_contrast,
    restrict_to_background,
)

pytest.importorskip("gseapy")

PANEL = [f"ASSAY_{i:04d}" for i in range(60)]

# One set is entirely on the panel, one only partly, one almost entirely off it.
GENE_SETS = {
    "ON_PANEL": [f"ASSAY_{i:04d}" for i in range(8)],
    "PARTLY_ON_PANEL": [f"ASSAY_{i:04d}" for i in range(4)] + ["OFF_1", "OFF_2", "OFF_3"],
    "MOSTLY_OFF_PANEL": ["OFF_4", "OFF_5", "OFF_6", "ASSAY_0059"],
}


# --- background handling ---------------------------------------------------


def test_restrict_trims_sets_to_what_was_measured():
    trimmed = restrict_to_background(GENE_SETS, PANEL, min_size=3)
    # The genome-wide size is the wrong denominator for a targeted panel.
    assert trimmed["PARTLY_ON_PANEL"] == [f"ASSAY_{i:04d}" for i in range(4)]
    assert "OFF_1" not in trimmed["PARTLY_ON_PANEL"]


def test_restrict_drops_sets_left_too_small_to_test():
    trimmed = restrict_to_background(GENE_SETS, PANEL, min_size=3)
    # Only one member survives, so no overlap could carry a meaningful p-value.
    assert "MOSTLY_OFF_PANEL" not in trimmed
    assert set(trimmed) == {"ON_PANEL", "PARTLY_ON_PANEL"}


def test_restrict_honours_a_stricter_minimum():
    assert restrict_to_background(GENE_SETS, PANEL, min_size=9) == {}


# --- over-representation ---------------------------------------------------


def test_ora_finds_a_set_the_hits_are_drawn_from():
    hits = [f"ASSAY_{i:04d}" for i in range(6)]
    result = go_ora(hits, PANEL, gene_sets=GENE_SETS)
    assert not result.empty
    top = result.sort_values("P-value").iloc[0]
    assert top["Term"] == "ON_PANEL"
    assert top["P-value"] < 0.05


def test_ora_rejects_hits_that_are_not_in_the_background():
    with pytest.raises(ValueError, match="absent from background"):
        go_ora(["NOT_ON_PANEL"], PANEL, gene_sets=GENE_SETS)


def test_ora_returns_empty_for_an_empty_hit_list():
    assert go_ora([], PANEL, gene_sets=GENE_SETS).empty


def test_ora_returns_empty_when_no_set_survives_the_background():
    assert go_ora(["ASSAY_0000"], PANEL, gene_sets=GENE_SETS, min_size=50).empty


# --- GSEA ------------------------------------------------------------------


def test_prerank_ranks_the_planted_set_at_the_top():
    dataset = synth.make_dataset(n_true_signal=8, effect_size=1.6, n_assays=60, seed=5)
    ranking = ranking_from_contrast(crude_contrast(dataset, case="case", control="control"))
    result = gsea_prerank(ranking, gene_sets=GENE_SETS, permutations=200, seed=0)

    assert not result.empty
    best = result.iloc[result["NES"].astype(float).abs().argmax()]
    # ON_PANEL is exactly the assays synth shifted, so it must carry the signal.
    assert best["Term"] == "ON_PANEL"


def test_prerank_returns_empty_for_an_empty_ranking():
    assert gsea_prerank(pd.Series(dtype=float), gene_sets=GENE_SETS).empty


def test_prerank_returns_empty_when_no_set_survives():
    ranking = pd.Series(np.linspace(2, -2, 60), index=PANEL)
    assert gsea_prerank(ranking, gene_sets=GENE_SETS, min_size=50).empty


# --- ranking statistic -----------------------------------------------------


def test_ranking_carries_the_direction_of_the_effect():
    contrast = pd.DataFrame(
        {"effect": [0.8, -0.8, 0.1], "p_value": [1e-4, 1e-4, 0.9]},
        index=["UP", "DOWN", "FLAT"],
    )
    ranking = ranking_from_contrast(contrast)
    assert ranking["UP"] > 0 > ranking["DOWN"]
    assert abs(ranking["FLAT"]) < abs(ranking["UP"])


def test_ranking_drops_infinities_from_a_zero_p_value():
    contrast = pd.DataFrame({"effect": [1.0, 1.0], "p_value": [0.0, 0.01]}, index=["A", "B"])
    ranking = ranking_from_contrast(contrast)
    assert list(ranking.index) == ["B"]


def test_ranking_accepts_an_adjusted_contrast_table():
    contrast = pd.DataFrame({"beta": [0.5, -0.5], "p_value": [0.001, 0.001]}, index=["A", "B"])
    ranking = ranking_from_contrast(contrast)
    assert ranking["A"] > 0 > ranking["B"]
