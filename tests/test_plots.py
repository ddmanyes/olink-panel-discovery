"""Figures must render, and their captions must carry the interpretive facts."""

from __future__ import annotations

import pytest

from olink_panel import plots, synth
from olink_panel.differential import crude_contrast
from olink_panel.validation import nested_cv, optimism_gap

pytest.importorskip("matplotlib")


@pytest.fixture(scope="module")
def dataset():
    return synth.make_dataset(n_true_signal=8, effect_size=1.2, seed=11)


@pytest.fixture(scope="module")
def contrast(dataset):
    return crude_contrast(dataset, case="case", control="control")


@pytest.fixture(scope="module")
def result(dataset):
    return nested_cv(dataset, positive="case", seed=0)


def test_volcano_caption_separates_fdr_from_raw(contrast):
    figure = plots.volcano(contrast)
    assert "Benjamini-Hochberg" in figure.caption
    assert "raw p" in figure.caption
    # A volcano that does not say which points are FDR hits is the failure mode.
    assert "untruncated" in figure.caption


def test_group_boxplot_caption_states_n_per_assay_not_per_group(dataset):
    # Missingness differs between assays, so one shared n would be wrong for some
    # of them. Every assay must carry its own counts.
    assays = synth.true_signal_assays(3)
    caption = plots.group_boxplot(dataset, assays).caption
    for assay in assays:
        assert f"{assay}: case n=" in caption
        assert "control n=" in caption
    assert "Non-missing observations plotted" in caption


def test_group_boxplot_rejects_an_unknown_assay(dataset):
    with pytest.raises(KeyError):
        plots.group_boxplot(dataset, ["NOT_AN_ASSAY"])


def test_heatmap_declares_that_samples_are_not_clustered(dataset):
    figure = plots.heatmap(dataset, synth.true_signal_assays(5))
    assert "not clustered" in figure.caption
    assert "n=80" in figure.caption


def test_roc_caption_refuses_to_claim_external_validation(result):
    figure = plots.roc(result)
    assert "Internal validation" in figure.caption
    assert "not external validation" in figure.caption
    assert f"n={result.n_samples}" in figure.caption


def test_calibration_caption_reports_bin_occupancy(result):
    figure = plots.calibration(result, bins=4)
    # A calibration point resting on three subjects must not read like one on thirty.
    assert "number of subjects behind each point" in figure.caption


def test_optimism_caption_names_the_gap(dataset):
    gap = optimism_gap(dataset, positive="case", seed=0)
    figure = plots.optimism(gap)
    assert f"{gap['optimism_gap']:+.3f}" in figure.caption
    assert "not truncated" in figure.caption


def test_optimism_caption_calls_out_a_dominating_batch_control(dataset):
    gap = {"honest_auc": 0.72, "optimistic_auc": 0.94, "optimism_gap": 0.22}
    figure = plots.optimism(gap, batch_control=0.98)
    assert "treated as technical" in figure.caption


def test_selection_frequency_caption_denies_being_a_panel(result):
    figure = plots.selection_frequency(result, top=8)
    assert "not a locked panel" in figure.caption


def test_save_writes_the_caption_beside_the_image(result, tmp_path):
    image, sidecar = plots.roc(result).save(tmp_path / "roc.png")
    assert image.exists() and image.stat().st_size > 0
    assert sidecar.name == "roc.png.caption.txt"
    assert "Internal validation" in sidecar.read_text(encoding="utf-8")
