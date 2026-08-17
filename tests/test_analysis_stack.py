"""Resampling, stratified transfer, selection consensus, and the report gate."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from olink_panel import synth
from olink_panel.contracts import NPXDataset
from olink_panel.differential import crude_contrast
from olink_panel.report import Report
from olink_panel.resampling import bootstrap_auc, permutation_null, random_panel_null
from olink_panel.selection import boruta_select, consensus, lasso_select, stability_select
from olink_panel.stratified import effect_concordance, split_by, transfer
from olink_panel.validation import nested_cv


@pytest.fixture(scope="module")
def signal():
    return synth.make_dataset(n_true_signal=8, effect_size=1.4, n_assays=120, seed=17)


@pytest.fixture(scope="module")
def noise():
    return synth.make_dataset(n_true_signal=0, effect_size=0.0, n_assays=120, seed=17)


# --- resampling ------------------------------------------------------------


def test_bootstrap_interval_brackets_the_point_estimate(signal):
    result = nested_cv(signal, positive="case", seed=0)
    interval = bootstrap_auc(
        result.predictions["y_true"], result.predictions["y_score"], n_resamples=300
    )
    assert interval.lower <= interval.point <= interval.upper
    assert interval.level == 0.95


def test_bootstrap_is_stratified_so_a_replicate_never_loses_a_class():
    # 6 positives against 60 negatives: an unstratified bootstrap would sometimes
    # draw zero positives and leave the AUC undefined.
    rng = np.random.default_rng(0)
    y_true = np.array([1] * 6 + [0] * 60)
    y_score = np.concatenate([rng.normal(1.0, 1.0, 6), rng.normal(0.0, 1.0, 60)])
    interval = bootstrap_auc(y_true, y_score, n_resamples=400, seed=1)
    assert 0.0 <= interval.lower <= interval.upper <= 1.0


def test_bootstrap_refuses_a_single_class():
    with pytest.raises(ValueError, match="both classes"):
        bootstrap_auc(np.ones(10), np.linspace(0, 1, 10))


def test_permutation_null_covers_the_observation_when_there_is_no_signal(noise):
    band = permutation_null(
        noise,
        lambda data: nested_cv(data, positive="case", outer_splits=3, seed=0).auc,
        n_permutations=12,
        seed=3,
    )
    assert band.inside, str(band)
    assert not band.exceeds


def test_permutation_null_is_exceeded_when_signal_is_real(signal):
    band = permutation_null(
        signal,
        lambda data: nested_cv(data, positive="case", outer_splits=3, seed=0).auc,
        n_permutations=12,
        seed=3,
    )
    assert band.exceeds, str(band)


def test_random_panel_null_deflates_a_panel_that_earned_nothing(noise):
    def score(data):
        return nested_cv(data, positive="case", outer_splits=3, seed=0).auc

    observed = score(noise)
    band = random_panel_null(
        noise, score, panel_size=10, observed=observed, n_panels=12, seed=5
    )
    # With no signal anywhere, an arbitrary panel does as well as any other.
    assert band.inside, str(band)


def test_random_panel_null_rejects_an_oversized_panel(noise):
    with pytest.raises(ValueError, match="exceeds"):
        random_panel_null(noise, lambda d: 0.5, panel_size=10_000, observed=0.5)


# --- selection -------------------------------------------------------------


def test_lasso_recovers_planted_assays(signal):
    chosen = lasso_select(signal, positive="case")
    assert set(synth.true_signal_assays(8)) & set(chosen.assays)


def test_stability_selection_keeps_fewer_than_the_whole_panel(signal):
    # Requiring survival across 75% of subsamples must discard candidates that
    # depended on a handful of subjects.
    stable = stability_select(signal, positive="case", n_resamples=25, seed=0)
    assert len(stable) < signal.n_assays
    assert all(score >= 0.75 for score in stable.scores)


def test_boruta_confirms_planted_assays_and_rejects_most_noise(signal):
    chosen = boruta_select(signal, positive="case", n_estimators=60, max_rounds=20, seed=0)
    assert set(synth.true_signal_assays(8)) & set(chosen.assays)
    # All-relevant selection keeps correlates, but should not keep half the panel.
    assert len(chosen) < signal.n_assays / 2


def test_boruta_refuses_a_round_count_that_can_never_confirm_anything(signal):
    # 120 assays at alpha=0.05 need 13 rounds before a perfect record clears the
    # Bonferroni bound. Fewer than that would silently return an empty selection.
    with pytest.raises(ValueError, match="cannot confirm any assay"):
        boruta_select(signal, positive="case", max_rounds=8)


def test_consensus_keeps_only_assays_two_methods_agree_on(signal):
    lasso = lasso_select(signal, positive="case")
    stable = stability_select(signal, positive="case", n_resamples=25, seed=0)
    boruta = boruta_select(signal, positive="case", n_estimators=60, max_rounds=20, seed=0)

    agreed = consensus(lasso, stable, boruta, min_agreement=2)
    assert (agreed["n_methods"] >= 2).all()
    assert set(agreed.index) <= set(lasso.assays) | set(stable.assays) | set(boruta.assays)


def test_consensus_rejects_a_threshold_it_cannot_meet(signal):
    lasso = lasso_select(signal, positive="case")
    with pytest.raises(ValueError, match="at least"):
        consensus(lasso, min_agreement=2)


# --- stratified ------------------------------------------------------------


def test_split_by_partitions_every_sample_exactly_once(signal):
    parts = split_by(signal, "batch")
    assert sum(part.n_samples for part in parts.values()) == signal.n_samples
    assert set().union(*(set(part.matrix.index) for part in parts.values())) == set(
        signal.matrix.index
    )


def test_split_by_refuses_a_single_level(signal):
    single = signal.metadata.assign(site="only")
    with pytest.raises(ValueError, match="fewer than two levels"):
        split_by(NPXDataset(matrix=signal.matrix, metadata=single), "site")


def test_concordance_reports_agreement_in_both_directions(signal):
    parts = split_by(signal, "batch")
    a, b = (parts[name] for name in sorted(parts))
    result = effect_concordance(
        crude_contrast(a, case="case", control="control"),
        crude_contrast(b, case="case", control="control"),
    )
    # Both directions are separate numbers; quoting one alone is a selection effect.
    assert result.n_assays == signal.n_assays
    assert result.hits_a >= 0 and result.hits_b >= 0
    assert -1.0 <= result.spearman <= 1.0


def test_transfer_reports_the_drop_from_within_to_across_strata(signal):
    frame = transfer(signal, column="batch", positive="case", k=10, splits=3, seed=0)
    assert len(frame) == 2  # B1 -> B2 and B2 -> B1
    assert np.allclose(frame["drop"], frame["within_train_auc"] - frame["transfer_auc"])
    assert set(frame.columns) >= {"overlap_with_test_selection", "n_train", "n_test"}


# --- report ----------------------------------------------------------------


def test_report_refuses_to_render_without_an_evidence_level():
    report = Report(title="Untitled").cannot_claim("nothing")
    with pytest.raises(ValueError, match="set_evidence_level"):
        report.render()


def test_report_refuses_to_render_without_limitations():
    report = Report(title="Untitled").set_evidence_level("exploratory")
    with pytest.raises(ValueError, match="cannot_claim"):
        report.render()


def test_report_rejects_an_invented_evidence_level():
    with pytest.raises(ValueError, match="evidence level"):
        Report(title="Untitled").set_evidence_level("clinically validated")


def test_report_renders_tables_and_carries_its_limitations(tmp_path):
    report = Report(title="Discovery run", summary="Synthetic data.")
    report.set_evidence_level("exploratory")
    section = report.add_section("Findings", body="Ranked by raw p-value.")
    section.add_table(pd.DataFrame({"assay": ["A", "B"], "q": [0.01, 0.20]}), note="BH q.")
    report.cannot_claim("Nothing here has been validated on independent subjects.")
    report.needs("An independent cohort", "Nothing above generalises without one.")

    rendered = report.render()
    assert "**Evidence level:** Exploratory" in rendered
    assert "## What this report cannot claim" in rendered
    assert "independent subjects" in rendered
    assert "## What is still missing" in rendered

    written = report.save(tmp_path / "report.md")
    assert "cannot claim" in written.read_text(encoding="utf-8")
