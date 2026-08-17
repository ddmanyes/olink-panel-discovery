"""The claims this package makes, as tests."""

from __future__ import annotations

import pytest

from olink_panel import synth
from olink_panel.differential import compare, crude_contrast
from olink_panel.validation import batch_only_control, naive_cv, nested_cv, optimism_gap


@pytest.fixture(scope="module")
def noise_only():
    """No true signal at all. Any AUC above chance here is leakage."""
    return synth.make_dataset(n_true_signal=0, effect_size=0.0, seed=7)


@pytest.fixture(scope="module")
def with_signal():
    return synth.make_dataset(n_true_signal=8, effect_size=1.2, seed=7)


def test_nested_cv_is_near_chance_on_pure_noise(noise_only):
    # The headline claim: with no signal, the honest estimate does not invent one.
    result = nested_cv(noise_only, positive="case", seed=0)
    assert result.auc == pytest.approx(0.5, abs=0.15), result.summary()


def test_naive_cv_invents_signal_that_nested_cv_does_not(noise_only):
    # The mistake this package exists to prevent, demonstrated on data with no signal.
    leaked = naive_cv(noise_only, positive="case", seed=0)
    honest = nested_cv(noise_only, positive="case", seed=0).auc
    assert leaked > honest + 0.15


def test_nested_cv_recovers_real_signal(with_signal):
    assert nested_cv(with_signal, positive="case", seed=0).auc > 0.7


def test_optimism_gap_reports_both_numbers(with_signal):
    gap = optimism_gap(with_signal, positive="case", seed=0)
    assert set(gap) == {"honest_auc", "optimistic_auc", "optimism_gap"}
    assert gap["optimism_gap"] == pytest.approx(gap["optimistic_auc"] - gap["honest_auc"])


def test_batch_only_control_catches_a_batch_effect():
    confounded = synth.make_dataset(n_true_signal=0, effect_size=0.0, batch_effect=2.0, seed=3)
    assert batch_only_control(confounded, seed=0).auc > 0.9


def test_batch_only_control_is_quiet_without_a_batch_effect(noise_only):
    assert batch_only_control(noise_only, seed=0).auc == pytest.approx(0.5, abs=0.2)


def test_crude_contrast_finds_the_planted_assays(with_signal):
    table = crude_contrast(with_signal, case="case", control="control")
    planted = set(synth.true_signal_assays(8))
    assert planted & set(table.head(10).index)


def test_compare_reports_crude_and_adjusted_together(with_signal):
    table = compare(with_signal, case="case", control="control", covariates=["age", "sex"])
    assert {"q_value", "q_value_adjusted", "survives_adjustment"} <= set(table.columns)
