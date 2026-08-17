"""The two commands, and the promise that neither touches anything it should not."""

from __future__ import annotations

import pytest

from olink_panel.cli import main


def test_init_creates_the_conventional_directories(tmp_path, capsys):
    main(["init", str(tmp_path)])
    for relative in ("data/raw", "data/interim", "results", "figures", "reports"):
        assert (tmp_path / relative).is_dir()
    assert (tmp_path / ".gitignore").exists()
    assert "read-only" in capsys.readouterr().out


def test_init_leaves_an_existing_gitignore_alone(tmp_path):
    (tmp_path / ".gitignore").write_text("# mine\n", encoding="utf-8")
    main(["init", str(tmp_path)])
    assert (tmp_path / ".gitignore").read_text(encoding="utf-8") == "# mine\n"


def test_demo_reports_both_aucs_and_the_gap(capsys):
    main(["demo", "--seed", "0"])
    out = capsys.readouterr().out
    assert "honest AUC" in out
    assert "optimistic AUC" in out
    assert "optimism gap" in out


def test_demo_flags_a_batch_that_beats_the_outcome(capsys):
    main(["demo", "--batch-effect", "2", "--seed", "0"])
    out = capsys.readouterr().out
    # The whole point of the rehearsal: the control must speak up.
    assert "treat any finding as technical" in out


def test_a_command_is_required():
    with pytest.raises(SystemExit):
        main([])
