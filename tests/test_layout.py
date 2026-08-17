"""The project layout, and the files it refuses to overwrite."""

from __future__ import annotations

from olink_panel.layout import ProjectLayout


def test_create_makes_every_directory(tmp_path):
    layout = ProjectLayout.at(tmp_path).create()
    for directory in layout.directories:
        assert directory.is_dir()
    assert layout.raw == tmp_path / "data" / "raw"
    assert layout.reports == tmp_path / "reports"


def test_gitignore_excludes_data_but_not_results(tmp_path):
    ProjectLayout.at(tmp_path).create()
    ignored = (tmp_path / ".gitignore").read_text(encoding="utf-8")
    assert "data/" in ignored
    # Aggregate outputs stay tracked; the warning about subject-level rows carries
    # the nuance rather than a blanket exclusion.
    assert "\nresults/\n" not in ignored
    assert "one row per subject" in ignored


def test_raw_directory_documents_that_it_is_read_only(tmp_path):
    ProjectLayout.at(tmp_path).create()
    note = (tmp_path / "data" / "raw" / "README.md").read_text(encoding="utf-8")
    assert "Do not edit" in note
    assert "SHA-256" in note


def test_create_never_overwrites_an_existing_gitignore(tmp_path):
    existing = tmp_path / ".gitignore"
    existing.write_text("# mine\nbuild/\n", encoding="utf-8")
    ProjectLayout.at(tmp_path).create()
    assert existing.read_text(encoding="utf-8") == "# mine\nbuild/\n"


def test_create_never_overwrites_an_existing_raw_readme(tmp_path):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "README.md").write_text("# already here\n", encoding="utf-8")
    ProjectLayout.at(tmp_path).create()
    assert (raw / "README.md").read_text(encoding="utf-8") == "# already here\n"


def test_create_is_idempotent(tmp_path):
    first = ProjectLayout.at(tmp_path).create()
    second = ProjectLayout.at(tmp_path).create()
    assert first == second
    assert all(directory.is_dir() for directory in second.directories)


def test_gitignore_can_be_skipped(tmp_path):
    ProjectLayout.at(tmp_path).create(gitignore=False)
    assert not (tmp_path / ".gitignore").exists()
