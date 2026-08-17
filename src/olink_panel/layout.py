"""Where the files go, and which of them must never reach the repository.

An analysis project accumulates five kinds of file, and they have different rules:

``data/raw/``
    Vendor exports, exactly as received. Read-only: if a value needs correcting,
    the correction belongs in code that reads this directory, never in the file
    itself. A raw export edited in place cannot be re-derived from anything.

``data/interim/``
    Anything produced from raw and consumed by an analysis. Disposable by
    definition — if deleting it loses work, it was not interim.

``results/``
    Tables an analysis produced: contrasts, metrics, selection frequencies.

``figures/``
    Images, each beside the ``.caption.txt`` sidecar that
    :class:`olink_panel.plots.CaptionedFigure` writes for it.

``reports/``
    The documents a person reads.

Everything under ``data/`` is excluded from version control by
:meth:`ProjectLayout.create`. Results and figures are left tracked because they
are usually aggregate — but "usually" is doing real work in that sentence, so read
the note in the generated ``.gitignore`` before committing a table with one row
per subject.

Nothing else in this package requires this layout. It is a convention you can
adopt, ignore, or point at a directory tree you already have.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

GITIGNORE = """\
# Subject-level data never enters version control. Everything here can be
# re-derived from the vendor export, and the vendor export lives elsewhere.
data/

# Results and figures are tracked because they are usually aggregate. Before
# committing, check that nothing here carries one row per subject:
#   results/*prediction*  results/*score*  results/*_by_sample*
# are the usual offenders.

__pycache__/
*.pyc
.venv/
"""

RAW_README = """\
# data/raw

Vendor exports, exactly as received. **Do not edit anything in this directory.**

A correction belongs in the code that reads these files, where it is visible,
reviewable and reversible. A raw export edited in place cannot be re-derived, and
nothing downstream can tell you what changed.

Record for each file: where it came from, when it arrived, and its SHA-256.
"""


@dataclass(frozen=True)
class ProjectLayout:
    """The conventional directories, resolved against one project root."""

    root: Path

    @classmethod
    def at(cls, root: str | Path) -> ProjectLayout:
        return cls(root=Path(root).resolve())

    @property
    def raw(self) -> Path:
        """Vendor exports, read-only."""
        return self.root / "data" / "raw"

    @property
    def interim(self) -> Path:
        """Derived from raw, disposable."""
        return self.root / "data" / "interim"

    @property
    def results(self) -> Path:
        """Tables an analysis produced."""
        return self.root / "results"

    @property
    def figures(self) -> Path:
        """Images and their caption sidecars."""
        return self.root / "figures"

    @property
    def reports(self) -> Path:
        """Documents a person reads."""
        return self.root / "reports"

    @property
    def directories(self) -> tuple[Path, ...]:
        return (self.raw, self.interim, self.results, self.figures, self.reports)

    def create(self, *, gitignore: bool = True) -> ProjectLayout:
        """Make the directories, and exclude ``data/`` from version control.

        Existing directories are left alone and an existing ``.gitignore`` is never
        overwritten — this is a starting point, not something that reaches into a
        project you have already arranged.
        """
        for directory in self.directories:
            directory.mkdir(parents=True, exist_ok=True)

        raw_readme = self.raw / "README.md"
        if not raw_readme.exists():
            raw_readme.write_text(RAW_README, encoding="utf-8")

        target = self.root / ".gitignore"
        if gitignore and not target.exists():
            target.write_text(GITIGNORE, encoding="utf-8")
        return self
