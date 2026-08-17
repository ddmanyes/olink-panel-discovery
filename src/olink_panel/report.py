"""A Markdown report skeleton that will not let you omit the limitations.

This assembles sections, tables and figures into one document. It deliberately
does not write your prose: interpretation is the part a person has to do, and a
tool that generated it would only produce confident sentences nobody checked.

What it does enforce is structure. :meth:`Report.render` raises unless the report
declares an evidence level and states what it cannot claim. Those are the two
sections that get dropped under deadline, and they are the two that stop a
discovery document being read as a clinical one.

Figures are accepted by duck typing — anything with ``.caption`` and ``.save()``,
which :class:`olink_panel.plots.CaptionedFigure` satisfies. This module therefore
imports no plotting library and works without the viz extra installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd

EVIDENCE_LEVELS = {
    "exploratory": (
        "Exploratory. Hypothesis generation only; no performance claim here "
        "survives outside this cohort."
    ),
    "internal": (
        "Internal validation. Held-out estimation within a single cohort — not "
        "external validation, however clean the folds."
    ),
    "external": (
        "Locked external validation. A frozen model applied unchanged to "
        "independent subjects."
    ),
}


@runtime_checkable
class Captioned(Protocol):
    """Anything that can render itself to a path and explain what it shows."""

    caption: str

    def save(self, path: str | Path, *, dpi: int = ...) -> tuple[Path, Path]: ...


@dataclass
class Section:
    """One heading and whatever belongs under it."""

    heading: str
    level: int = 2
    body: str = ""
    blocks: list[tuple[str, object]] = field(default_factory=list)

    def add_table(self, frame: pd.DataFrame, *, note: str = "") -> Section:
        self.blocks.append(("table", (frame, note)))
        return self

    def add_figure(self, figure: Captioned, *, name: str) -> Section:
        if not hasattr(figure, "caption"):
            raise TypeError("a figure must carry a .caption; see plots.CaptionedFigure")
        self.blocks.append(("figure", (figure, name)))
        return self

    def add_text(self, text: str) -> Section:
        self.blocks.append(("text", text))
        return self


@dataclass
class Report:
    """A document that refuses to render without its limitations."""

    title: str
    evidence_level: str | None = None
    summary: str = ""
    sections: list[Section] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    missing_data: list[tuple[str, str]] = field(default_factory=list)

    def set_evidence_level(self, level: str) -> Report:
        if level not in EVIDENCE_LEVELS:
            raise ValueError(f"evidence level must be one of {sorted(EVIDENCE_LEVELS)}")
        self.evidence_level = level
        return self

    def add_section(self, heading: str, *, level: int = 2, body: str = "") -> Section:
        section = Section(heading=heading, level=level, body=body)
        self.sections.append(section)
        return section

    def cannot_claim(self, statement: str) -> Report:
        """Record something this report does not support. Required before render."""
        self.limitations.append(statement)
        return self

    def needs(self, item: str, reason: str) -> Report:
        """Record data the conclusions are waiting on."""
        self.missing_data.append((item, reason))
        return self

    def render(self, *, figure_dir: str | Path | None = None) -> str:
        """Markdown for the whole document. Figures are written if a directory is given."""
        if self.evidence_level is None:
            raise ValueError(
                "set_evidence_level() first: a report without one is read at whatever "
                "level its reader assumes"
            )
        if not self.limitations:
            raise ValueError(
                "add at least one cannot_claim(): the section dropped under deadline is "
                "the one that stops this being read as a clinical document"
            )

        lines = [
            f"# {self.title}",
            "",
            f"**Evidence level:** {EVIDENCE_LEVELS[self.evidence_level]}",
            "",
        ]
        if self.summary:
            lines += ["## Summary", "", self.summary, ""]

        for section in self.sections:
            lines += ["#" * section.level + f" {section.heading}", ""]
            if section.body:
                lines += [section.body, ""]
            lines += self._render_blocks(section, figure_dir)

        lines += ["## What this report cannot claim", ""]
        lines += [f"{index}. {text}" for index, text in enumerate(self.limitations, 1)]
        lines += [""]

        if self.missing_data:
            lines += [
                "## What is still missing",
                "",
                "| Item | Why it is needed |",
                "| --- | --- |",
            ]
            lines += [f"| {item} | {reason} |" for item, reason in self.missing_data]
            lines += [""]

        return "\n".join(lines)

    def _render_blocks(self, section: Section, figure_dir: str | Path | None) -> list[str]:
        lines: list[str] = []
        for kind, payload in section.blocks:
            if kind == "text":
                lines += [str(payload), ""]
            elif kind == "table":
                frame, note = payload
                lines += [frame.to_markdown(), ""]
                if note:
                    lines += [f"*{note}*", ""]
            elif kind == "figure":
                figure, name = payload
                if figure_dir is not None:
                    image, _ = figure.save(Path(figure_dir) / f"{name}.png")
                    lines += [f"![{name}]({image.as_posix()})", ""]
                else:
                    lines += [f"*[figure: {name} — not written; no figure_dir given]*", ""]
                # The caption travels into the document, not only into the sidecar
                # file next to the image.
                lines += [figure.caption, ""]
        return lines

    def save(self, path: str | Path, *, figure_dir: str | Path | None = None) -> Path:
        """Write the Markdown. Figures go to ``figure_dir``, defaulting beside it."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        target = Path(figure_dir) if figure_dir else destination.parent / "figures"
        destination.write_text(self.render(figure_dir=target), encoding="utf-8")
        return destination
