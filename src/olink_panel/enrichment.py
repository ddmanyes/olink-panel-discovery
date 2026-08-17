"""GO and pathway enrichment, with the background handled correctly.

Two distinct questions, routinely conflated:

* over-representation (:func:`go_ora`) asks whether a hit list is unusually full of
  a gene set. It needs a defensible background — every assay on the panel, not the
  whole genome.
* GSEA (:func:`gsea_prerank`) asks whether a set sits high in a ranking of all
  assays, so it needs no cutoff at all. On a few hundred assays it is usually the
  better question.

The mistake that quietly inflates both: leaving gene sets at their genome-wide
size. If a GO term has 200 genes and 6 of them are on your panel, the term as
tested has 6 members, not 200. :func:`restrict_to_background` trims every set to
what was actually measured and drops the ones left too small to test — and both
entry points do it for you, because forgetting is the default outcome.

``gene_sets`` may be a mapping of set name to gene list, which needs no network,
or a tuple of Enrichr library names, which fetches them. Tests and examples use
the former.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

DEFAULT_LIBRARIES = ("GO_Biological_Process_2023", "KEGG_2021_Human")

GeneSets = Mapping[str, Sequence[str]] | Sequence[str]


def _require_gseapy():
    try:
        import gseapy
    except ImportError as error:  # pragma: no cover - environment dependent
        raise ImportError(
            "enrichment needs the optional extra: "
            "pip install 'olink-panel-discovery[enrichment]'"
        ) from error
    return gseapy


def restrict_to_background(
    gene_sets: Mapping[str, Sequence[str]],
    background: Sequence[str],
    *,
    min_size: int = 3,
) -> dict[str, list[str]]:
    """Trim every gene set to the measured background, dropping those left too small.

    A targeted panel is not a random draw from the genome, so a term's genome-wide
    membership is the wrong denominator. After trimming, a term with two surviving
    members cannot produce a meaningful p-value however extreme the overlap looks,
    which is what ``min_size`` removes.
    """
    measurable = set(background)
    trimmed = {
        name: sorted(measurable.intersection(genes)) for name, genes in gene_sets.items()
    }
    return {name: genes for name, genes in trimmed.items() if len(genes) >= min_size}


def go_ora(
    hits: Sequence[str],
    background: Sequence[str],
    *,
    gene_sets: GeneSets = DEFAULT_LIBRARIES,
    min_size: int = 3,
) -> pd.DataFrame:
    """Over-representation of ``hits`` against ``background``.

    ``background`` must be every assay that could have been a hit. Passing a
    genome-wide background for a targeted panel is the most common way to
    manufacture significant terms, so hits outside the background are rejected
    rather than silently ignored.
    """
    if not hits:
        return pd.DataFrame()
    missing = set(hits) - set(background)
    if missing:
        raise ValueError(f"hits absent from background: {sorted(missing)[:5]}")

    gseapy = _require_gseapy()
    if isinstance(gene_sets, Mapping):
        gene_sets = restrict_to_background(gene_sets, background, min_size=min_size)
        if not gene_sets:
            return pd.DataFrame()

    result = gseapy.enrich(
        gene_list=list(hits),
        gene_sets=dict(gene_sets) if isinstance(gene_sets, Mapping) else list(gene_sets),
        background=list(background),
    )
    return result.results


def gsea_prerank(
    ranking: pd.Series,
    *,
    gene_sets: GeneSets = DEFAULT_LIBRARIES,
    min_size: int = 3,
    max_size: int = 500,
    permutations: int = 1000,
    seed: int = 0,
    threads: int = 1,
) -> pd.DataFrame:
    """GSEA over a ranked assay list; no cutoff required.

    Rank by a signed statistic that carries direction — a signed effect size, or
    ``-log10(p) * sign(effect)`` via :func:`ranking_from_contrast`. Ranking by an
    unsigned p-value throws away the direction GSEA depends on.

    ``threads`` defaults to 1 so a given seed reproduces a given result.
    """
    gseapy = _require_gseapy()
    ranked = ranking.dropna().sort_values(ascending=False)
    if ranked.empty:
        return pd.DataFrame()

    if isinstance(gene_sets, Mapping):
        gene_sets = restrict_to_background(gene_sets, list(ranked.index), min_size=min_size)
        if not gene_sets:
            return pd.DataFrame()

    result = gseapy.prerank(
        rnk=ranked.rename_axis("gene").reset_index(name="score"),
        gene_sets=dict(gene_sets) if isinstance(gene_sets, Mapping) else list(gene_sets),
        min_size=min_size,
        max_size=max_size,
        permutation_num=permutations,
        seed=seed,
        threads=threads,
        no_plot=True,
    )
    return result.res2d


def ranking_from_contrast(contrast: pd.DataFrame) -> pd.Series:
    """Signed ranking statistic from a :mod:`olink_panel.differential` table.

    ``-log10(p) * sign(effect)``: assays the case group raises sort to the top,
    those it lowers to the bottom, and the magnitude reflects the strength of the
    evidence rather than the effect size alone.
    """
    effect = "effect" if "effect" in contrast.columns else "beta"
    # A p-value of exactly 0 is a floating-point floor, not infinite evidence; it
    # becomes inf here and is dropped below, so the warning carries no information.
    with np.errstate(divide="ignore"):
        signed = -np.log10(contrast["p_value"]) * np.sign(contrast[effect])
    return signed.replace([np.inf, -np.inf], np.nan).dropna()
