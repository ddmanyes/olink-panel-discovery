"""Report figures that carry their own caption.

A figure is read faster than the text around it, quoted more often, and outlives
the report it shipped in. Once it is a PNG in someone's slide deck, the sample
size, the multiple-testing rule and the evidence level are gone — and those three
decide whether the picture means anything.

So every function here returns a :class:`CaptionedFigure`, and ``save()`` writes
the caption beside the image as a sidecar file. Separating the two then takes a
deliberate act rather than a moment of inattention.

Grayscale is treated as a requirement rather than a courtesy: significance is
encoded by marker shape and fill as well as by colour. The heatmap is the honest
exception — there, colour *is* the value — so it uses a perceptually ordered
diverging map centred at zero and always shows its colourbar with units.

Needs the optional viz extra: ``pip install 'olink-panel-discovery[viz]'``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # pragma: no cover - typing only
    from matplotlib.figure import Figure

from olink_panel.contracts import NPXDataset
from olink_panel.validation import NestedCVResult

INK = "#1a365d"
MUTED = "#a0aec0"
FAINT = "#c9ccd1"
RULE = "#94a3b8"


def _require_matplotlib():
    try:
        import matplotlib
    except ImportError as error:  # pragma: no cover - environment dependent
        raise ImportError(
            "plotting needs the optional viz extra: "
            "pip install 'olink-panel-discovery[viz]'"
        ) from error
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    return plt


@dataclass(frozen=True)
class CaptionedFigure:
    """A figure and the sentence that makes it interpretable."""

    figure: Figure
    caption: str

    def save(self, path: str | Path, *, dpi: int = 300) -> tuple[Path, Path]:
        """Write the image and its caption sidecar. Returns both paths."""
        image = Path(path)
        image.parent.mkdir(parents=True, exist_ok=True)
        self.figure.savefig(image, dpi=dpi, bbox_inches="tight")
        sidecar = image.with_suffix(image.suffix + ".caption.txt")
        sidecar.write_text(self.caption + "\n", encoding="utf-8")
        return image, sidecar


def volcano(
    contrast: pd.DataFrame,
    *,
    alpha: float = 0.05,
    label_top: int = 10,
    title: str | None = None,
) -> CaptionedFigure:
    """Effect size against significance, from a ``differential`` contrast table.

    Assays passing the FDR threshold are filled circles; those significant only on
    the raw p-value are open squares. The distinction is deliberate — reading a
    volcano plot as though everything above the line were an FDR hit is the most
    common way these figures overstate.
    """
    plt = _require_matplotlib()
    effect_column = "effect" if "effect" in contrast.columns else "beta"
    frame = contrast.dropna(subset=[effect_column, "p_value"]).copy()
    frame["neg_log10_p"] = -np.log10(frame["p_value"])

    passes_fdr = frame["q_value"] < alpha
    raw_only = (frame["p_value"] < alpha) & ~passes_fdr
    neither = ~passes_fdr & ~raw_only

    figure, axes = plt.subplots(figsize=(7, 5.5))
    axes.scatter(frame.loc[neither, effect_column], frame.loc[neither, "neg_log10_p"],
                 s=14, c=FAINT, marker="o", linewidths=0, label="not significant")
    axes.scatter(frame.loc[raw_only, effect_column], frame.loc[raw_only, "neg_log10_p"],
                 s=34, facecolors="none", edgecolors="#4a5568", marker="s",
                 linewidths=1.1, label=f"raw p < {alpha} only")
    axes.scatter(frame.loc[passes_fdr, effect_column], frame.loc[passes_fdr, "neg_log10_p"],
                 s=44, c=INK, marker="o", linewidths=0, label=f"BH q < {alpha}")

    for assay, row in frame.nsmallest(label_top, "p_value").iterrows():
        axes.annotate(str(assay), (row[effect_column], row["neg_log10_p"]),
                      fontsize=7, xytext=(4, 3), textcoords="offset points")

    axes.axvline(0.0, color=RULE, linewidth=0.8, zorder=0)
    axes.set_xlabel(
        "Rank-biserial effect" if effect_column == "effect" else "Beta (covariate-adjusted)"
    )
    axes.set_ylabel("-log10 raw p-value")
    axes.set_title(title or "Differential abundance")
    axes.legend(frameon=False, fontsize=8, loc="upper left")
    axes.spines[["top", "right"]].set_visible(False)

    statistic = (
        "rank-biserial effect (Mann-Whitney)" if effect_column == "effect"
        else "covariate-adjusted beta (OLS)"
    )
    caption = (
        f"Differential abundance across {len(frame)} assays. x: {statistic}; "
        f"y: -log10 of the raw p-value. Filled circles pass Benjamini-Hochberg "
        f"q < {alpha} ({int(passes_fdr.sum())} assays); open squares reach raw "
        f"p < {alpha} but not FDR ({int(raw_only.sum())} assays). Axes are "
        f"untruncated. Exploratory unless the text states a higher evidence level."
    )
    return CaptionedFigure(figure=figure, caption=caption)


def group_boxplot(
    dataset: NPXDataset,
    assays: list[str],
    *,
    groups: list[str] | None = None,
    title: str | None = None,
) -> CaptionedFigure:
    """NPX by group for named assays, with every observation drawn.

    Boxes summarise; the overlaid points are what let a reader see that a
    'separation' rests on four samples. At these sample sizes the points are not
    decoration.
    """
    plt = _require_matplotlib()
    missing = [assay for assay in assays if assay not in dataset.matrix.columns]
    if missing:
        raise KeyError(f"assays absent from the matrix: {missing}")

    order = groups or sorted(dataset.metadata["group"].unique())
    rng = np.random.default_rng(0)
    figure, axes_row = plt.subplots(
        1, len(assays), figsize=(2.5 * len(assays) + 1.0, 4.4), squeeze=False, sharey=False
    )

    # Per assay, not shared: missingness differs between assays, and a caption that
    # quotes one assay's n for all of them is exactly the overstatement to avoid.
    counts: dict[str, dict[str, int]] = {}
    for axes, assay in zip(axes_row[0], assays):
        series = [
            dataset.matrix.loc[dataset.metadata["group"] == group, assay].dropna()
            for group in order
        ]
        counts[str(assay)] = {group: len(values) for group, values in zip(order, series)}
        axes.boxplot(series, tick_labels=order, showfliers=False, widths=0.55,
                     medianprops={"color": INK, "linewidth": 1.6})
        for position, values in enumerate(series, start=1):
            jitter = rng.uniform(-0.13, 0.13, size=len(values))
            axes.scatter(position + jitter, values, s=16, facecolors="none",
                         edgecolors=INK, linewidths=0.8, alpha=0.75, zorder=3)
        axes.set_title(str(assay), fontsize=10)
        axes.set_ylabel("NPX")
        axes.spines[["top", "right"]].set_visible(False)

    if title:
        figure.suptitle(title)
    figure.tight_layout()

    per_assay = "; ".join(
        f"{assay}: " + ", ".join(f"{group} n={counts[assay][group]}" for group in order)
        for assay in counts
    )
    caption = (
        f"NPX by group for {len(assays)} assay(s). Non-missing observations plotted — "
        f"{per_assay}. Counts are given per assay because missingness differs between "
        f"them. Each panel has its own y-axis, scaled to that assay — panel heights "
        f"are not comparable between assays. "
        f"Boxes show median and interquartile range; whiskers extend to 1.5 x IQR "
        f"and every observation is overlaid, so the n behind each box is visible. "
        f"Outliers are not drawn separately because all points are shown. "
        f"No significance is asserted by this figure."
    )
    return CaptionedFigure(figure=figure, caption=caption)


def heatmap(
    dataset: NPXDataset,
    assays: list[str],
    *,
    standardize: bool = True,
    title: str | None = None,
) -> CaptionedFigure:
    """Assays by sample, ordered by group.

    The one figure where colour carries the value rather than merely labelling it,
    so it uses a diverging map centred at zero and always shows the colourbar with
    its units. Samples are ordered by group and never clustered silently — a
    dendrogram that reorders samples can manufacture the block structure a reader
    then interprets as biology.
    """
    plt = _require_matplotlib()
    missing = [assay for assay in assays if assay not in dataset.matrix.columns]
    if missing:
        raise KeyError(f"assays absent from the matrix: {missing}")

    order = dataset.metadata.sort_values("group").index
    values = dataset.matrix.loc[order, assays].T
    if standardize:
        values = values.sub(values.mean(axis=1), axis=0).div(values.std(axis=1) + 1e-9, axis=0)
    limit = float(np.nanmax(np.abs(values.to_numpy()))) or 1.0

    figure, axes = plt.subplots(figsize=(0.09 * len(order) + 3.4, 0.32 * len(assays) + 2.4))
    image = axes.imshow(values.to_numpy(), aspect="auto", cmap="RdBu_r",
                        vmin=-limit, vmax=limit, interpolation="nearest")
    axes.set_yticks(range(len(assays)), [str(assay) for assay in assays], fontsize=8)
    axes.set_xticks([])

    grouped = dataset.metadata.loc[order, "group"]
    boundary = 0
    for group, size in grouped.value_counts().reindex(grouped.unique()).items():
        axes.axvline(boundary - 0.5, color="black", linewidth=1.0)
        axes.text(boundary + size / 2, -0.9, f"{group}\nn={size}", ha="center", fontsize=8)
        boundary += size

    axes.set_title(title or "Assay abundance by sample", pad=26)
    figure.colorbar(image, ax=axes, shrink=0.72,
                    label="Row z-score" if standardize else "NPX")
    figure.tight_layout()

    units = "row-wise z-scores of NPX" if standardize else "raw NPX"
    caption = (
        f"{len(assays)} assays across n={len(order)} samples, shown as {units}. "
        f"Samples are ordered by group (vertical rules mark boundaries, group n "
        f"labelled above) and are not clustered, so any block structure reflects the "
        f"stated grouping rather than a reordering chosen by the figure. Diverging "
        f"colour map centred at zero, symmetric limits +/-{limit:.2f}. "
        f"Colour carries the value here; read it against the colourbar."
    )
    return CaptionedFigure(figure=figure, caption=caption)


def roc(result: NestedCVResult, *, title: str | None = None) -> CaptionedFigure:
    """Pooled out-of-fold ROC, drawn only from held-out predictions.

    Every point on this curve comes from a sample that took no part in choosing
    features, tuning hyperparameters or fitting the model that scored it.
    """
    plt = _require_matplotlib()
    from sklearn.metrics import roc_curve

    predictions = result.predictions
    fpr, tpr, _ = roc_curve(predictions["y_true"], predictions["y_score"])

    figure, axes = plt.subplots(figsize=(5.5, 5.5))
    axes.plot([0, 1], [0, 1], linestyle=":", color=RULE, linewidth=1.2, label="chance")
    axes.plot(fpr, tpr, color=INK, linewidth=2.0,
              label=f"pooled out-of-fold (AUC {result.auc:.3f})")
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.set_xlabel("False positive rate")
    axes.set_ylabel("True positive rate")
    axes.set_title(title or "Pooled out-of-fold ROC")
    axes.legend(frameon=False, fontsize=9, loc="lower right")
    axes.spines[["top", "right"]].set_visible(False)
    axes.set_aspect("equal")

    folds = ", ".join(f"{value:.3f}" for value in result.fold_aucs)
    caption = (
        f"Pooled out-of-fold ROC, n={result.n_samples} "
        f"({int(predictions['y_true'].sum())} positive), {result.n_assays} assays, "
        f"{len(result.fold_aucs)} outer folds. Pooled AUC {result.auc:.3f}; per-fold "
        f"AUCs [{folds}]. All imputation, scaling, feature selection and tuning "
        f"occurred inside the outer-training split. Internal validation — not "
        f"external validation."
    )
    return CaptionedFigure(figure=figure, caption=caption)


def calibration(
    result: NestedCVResult, *, bins: int = 5, title: str | None = None
) -> CaptionedFigure:
    """Predicted probability against observed frequency, out of fold.

    Discrimination and calibration are different claims. A model can rank well and
    still be badly calibrated, which matters the moment anyone acts on a threshold.
    Bin counts are annotated because a calibration point resting on three subjects
    should not be read like one resting on thirty.
    """
    plt = _require_matplotlib()
    from sklearn.calibration import calibration_curve

    predictions = result.predictions
    observed, predicted = calibration_curve(
        predictions["y_true"], predictions["y_score"], n_bins=bins, strategy="quantile"
    )
    edges = np.quantile(predictions["y_score"], np.linspace(0, 1, bins + 1))
    occupancy = np.histogram(predictions["y_score"], bins=edges)[0]

    figure, axes = plt.subplots(figsize=(5.5, 5.5))
    axes.plot([0, 1], [0, 1], linestyle=":", color=RULE, linewidth=1.2,
              label="perfect calibration")
    axes.plot(predicted, observed, marker="o", color=INK, linewidth=1.8,
              markersize=7, label="observed")
    for x, y, count in zip(predicted, observed, occupancy):
        axes.annotate(f"n={count}", (x, y), fontsize=7, xytext=(5, -10),
                      textcoords="offset points", color="#475569")

    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.set_xlabel("Mean predicted probability")
    axes.set_ylabel("Observed positive fraction")
    axes.set_title(title or "Calibration, out of fold")
    axes.legend(frameon=False, fontsize=9, loc="upper left")
    axes.spines[["top", "right"]].set_visible(False)
    axes.set_aspect("equal")

    caption = (
        f"Out-of-fold calibration over {bins} equal-frequency bins, n="
        f"{result.n_samples}. Points show the observed positive fraction against the "
        f"mean predicted probability within each bin; the annotation gives the number "
        f"of subjects behind each point ({', '.join(str(int(c)) for c in occupancy)}). "
        f"Scores come from the same nested cross-validation as the ROC "
        f"(pooled AUC {result.auc:.3f}) and are not refitted. Internal validation."
    )
    return CaptionedFigure(figure=figure, caption=caption)


def optimism(
    gap: dict[str, float],
    *,
    batch_control: float | None = None,
    title: str | None = None,
) -> CaptionedFigure:
    """This package's central claim, in one picture.

    The honest AUC beside the AUC a leaky pipeline would have reported and — when
    supplied — the AUC for predicting batch instead of the outcome. A batch bar
    reaching or exceeding the honest bar means the signal is technical.
    """
    plt = _require_matplotlib()

    labels = ["Honest\n(nested CV)", "Optimistic\n(selection leaked)"]
    values = [gap["honest_auc"], gap["optimistic_auc"]]
    colors = [INK, MUTED]
    hatches = ["", "//"]
    if batch_control is not None:
        labels.append("Negative control\n(predicting batch)")
        values.append(batch_control)
        colors.append("#ffffff")
        hatches.append("xx")

    figure, axes = plt.subplots(figsize=(1.9 * len(labels) + 1.6, 5))
    bars = axes.bar(labels, values, color=colors, edgecolor=INK, linewidth=1.2)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    for bar, value in zip(bars, values):
        axes.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}",
                  ha="center", fontsize=10)

    axes.axhline(0.5, color=RULE, linestyle=":", linewidth=1.2)
    axes.text(len(labels) - 0.45, 0.515, "chance", fontsize=8, color="#64748b")
    # Full range, always: a truncated y-axis is how a small gap is made to look big.
    axes.set_ylim(0, 1.05)
    axes.set_ylabel("ROC AUC")
    axes.set_title(title or "Honest versus optimistic performance")
    axes.spines[["top", "right"]].set_visible(False)

    caption = (
        f"ROC AUC under nested cross-validation ({gap['honest_auc']:.3f}) beside the "
        f"value obtained when feature selection sees every sample "
        f"({gap['optimistic_auc']:.3f}); optimism gap {gap['optimism_gap']:+.3f}. "
    )
    if batch_control is not None:
        verdict = (
            "exceeds the honest estimate, so the signal should be treated as technical "
            "until shown otherwise"
            if batch_control >= gap["honest_auc"]
            else "sits below the honest estimate"
        )
        caption += (
            f"The negative control, applying the same procedure to batch membership "
            f"rather than the outcome, reaches {batch_control:.3f} and {verdict}. "
        )
    caption += "The y-axis spans the full 0-1 range and is not truncated."
    return CaptionedFigure(figure=figure, caption=caption)


def selection_frequency(
    result: NestedCVResult, *, top: int = 20, title: str | None = None
) -> CaptionedFigure:
    """How often each assay was chosen across outer folds.

    This ranks hypotheses for the next study. It is not a panel, and the pooled AUC
    did not come from these assays as a fixed set — the caption says so, so the
    figure cannot be lifted out of context and read as one.
    """
    plt = _require_matplotlib()

    frequency = result.selection_frequency.head(top).sort_values()
    if frequency.empty:
        raise ValueError("no assay was selected in any fold; nothing to plot")

    figure, axes = plt.subplots(figsize=(6.5, 0.32 * len(frequency) + 1.8))
    axes.barh(frequency.index.astype(str), frequency.to_numpy(),
              color=INK, edgecolor=INK)
    axes.set_xlim(0, 1.0)
    axes.set_xlabel(f"Fraction of {len(result.fold_aucs)} outer folds selecting the assay")
    axes.set_title(title or "Feature selection stability")
    axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()

    caption = (
        f"Selection frequency across {len(result.fold_aucs)} outer folds for the "
        f"{len(frequency)} most frequently chosen of {result.n_assays} assays, "
        f"n={result.n_samples}. Frequency reflects stability under resampling, not "
        f"effect size or importance. This is not a locked panel: the pooled AUC of "
        f"{result.auc:.3f} came from refitting selection inside every fold, not from "
        f"these assays as a fixed feature set."
    )
    return CaptionedFigure(figure=figure, caption=caption)
