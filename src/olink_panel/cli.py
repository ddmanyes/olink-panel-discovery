"""Command line entry point.

Two things worth having as one command: laying out a new analysis project, and
seeing the honest-versus-optimistic comparison run end to end on synthetic data.

Everything else is library work — the point of this package is composable pieces,
not a pipeline you drive from a terminal.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from olink_panel import synth
from olink_panel.layout import ProjectLayout
from olink_panel.validation import batch_only_control, optimism_gap


def run_init(root: Path) -> ProjectLayout:
    """Create the conventional directories. Nothing existing is overwritten."""
    layout = ProjectLayout.at(root).create()
    print(f"project root: {layout.root}")
    for directory in layout.directories:
        print(f"  {directory.relative_to(layout.root)}/")
    print("\ndata/ is excluded from version control by the generated .gitignore.")
    print("data/raw/ is read-only: corrections belong in code that reads it.")
    return layout


def run_demo(*, batch_effect: float, seed: int) -> None:
    """The whole argument of the package, on data with a known ground truth."""
    dataset = synth.make_dataset(batch_effect=batch_effect, seed=seed)
    print(f"synthetic dataset: n={dataset.n_samples}, assays={dataset.n_assays}")
    print(dataset.group_counts().to_string(), end="\n\n")

    gap = optimism_gap(dataset, positive="case", seed=seed)
    print(f"honest AUC (nested CV)    {gap['honest_auc']:.3f}")
    print(f"optimistic AUC (leaked)   {gap['optimistic_auc']:.3f}")
    print(f"optimism gap              {gap['optimism_gap']:+.3f}\n")

    control = batch_only_control(dataset, seed=seed)
    print(f"negative control, predicting batch: AUC {control.auc:.3f}")
    if control.auc > gap["honest_auc"]:
        print("  batch is more predictable than the outcome — treat any finding as technical")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="olink-panel", description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    initialise = subcommands.add_parser(
        "init", help="create the conventional project directories"
    )
    initialise.add_argument("root", type=Path, nargs="?", default=Path("."))

    demo = subcommands.add_parser("demo", help="run on synthetic data")
    demo.add_argument(
        "--batch-effect",
        type=float,
        default=0.0,
        help="synthetic additive batch shift, to rehearse the failure mode",
    )
    demo.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "init":
        run_init(args.root)
    else:
        run_demo(batch_effect=args.batch_effect, seed=args.seed)


if __name__ == "__main__":
    main()
