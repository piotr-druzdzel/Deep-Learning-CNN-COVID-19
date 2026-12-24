"""Command line: ``covid-cxr download | prepare | run | summarise | figures | report``."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

DATA = Path("data")
RESULTS = Path("results")
MODELS = Path("models")
EXPERIMENTS = ("shortcut", "multisource", "samehospital")


def _download(_: argparse.Namespace) -> None:
    from covid_cxr import nih, sources

    for source in sources.SOURCES.values():
        print(f"{source.key}: {source.title}")
        sources.fetch(source, DATA / "raw")
    print("nih: fetching the sampled images out of the remote zips")
    fetched = nih.download_sample(DATA / "raw" / "nih" / "images")
    print(f"nih: {fetched} images fetched, {len(nih.sample_names())} in the sample")


def _prepare(_: argparse.Namespace) -> None:
    from covid_cxr import manifest

    table = manifest.build(DATA / "raw", DATA / "processed")
    counts = table.groupby(["source", "label"]).size().unstack(fill_value=0)
    print(counts.to_string())
    print(f"{len(table)} images, {table['duplicate_of'].notna().sum()} of them copies of another")


def _run(arguments: argparse.Namespace) -> None:
    from covid_cxr import experiments, train

    device = train.pick_device()
    data = experiments.Data.load(DATA / "processed")
    chosen = EXPERIMENTS if arguments.experiment == "all" else (arguments.experiment,)
    print(f"device: {device}")
    for name in chosen:
        started = time.perf_counter()
        if name == "shortcut":
            experiments.shortcut(data, RESULTS, device)
        elif name == "multisource":
            experiments.multisource(data, RESULTS, MODELS, device)
        elif name == "samehospital":
            folds = DATA / "raw" / "covidgr" / "CrossValidations.zip"
            experiments.samehospital(data, RESULTS, MODELS, device, folds)
        print(f"{name}: done in {(time.perf_counter() - started) / 60:.1f} min")


def _summarise(_: argparse.Namespace) -> None:
    from covid_cxr import experiments

    data = experiments.Data.load(DATA / "processed")
    folds = DATA / "raw" / "covidgr" / "CrossValidations.zip"
    experiments.summarise_samehospital(data, RESULTS, folds)
    print("results/samehospital.json rewritten from results/predictions/samehospital.csv")


def _figures(_: argparse.Namespace) -> None:
    from covid_cxr import figures

    for path in figures.draw_all(RESULTS, Path("images"), DATA / "processed", MODELS):
        print(f"  {path}")


def _report(arguments: argparse.Namespace) -> None:
    from covid_cxr import report

    changed = report.update_readme(Path("README.md"), RESULTS, check=arguments.check)
    if arguments.check and changed:
        raise SystemExit("README.md does not match results/. Run `covid-cxr report`.")
    print("README.md is up to date" if not changed else "README.md updated")


def main() -> None:
    parser = argparse.ArgumentParser(prog="covid-cxr", description=__doc__)
    commands = parser.add_subparsers(required=True)
    commands.add_parser(
        "download", help="fetch and verify the seven datasets (about 4 GB)"
    ).set_defaults(run=_download)
    commands.add_parser("prepare", help="decode every image once into data/processed").set_defaults(
        run=_prepare
    )
    run = commands.add_parser("run", help="run one experiment, or all three")
    run.add_argument("experiment", choices=(*EXPERIMENTS, "all"))
    run.set_defaults(run=_run)
    commands.add_parser(
        "summarise", help="recompute the Granada summary from its saved predictions"
    ).set_defaults(run=_summarise)
    commands.add_parser("figures", help="draw the figures of the README").set_defaults(run=_figures)
    report = commands.add_parser("report", help="write the numbers of results/ into the README")
    report.add_argument("--check", action="store_true", help="fail if the README is out of date")
    report.set_defaults(run=_report)
    arguments = parser.parse_args()
    arguments.run(arguments)


if __name__ == "__main__":
    main()
