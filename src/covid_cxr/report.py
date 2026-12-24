"""The results table of the README, generated from ``results/`` so that it cannot drift.

``covid-cxr report`` rewrites the text between the two markers in the README.
``covid-cxr report --check`` fails if that text is not what the results say; CI runs it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

START = "<!-- results:start -->"
END = "<!-- results:end -->"
HEADER = (
    "| Trained on | Model, and what it sees | Tested on | Accuracy | COVID-19 found | Others cleared | AUC |\n"
    "|:---|:---|:---|---:|---:|---:|---:|"
)
WHOLE, NO_LUNGS, NO_BORDER = "whole X-ray", "**lungs blacked out**", "border blacked out"
HEADER_ONLY = "No network: four numbers from the file header"
HEADER_AND_BRIGHTNESS = "No network: the same, plus brightness and contrast"


def _read(results: Path, name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((results / f"{name}.json").read_text(encoding="utf-8"))
    return data


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _auc(value: float) -> str:
    """Two decimals, and a third close to the top, so that 0.997 is not shown as a perfect 1.00."""
    return f"{value:.3f}" if value > 0.99 else f"{value:.2f}"


def _row(trained: str, sees: str, tested: str, numbers: dict[str, float]) -> str:
    cells = [
        trained,
        sees,
        tested,
        _percent(numbers["accuracy"]),
        _percent(numbers["sensitivity"]),
        _percent(numbers["specificity"]),
        _auc(numbers["auc"]),
    ]
    return "| " + " | ".join(cells) + " |"


def _means(block: dict[str, Any]) -> dict[str, float]:
    return {key: block[key]["mean"] for key in ("accuracy", "sensitivity", "specificity", "auc")}


def _cross_validated(block: dict[str, Any]) -> dict[str, float]:
    return {
        "accuracy": block["accuracy_mean"],
        "sensitivity": block["sensitivity_mean"],
        "specificity": block["specificity_mean"],
        "auc": block["auc_mean"],
    }


def results_table(results: Path) -> str:
    """The Markdown table of every headline number, in the order the README tells the story."""
    shortcut = _read(results, "shortcut")
    multisource = _read(results, "multisource")
    granada = _read(results, "samehospital")
    classic = "Children against COVID-19 (the classic setup)"
    five, inside = "Five collections, no children", "Granada, cross-validated"
    home, held_out = "Held-out patients of the same collections", "Granada, held-out X-rays"
    small, resnet = "Small CNN, ", "ResNet-18, "

    def without_network(trained: str, tested: str, block: dict[str, Any]) -> list[str]:
        return [
            _row(trained, HEADER_ONLY, tested, block["file_header"]),
            _row(trained, HEADER_AND_BRIGHTNESS, tested, block["file_header_and_brightness"]),
        ]

    rows = [
        _row(classic, small + WHOLE, home, _means(shortcut["views"]["full"]["test"])),
        _row(classic, small + NO_LUNGS, home, _means(shortcut["views"]["frame"]["test"])),
        _row(classic, small + NO_BORDER, home, _means(shortcut["views"]["centre"]["test"])),
        *without_network(classic, home, shortcut["without_network"]),
        _row(classic, small + WHOLE, "Granada", _means(shortcut["views"]["full"]["granada"])),
        _row(five, resnet + WHOLE, home, _means(multisource["views"]["full"]["test"])),
        _row(five, resnet + NO_LUNGS, home, _means(multisource["views"]["frame"]["test"])),
        *without_network(five, home, multisource["without_network"]),
        _row(five, resnet + WHOLE, "Granada", _means(multisource["views"]["full"]["granada"])),
        _row(
            five, resnet + NO_BORDER, "Granada", _means(multisource["views"]["centre"]["granada"])
        ),
        _row(inside, resnet + WHOLE, held_out, _cross_validated(granada["views"]["full"])),
        _row(inside, resnet + NO_LUNGS, held_out, _cross_validated(granada["views"]["frame"])),
        _row(inside, resnet + NO_BORDER, held_out, _cross_validated(granada["views"]["centre"])),
        *without_network(inside, held_out, granada["without_network"]),
    ]
    return "\n".join([HEADER, *rows])


def update_readme(readme: Path, results: Path, *, check: bool = False) -> bool:
    """Put the table between the markers. Returns whether the README differed from the results."""
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"{readme} has no {START} ... {END} block")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    updated = f"{before}{START}\n{results_table(results)}\n{END}{after}"
    if updated == text:
        return False
    if not check:
        readme.write_text(updated, encoding="utf-8")
    return True
