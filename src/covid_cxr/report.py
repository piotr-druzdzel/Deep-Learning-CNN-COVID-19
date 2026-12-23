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
    "| Trained on | What the model sees | Tested on | Accuracy | COVID-19 found | Others cleared | AUC |\n"
    "|:---|:---|:---|---:|---:|---:|---:|"
)
WHOLE, NO_LUNGS, NO_BORDER = "Whole X-ray", "**Lungs blacked out**", "Border blacked out"
NO_IMAGE = "No image: six numbers about the file"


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
    legacy = _read(results, "legacy")
    shortcut = _read(results, "shortcut")
    multisource = _read(results, "multisource")
    granada = _read(results, "samehospital")
    saved = "June 2020: the saved network"
    again = "2020 data, 2020 network, trained again"
    adults = "Five collections, no children, ResNet-18"
    inside = "Granada, ResNet-18, cross-validated"
    home = "Held-out patients of the same collections"
    rows = [
        _row(
            saved,
            WHOLE,
            "As in 2020: healthy children, adults with COVID-19",
            legacy["test_as_in_2020"],
        ),
        _row(
            saved,
            WHOLE,
            "Healthy adults (USA), adults with COVID-19",
            legacy["healthy_adults_vs_covid"],
        ),
        _row(saved, WHOLE, "Granada", legacy["same_hospital"]),
        _row(again, WHOLE, home, _means(shortcut["views"]["full"]["test"])),
        _row(again, NO_LUNGS, home, _means(shortcut["views"]["frame"]["test"])),
        _row(again, NO_BORDER, home, _means(shortcut["views"]["centre"]["test"])),
        _row(again, NO_IMAGE, home, shortcut["pixel_statistics_only"]),
        _row(again, WHOLE, "Granada", _means(shortcut["views"]["full"]["granada"])),
        _row(adults, WHOLE, home, _means(multisource["views"]["full"]["test"])),
        _row(adults, NO_LUNGS, home, _means(multisource["views"]["frame"]["test"])),
        _row(adults, NO_IMAGE, home, multisource["pixel_statistics_only"]),
        _row(adults, WHOLE, "Granada", _means(multisource["views"]["full"]["granada"])),
        _row(adults, NO_BORDER, "Granada", _means(multisource["views"]["centre"]["granada"])),
        _row(
            inside, WHOLE, "Granada, held-out patients", _cross_validated(granada["views"]["full"])
        ),
        _row(
            inside,
            NO_LUNGS,
            "Granada, held-out patients",
            _cross_validated(granada["views"]["frame"]),
        ),
        _row(
            inside,
            NO_BORDER,
            "Granada, held-out patients",
            _cross_validated(granada["views"]["centre"]),
        ),
        _row(inside, NO_IMAGE, "Granada, held-out patients", granada["pixel_statistics_only"]),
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
