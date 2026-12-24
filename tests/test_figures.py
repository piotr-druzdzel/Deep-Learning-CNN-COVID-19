from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from covid_cxr import figures

ROOT = Path(__file__).parents[1]


def test_an_example_is_the_middle_image_of_its_group_by_file_name() -> None:
    table = pd.DataFrame(
        {
            "source": ["nih"] * 5 + ["cohen"],
            "label": ["normal"] * 4 + ["other", "covid"],
            "name": ["d.png", "b.png", "a.png", "c.png", "e.png", "x.jpg"],
            "view": ["PA", "PA", "AP", "PA", "PA", "PA"],
        },
        index=[10, 11, 12, 13, 14, 15],
    )

    assert figures._example(table, "nih", "normal") == 13  # a, b, [c], d
    assert figures._example(table, "nih", "normal", position=0.0) == 12
    assert figures._example(table, "nih", "normal", view="PA") == 13  # b, [c], d
    assert figures._example(table, "cohen", "covid") == 15


def test_the_charts_are_drawn_from_the_results_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)  # as the command line runs it

    paths = figures.draw_all(
        ROOT / "results", tmp_path, tmp_path / "no-data", tmp_path / "no-models"
    )

    assert [path.name for path in paths] == [
        "lungs-hidden.png",
        "more-data.png",
        "same-hospital.png",
    ]
    assert all(path.stat().st_size > 20_000 for path in paths)
