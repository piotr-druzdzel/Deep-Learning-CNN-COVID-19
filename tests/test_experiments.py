from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from covid_cxr import experiments, manifest


@pytest.fixture
def data(raw: Path, tmp_path: Path) -> experiments.Data:
    out = tmp_path / "processed"
    manifest.build(raw, out, workers=2, log=False)
    return experiments.Data.load(out)


def test_everybody_is_assigned_to_a_population() -> None:
    frame = pd.DataFrame(
        {
            "source": [
                "kermany",
                "kermany",
                "nih",
                "nih",
                "covidgr",
                "covidgr",
                "cohen",
                "cohen",
                "hannover",
                "figure1",
            ],
            "label": [
                "normal",
                "pneumonia",
                "normal",
                "other",
                "normal",
                "covid",
                "pneumonia",
                "covid",
                "covid",
                "covid",
            ],
        }
    )

    keys = experiments.population(frame)

    assert keys[:9].tolist() == [
        "children_healthy", "children_pneumonia", "adults_healthy_usa", "adults_findings_usa",
        "adults_negative_granada", "adults_covid_granada", "adults_other_pneumonia",
        "adults_covid_world", "adults_covid_hannover",
    ]  # fmt: skip
    assert pd.isna(keys[9])  # the small Figure 1 collection is in no chart


def test_copies_are_left_out_and_rows_match_the_pixel_arrays(data: experiments.Data) -> None:
    unique = data.unique

    assert len(unique) == len(data.manifest) - 1
    assert "hannover/0a7faa2a.png" not in set(unique["image"])
    rows = unique[unique["source"] == "covidgr"]
    assert data.pixels(rows).shape == (3, 256, 256)
    assert data.pixels(rows)[0].mean() == pytest.approx(rows["mean"].iloc[0])
    assert data.large.shape == (3, 512, 512)


def test_results_are_written_as_plain_rounded_json(tmp_path: Path) -> None:
    payload = {
        "share": np.float64(1 / 3),
        "n": np.int64(7),
        "ok": np.bool_(True),
        "nested": [{"x": 0.1234567}],
    }

    experiments.write_result(tmp_path, "demo", payload)

    saved = json.loads((tmp_path / "demo.json").read_text())
    assert saved == {"share": 0.333333, "n": 7, "ok": True, "nested": [{"x": 0.123457}]}


def test_the_2020_network_is_asked_about_every_unseen_image(
    data: experiments.Data, tmp_path: Path
) -> None:
    lines: list[str] = []

    payload = experiments.legacy(data, tmp_path, torch.device("cpu"), log=lines.append)

    groups = payload["called_covid"]
    # The training folder of the children's collection is what the 2020 model was trained on.
    assert groups["children_healthy"]["n"] == 1
    assert groups["adults_negative_granada"]["n"] == 1
    assert groups["adults_covid_granada"]["n"] == 2
    assert payload["covid_added_after_training"]["n"] == 1  # cohen/b.png
    assert payload["by_severity_granada"]["MILD"]["n"] == 1
    assert payload["by_severity_granada"]["MODERATE"] == {
        "n": 0,
        "called_covid": 0,
        "share": None,
        "ci": None,
    }
    assert len(lines) == 2
    predictions = pd.read_csv(tmp_path / "predictions" / "legacy.csv")
    assert predictions["score"].between(0, 1).all()
    assert "kermany/IM-0001-0001.jpeg" not in set(predictions["image"])
    assert json.loads((tmp_path / "legacy.json").read_text())["weights"].endswith(".h5")


def test_cross_validation_is_summarised_per_run_and_per_severity() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for repetition in (1, 2):
        for index in range(40):
            positive = index < 20
            severity = ("SEVERE" if index < 10 else "MILD") if positive else None
            found = 0.9 if severity == "SEVERE" else (0.4 if positive else 0.2)
            rows.append(
                {
                    "repetition": repetition,
                    "partition": index % 2,
                    "truth": int(positive),
                    "severity": severity,
                    "score": float(rng.random() < found),
                }
            )
    table = pd.DataFrame(rows)

    summary = experiments.cross_validation_summary(table)

    assert summary["runs"] == 4  # two repetitions of two folds
    assert summary["found"]["patients"] == 20  # counted once, not once per repetition
    assert summary["cleared"]["patients"] == 20
    severe, mild = summary["found_by_severity"]["SEVERE"], summary["found_by_severity"]["MILD"]
    assert severe["patients"] == 10
    assert severe["share"] > mild["share"]
    assert severe["ci"][0] <= severe["share"] <= severe["ci"][1]
    assert set(summary["found_by_severity"]) == {
        "SEVERE",
        "MILD",
    }  # levels without patients are left out
    truth, right = table["truth"] == 1, (table["score"] >= 0.5) == (table["truth"] == 1)
    assert summary["found"]["share"] == pytest.approx(right[truth].mean())
    assert summary["accuracy_mean"] == pytest.approx(right.mean(), abs=0.02)


def test_file_statistics_are_cross_validated_on_the_published_folds() -> None:
    rng = np.random.default_rng(0)
    names = [f"image{index}" for index in range(60)]
    covid = np.arange(60) % 2 == 1
    granada = pd.DataFrame(
        {
            "label": np.where(covid, "covid", "normal"),
            "width": np.where(covid, 2000, 3000) + rng.integers(-50, 50, 60),
            "height": 2500,
            "mean": 120.0,
            "std": 50.0,
            "colour": False,
        },
        index=names,
    )
    folds = pd.DataFrame(
        {
            "Name": names * 3,
            "Partition": np.repeat(["partition0", "partition1", "partition2"], 60),
            "Set": [
                ("test" if index % 3 == fold else "train")
                for fold in range(3)
                for index in range(60)
            ],
        }
    )

    result = experiments._statistics_cross_validated(granada, folds)

    assert result["n"] == 60  # every image is tested exactly once
    assert result["auc"] > 0.99


def test_the_statistics_baseline_separates_classes_that_differ_in_size_only() -> None:
    rng = np.random.default_rng(0)

    def rows(count: int) -> pd.DataFrame:
        covid = np.arange(count) % 2 == 1
        return pd.DataFrame(
            {
                "label": np.where(covid, "covid", "normal"),
                "width": np.where(covid, 1000, 1800) + rng.integers(-50, 50, count),
                "height": 1000 + rng.integers(-50, 50, count),
                "mean": rng.normal(120, 5, count),
                "std": rng.normal(50, 5, count),
                "colour": False,
            }
        )

    result = experiments._statistics_baseline(rows(200), rows(100))

    assert result["auc"] > 0.99
