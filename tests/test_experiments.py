from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from covid_cxr import experiments, manifest


@pytest.fixture
def data(raw: Path, tmp_path: Path) -> experiments.Data:
    out = tmp_path / "processed"
    manifest.build(raw, out, workers=2, log=False)
    return experiments.Data.load(out)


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
    assert summary["found"]["n"] == 20  # counted once, not once per repetition
    assert summary["cleared"]["n"] == 20
    severe, mild = summary["found_by_severity"]["SEVERE"], summary["found_by_severity"]["MILD"]
    assert severe["n"] == 10
    assert severe["share"] > mild["share"]
    assert severe["ci"][0] <= severe["share"] <= severe["ci"][1]
    assert set(summary["found_by_severity"]) == {"SEVERE", "MILD"}  # only levels with patients
    # Told from the people without COVID-19 at any threshold: severe cases better than mild ones.
    assert summary["auc_by_severity"]["SEVERE"] > summary["auc_by_severity"]["MILD"] > 0.5
    truth, right = table["truth"] == 1, (table["score"] >= 0.5) == (table["truth"] == 1)
    assert summary["found"]["share"] == pytest.approx(right[truth].mean())
    assert summary["accuracy_mean"] == pytest.approx(right.mean(), abs=0.02)


def test_the_granada_result_file_is_derived_from_its_saved_predictions(
    data: experiments.Data, tmp_path: Path
) -> None:
    granada = data.manifest[data.manifest["source"] == "covidgr"]
    names, labels = granada["name"].tolist(), granada["label"].tolist()
    # Two folds, each testing one of the two positive X-rays, so that both classes are trained on.
    positives = [name for name, label in zip(names, labels, strict=True) if label == "covid"]
    folds = pd.DataFrame(
        {
            "Name": names * 2,
            "Set": [
                "test" if name == held_out else "train" for held_out in positives for name in names
            ],
            "Partition": [f"partition{fold}" for fold in range(2) for _ in names],
        }
    )
    archive = tmp_path / "folds.zip"
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("5fcv1.csv", folds.to_csv(index=False))
    predictions = pd.DataFrame(
        {
            "image": names * 2,
            "view": ["full"] * 3 + ["frame"] * 3,
            "repetition": 1,
            "partition": 0,
            "truth": [int(label == "covid") for label in labels] * 2,
            "severity": [None] * 6,
            "score": [0.9, 0.8, 0.1, 0.6, 0.4, 0.5]
            if labels[2] == "normal"
            else [0.1, 0.9, 0.8] * 2,
        }
    )
    experiments.write_predictions(tmp_path, "samehospital", predictions)

    payload = experiments.summarise_samehospital(data, tmp_path, archive)

    assert list(payload["views"]) == ["full", "frame"]
    assert payload["views"]["full"]["runs"] == 1
    assert payload["views"]["full"]["found"]["n"] == 2
    assert set(payload["without_network"]) == {"file_header", "file_header_and_brightness"}
    assert json.loads((tmp_path / "samehospital.json").read_text())["architecture"] == "resnet18"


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

    result = experiments.without_network_cross_validated(granada, folds)

    assert set(result) == {"file_header", "file_header_and_brightness"}
    assert result["file_header"]["n"] == 60  # every image is tested exactly once
    assert result["file_header"]["auc"] > 0.99


def test_without_a_network_size_alone_separates_classes_and_brightness_is_a_separate_question() -> (
    None
):
    rng = np.random.default_rng(0)

    def rows(count: int, *, by: str) -> pd.DataFrame:
        covid = np.arange(count) % 2 == 1
        return pd.DataFrame(
            {
                "label": np.where(covid, "covid", "normal"),
                "width": np.where(covid & (by == "size"), 1000, 1800)
                + rng.integers(-50, 50, count),
                "height": 1000 + rng.integers(-50, 50, count),
                "mean": np.where(covid & (by == "brightness"), 160, 120) + rng.normal(0, 5, count),
                "std": rng.normal(50, 5, count),
                "colour": False,
            }
        )

    by_size = experiments.without_network(rows(200, by="size"), rows(100, by="size"))
    by_brightness = experiments.without_network(
        rows(200, by="brightness"), rows(100, by="brightness")
    )

    assert by_size["file_header"]["auc"] > 0.99
    assert by_brightness["file_header"]["auc"] < 0.7  # the header knows nothing about brightness
    assert by_brightness["file_header_and_brightness"]["auc"] > 0.99
