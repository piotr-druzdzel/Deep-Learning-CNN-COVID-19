from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from covid_cxr import manifest

RENAMED_IN_LISTS = next(iter(manifest.COVIDGR_RENAMED.values()))


@pytest.fixture
def built(raw: Path, tmp_path: Path) -> tuple[pd.DataFrame, Path]:
    out = tmp_path / "processed"
    return manifest.build(raw, out, workers=2, log=False), out


def cells(table: pd.DataFrame, key: str, columns: list[str]) -> list[object]:
    """The values of one row, found by its index label."""
    return [table.loc[key, column] for column in columns]


def labels(table: pd.DataFrame, source: str) -> dict[str, str]:
    rows = table[table["source"] == source]
    return dict(zip(rows["name"], rows["label"], strict=True))


def test_every_source_is_read_with_its_own_rules(built: tuple[pd.DataFrame, Path]) -> None:
    table, _ = built

    assert table.groupby("source").size().to_dict() == {
        "kermany": 6, "cohen": 6, "hannover": 2, "figure1": 3, "actualmed": 2, "nih": 3, "covidgr": 3,
    }  # fmt: skip
    assert labels(table, "cohen") == {
        "a.jpg": "covid",
        "b.png": "covid",
        "healthy.jpg": "normal",
        "strep.jpg": "pneumonia",
        "tb.jpg": "other",
        "0a7faa2a.jpg": "covid",
    }  # fmt: skip  (the lateral view, the CT slice and the unlabelled image are left out)
    assert labels(table, "figure1") == {
        "COVID-00001.jpg": "covid",
        "COVID-00003a.jpg": "normal",
        "COVID-00003b.jpg": "pneumonia",
    }
    assert labels(table, "actualmed") == {
        "x.png": "covid",
        "y.png": "normal",
    }  # blank = inconclusive
    assert labels(table, "nih") == {
        "00000001_000.png": "normal",
        "00000002_000.png": "pneumonia",
        "00000003_000.png": "other",
    }
    assert table["image"].is_unique


def test_patients_are_kept_apart_per_source(built: tuple[pd.DataFrame, Path]) -> None:
    table, _ = built
    patient = dict(zip(table["image"], table["patient"], strict=True))

    assert patient["cohen/a.jpg"] == patient["cohen/b.png"] == "cohen:1"
    assert patient["kermany/person1_bacteria_1.jpeg"] == patient["kermany/person1_bacteria_2.jpeg"]
    # Patient numbers start again in the test folder: person1 there is another child.
    assert patient["kermany/person1_virus_6.jpeg"] != patient["kermany/person1_bacteria_1.jpeg"]
    assert patient["figure1/COVID-00003a.jpg"] == patient["figure1/COVID-00003b.jpg"]
    assert patient["kermany/IM-0001-0001.jpeg"] == "kermany:IM-0001-0001.jpeg"  # unknown: own group


def test_metadata_is_carried_over(built: tuple[pd.DataFrame, Path]) -> None:
    table, _ = built
    row = table.set_index("image")

    assert cells(row, "cohen/a.jpg", ["view", "age", "sex", "licence"]) == [
        "PA",
        50.0,
        "M",
        "CC BY 4.0",
    ]
    assert row.loc["cohen/b.png", "view"] == "AP"  # "AP Supine"
    assert row.loc["cohen/a.jpg", "in_2020_snapshot"] is True
    assert row.loc["cohen/b.png", "in_2020_snapshot"] is False  # added after June 2020
    assert pd.isna(row.loc["figure1/COVID-00001.jpg", "patient"]) is False
    assert cells(row, "kermany/person1_virus_6.jpeg", ["official_split", "detail"]) == [
        "test",
        "virus",
    ]
    assert cells(row, "nih/00000002_000.png", ["view", "age", "sex"]) == ["AP", 40.0, "F"]


def test_granada_uses_the_names_of_the_authors_lists(built: tuple[pd.DataFrame, Path]) -> None:
    table, _ = built
    granada = table[table["source"] == "covidgr"].set_index("name")

    assert sorted(granada.index) == ["aaa", "bbb", RENAMED_IN_LISTS]
    assert cells(granada, RENAMED_IN_LISTS, ["label", "severity"]) == ["covid", "SEVERE"]
    assert granada.loc["bbb", "label"] == "normal"
    assert pd.isna(granada.loc["bbb", "severity"])


def test_the_image_hannover_shares_with_cohen_is_found_and_its_patients_are_joined(
    built: tuple[pd.DataFrame, Path],
) -> None:
    table, _ = built
    row = table.set_index("image")

    assert row.loc["hannover/0a7faa2a.png", "duplicate_of"] == "cohen/0a7faa2a.jpg"
    assert table["duplicate_of"].notna().sum() == 1
    # The other image of that Hannover patient now belongs to the Cohen patient's group.
    assert row.loc["hannover/ffff0000.png", "group"] == row.loc["cohen/0a7faa2a.jpg", "group"]
    assert row.loc["cohen/a.jpg", "group"] == "cohen:1"


def test_the_pixel_arrays_line_up_with_the_manifest(built: tuple[pd.DataFrame, Path]) -> None:
    table, out = built
    grey = np.load(out / "grey256.npy")
    legacy = np.load(out / "legacy150.npy")
    large = np.load(out / "covidgr512.npy")

    assert grey.shape == (len(table), 256, 256)
    assert legacy.shape == (len(table), 150, 150, 3)
    assert large.shape == (3, 512, 512)
    assert manifest.load(out)["image"].tolist() == table["image"].tolist()
    assert table["mean"].to_numpy() == pytest.approx(grey.reshape(len(table), -1).mean(axis=1))
    # The 16-bit Actualmed images were rescaled, not clipped to white.
    actualmed = table.index[table["source"] == "actualmed"]
    assert grey[actualmed].std() > 20


def test_an_exact_copy_points_to_the_first_occurrence() -> None:
    table = pd.DataFrame(
        {
            "image": ["s/a", "s/b", "t/c", "t/d"],
            "name": ["a", "b", "c", "d"],
            "source": ["s", "s", "t", "t"],
            "patient": ["s:1", "s:2", "t:1", "t:1"],
            "hash": ["0" * 64, "f" * 64, "0" * 63 + "1", "0f" * 32],
        }
    )

    table["duplicate_of"] = manifest.find_duplicates(table)

    assert table["duplicate_of"].tolist() == [None, None, "s/a", None]
    assert manifest.patient_groups(table).tolist() == ["s:1", "s:2", "s:1", "s:1"]


@pytest.mark.parametrize(
    ("finding", "label"),
    [
        ("Pneumonia/Viral/COVID-19", "covid"),
        ("Pneumonia/Viral/SARS", "pneumonia"),
        ("Pneumonia", "pneumonia"),
        ("No Finding", "normal"),
        ("Tuberculosis", "other"),
        ("todo", None),
        ("Unknown", None),
    ],
)
def test_cohen_findings_are_mapped_to_four_labels(finding: str, label: str | None) -> None:
    assert manifest.cohen_label(finding) == label


def test_nih_pneumonia_is_recognised_among_several_findings() -> None:
    assert manifest.nih_label("No Finding") == "normal"
    assert manifest.nih_label("Effusion|Pneumonia") == "pneumonia"
    assert manifest.nih_label("Infiltration") == "other"
