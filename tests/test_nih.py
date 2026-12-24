from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from covid_cxr import nih, remote_zip


def entries() -> pd.DataFrame:
    rows = []
    for patient in range(1, 201):
        for visit in range(3):
            rows.append(
                {
                    "Image Index": f"{patient:08d}_{visit:03d}.png",
                    "Finding Labels": "No Finding" if (patient + visit) % 2 else "Effusion",
                    "Follow-up #": visit,
                    "Patient ID": patient,
                    "Patient Age": 10
                    if patient <= 20
                    else (150 if patient <= 25 else 30 + patient % 50),
                }
            )
    return pd.DataFrame(rows)


def test_the_sample_has_one_first_visit_per_adult_patient() -> None:
    table = entries()

    sample = nih.draw_sample(table, healthy=40, other=30, seed=1)

    assert len(sample) == 70
    assert sample["Patient ID"].is_unique
    assert (sample["Follow-up #"] == 0).all()
    assert sample["Patient Age"].between(18, 95).all()  # no children, no typing errors
    assert (sample["Finding Labels"] == "No Finding").sum() == 40
    assert (
        sample["Image Index"].tolist()
        == nih.draw_sample(table, healthy=40, other=30, seed=1)["Image Index"].tolist()
    )
    assert (
        sample["Image Index"].tolist()
        != nih.draw_sample(table, healthy=40, other=30, seed=2)["Image Index"].tolist()
    )


def test_the_committed_sample_is_4500_patients_and_two_thirds_of_them_healthy() -> None:
    rows = nih.sample_rows()

    assert len(rows) == 4500
    assert len({row["patient"] for row in rows}) == 4500
    assert sum(row["findings"] == "No Finding" for row in rows) == 3000
    assert all(18 <= int(row["age"]) <= 95 for row in rows)
    assert nih.sample_names()[0] == rows[0]["image"]


def test_only_missing_images_are_fetched_from_whichever_zip_holds_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = tmp_path / "remote"
    remote.mkdir()
    for number, names in ((1, ["a.png", "b.png"]), (2, ["c.png"])):
        with zipfile.ZipFile(remote / f"images_{number:03d}.zip", "w") as archive:
            for name in names:
                archive.writestr(f"images/{name}", name.encode() * 100)
    requests: list[str] = []

    def reader(url: str, **_: object) -> remote_zip.RangeReader:
        data = (remote / url.rsplit("/", 1)[1]).read_bytes()
        requests.append(url)
        return lambda first, last: data[first : last + 1]

    monkeypatch.setattr(nih, "ARCHIVES", ("images/images_001.zip", "images/images_002.zip"))
    monkeypatch.setattr(nih, "sample_names", lambda: ["a.png", "c.png"])
    monkeypatch.setattr(remote_zip, "http_range_reader", reader)
    monkeypatch.setattr(
        remote_zip, "http_size", lambda url, **_: (remote / url.rsplit("/", 1)[1]).stat().st_size
    )
    folder = tmp_path / "images"

    assert nih.download_sample(folder, workers=2, log=False) == 2
    assert (folder / "a.png").read_bytes() == b"a.png" * 100
    assert sorted(path.name for path in folder.iterdir()) == [
        "a.png",
        "c.png",
    ]  # b.png was not asked for
    requests.clear()
    assert nih.download_sample(folder, log=False) == 0
    assert requests == []  # nothing missing, nothing requested


def test_an_image_that_is_in_no_zip_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with zipfile.ZipFile(tmp_path / "images_001.zip", "w") as archive:
        archive.writestr("images/a.png", b"a")
    data = (tmp_path / "images_001.zip").read_bytes()
    monkeypatch.setattr(nih, "ARCHIVES", ("images/images_001.zip",))
    monkeypatch.setattr(nih, "sample_names", lambda: ["a.png", "gone.png"])
    monkeypatch.setattr(
        remote_zip, "http_range_reader", lambda url, **_: lambda first, last: data[first : last + 1]
    )
    monkeypatch.setattr(remote_zip, "http_size", lambda url, **_: len(data))

    with pytest.raises(remote_zip.RemoteZipError, match="1 sampled images"):
        nih.download_sample(tmp_path / "images", log=False)
