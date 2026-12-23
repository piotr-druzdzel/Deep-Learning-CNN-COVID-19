"""A miniature copy of the seven sources, in the formats the real ones come in."""

from __future__ import annotations

import csv
import io
import tarfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from covid_cxr import manifest, nih

COMMIT = "0123456789abcdef0123456789abcdef01234567"
RENAMED_IN_ARCHIVE, RENAMED_IN_LISTS = next(iter(manifest.COVIDGR_RENAMED.items()))


def picture(
    seed: int, kind: str = "PNG", mode: str = "L", size: tuple[int, int] = (90, 70)
) -> bytes:
    """A smooth random image; every seed gives a clearly different one."""
    rng = np.random.default_rng(seed)
    coarse = Image.fromarray((rng.random((10, 10)) * 255).astype(np.uint8))
    buffer = io.BytesIO()
    coarse.resize(size, Image.Resampling.BICUBIC).convert(mode).save(buffer, kind)
    return buffer.getvalue()


def table(rows: Sequence[Mapping[str, object]], encoding: str = "utf-8") -> bytes:
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode(encoding)


def source_archive(path: Path, files: dict[str, bytes]) -> None:
    """A tar.gz like the ones GitHub generates: one top folder, the commit in the header."""
    with tarfile.open(
        path, "w:gz", format=tarfile.PAX_FORMAT, pax_headers={"comment": COMMIT}
    ) as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"repository-{COMMIT[:7]}/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def _kermany(folder: Path) -> None:
    folder.mkdir(parents=True)
    splits = {
        "train-00000-of-00001": [
            ("IM-0001-0001.jpeg", 0, 1),
            ("person1_bacteria_1.jpeg", 1, 2),
            ("person1_bacteria_2.jpeg", 1, 3),
        ],
        "validation-00000-of-00001": [("NORMAL2-IM-0002-0001.jpeg", 0, 4)],
        "test-00000-of-00001": [("IM-0003-0001.jpeg", 0, 5), ("person1_virus_6.jpeg", 1, 6)],
    }
    for name, rows in splits.items():
        images = [{"bytes": picture(seed, "JPEG"), "path": path} for path, _, seed in rows]
        pq.write_table(
            pa.table({"image": images, "label": [label for _, label, _ in rows]}),
            folder / f"{name}.parquet",
        )


def _cohen(folder: Path) -> None:
    folder.mkdir(parents=True)
    blank = {
        "patientid": "",
        "sex": "",
        "age": "",
        "finding": "",
        "view": "",
        "modality": "X-ray",
        "folder": "images",
        "filename": "",
        "license": "",
    }
    rows = [
        blank
        | {
            "patientid": "1",
            "sex": "M",
            "age": "50",
            "finding": "Pneumonia/Viral/COVID-19",
            "view": "PA",
            "filename": "a.jpg",
            "license": "CC BY 4.0",
        },
        blank
        | {
            "patientid": "1",
            "finding": "Pneumonia/Viral/COVID-19",
            "view": "AP Supine",
            "filename": "b.png",
        },
        blank
        | {
            "patientid": "2",
            "finding": "Pneumonia/Viral/COVID-19",
            "view": "L",
            "filename": "lateral.jpg",
        },
        blank
        | {
            "patientid": "2",
            "finding": "Pneumonia/Viral/COVID-19",
            "view": "Axial",
            "modality": "CT",
            "filename": "ct.jpg",
        },
        blank | {"patientid": "3", "finding": "todo", "view": "PA", "filename": "todo.jpg"},
        blank
        | {
            "patientid": "4",
            "sex": "F",
            "finding": "No Finding",
            "view": "PA",
            "filename": "healthy.jpg",
        },
        blank
        | {
            "patientid": "5",
            "finding": "Pneumonia/Bacterial/Streptococcus",
            "view": "AP",
            "filename": "strep.jpg",
        },
        blank | {"patientid": "6", "finding": "Tuberculosis", "view": "PA", "filename": "tb.jpg"},
        blank
        | {
            "patientid": "7",
            "finding": "Pneumonia/Viral/COVID-19",
            "view": "AP",
            "filename": "0a7faa2a.jpg",
        },
    ]
    files = {
        f"images/{row['filename']}": picture(
            10 + index, "JPEG" if row["filename"].endswith("jpg") else "PNG"
        )
        for index, row in enumerate(rows)
    }
    files["metadata.csv"] = table(rows)
    source_archive(folder / "covid-chestxray-dataset-test.tar.gz", files)
    (folder / "metadata-2020-06-19.csv").write_bytes(
        table([row for row in rows if row["filename"] != "b.png"])
    )


def _hannover(folder: Path) -> None:
    folder.mkdir(parents=True)
    rows = [
        {
            "patient_id": "pat1",
            "image_id": "0a7faa2a",
            "sex": "m",
            "projection": "ap",
        },  # also in Cohen
        {"patient_id": "pat1", "image_id": "ffff0000", "sex": "m", "projection": "pa"},
    ]
    files = {f"png/{row['image_id']}.png": picture(30 + index) for index, row in enumerate(rows)}
    files["data.csv"] = table(rows)
    source_archive(folder / "covid-19-image-repository-test.tar.gz", files)


def _figure1(folder: Path) -> None:
    folder.mkdir(parents=True)
    rows = [
        {
            "patientid": "COVID-00001",
            "sex": "M",
            "age": "33",
            "finding": "COVID-19",
            "view": "AP erect",
        },
        {"patientid": "COVID-00002", "sex": "M", "age": "50+", "finding": "", "view": "AP erect"},
        {
            "patientid": "COVID-00003a",
            "sex": "F",
            "age": "28",
            "finding": "No finding",
            "view": "PA",
        },
        {"patientid": "COVID-00003b", "sex": "F", "age": "28", "finding": "Pneumonia", "view": ""},
    ]
    files = {
        f"images/{row['patientid']}.jpg": picture(40 + index, "JPEG")
        for index, row in enumerate(rows)
    }
    files["metadata.csv"] = table(rows, encoding="latin-1")
    source_archive(folder / "Figure1-COVID-chestxray-dataset-test.tar.gz", files)


def _actualmed(folder: Path) -> None:
    folder.mkdir(parents=True)
    rows = [
        {"patientid": "ANON1", "finding": "COVID-19", "view": "PA", "imagename": "x.png"},
        {"patientid": "ANON2", "finding": "No finding", "view": "AP", "imagename": "y.png"},
        {"patientid": "ANON3", "finding": "", "view": "PA", "imagename": "z.png"},
    ]
    files = {
        f"images/{row['imagename']}": picture(50 + index, mode="I;16")
        for index, row in enumerate(rows)
    }
    files["metadata.csv"] = table(rows, encoding="latin-1")
    source_archive(folder / "Actualmed-COVID-chestxray-dataset-test.tar.gz", files)


NIH_ROWS = [
    {
        "image": "00000001_000.png",
        "patient": "1",
        "age": "57",
        "sex": "M",
        "view": "PA",
        "findings": "No Finding",
    },
    {
        "image": "00000002_000.png",
        "patient": "2",
        "age": "40",
        "sex": "F",
        "view": "AP",
        "findings": "Effusion|Pneumonia",
    },
    {
        "image": "00000003_000.png",
        "patient": "3",
        "age": "71",
        "sex": "F",
        "view": "PA",
        "findings": "Cardiomegaly",
    },
]


def _nih(folder: Path) -> None:
    (folder / "images").mkdir(parents=True)
    for index, row in enumerate(NIH_ROWS):
        (folder / "images" / row["image"]).write_bytes(picture(60 + index))


def _covidgr(folder: Path) -> None:
    folder.mkdir(parents=True)
    with zipfile.ZipFile(folder / "COVIDGR_1.0.zip", "w") as archive:
        archive.writestr("P/", b"")
        archive.writestr("N/", b"")
        archive.writestr("P/aaa.jpg", picture(70, "JPEG", mode="RGB"))
        archive.writestr(f"P/{RENAMED_IN_ARCHIVE}.jpg", picture(71, "JPEG"))
        archive.writestr("N/bbb.jpg", picture(72, "JPEG"))
    rows = [{"Name": "aaa", "Severity": "MILD"}, {"Name": RENAMED_IN_LISTS, "Severity": "SEVERE"}]
    (folder / "severity.csv").write_bytes(b"\xef\xbb\xbf" + table(rows))


@pytest.fixture
def raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``data/raw`` in miniature: 25 images in the seven original formats."""
    root = tmp_path / "raw"
    for build in (_kermany, _cohen, _hannover, _figure1, _actualmed, _nih, _covidgr):
        build(root / build.__name__.lstrip("_"))
    monkeypatch.setattr(nih, "sample_rows", lambda: NIH_ROWS)
    return root
