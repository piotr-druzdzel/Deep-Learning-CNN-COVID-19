"""One table for every image of every source: who is on it, what it shows, where it is from.

``build`` reads the downloaded archives directly (nothing is unpacked to disk), decodes every
image once and writes into ``data/processed``:

    manifest.parquet   one row per image
    grey256.npy        (N, 256, 256) grey levels, the input of the networks trained here
    legacy150.npy      (N, 150, 150, 3), exactly what the 2020 network was fed
    covidgr512.npy     the Granada images once more, at 512 x 512
"""

from __future__ import annotations

import csv
import io
import itertools
import re
import tarfile
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from covid_cxr import images
from covid_cxr import nih as nih_sample

GREY_SIZE = 256
LARGE_SIZE = 512
FRONTAL_VIEWS = {"PA": "PA", "AP": "AP", "AP SUPINE": "AP", "AP ERECT": "AP"}
SOURCE_ORDER = ("kermany", "cohen", "hannover", "figure1", "actualmed", "nih", "covidgr")
# One positive Granada image has another name in the archive than in the authors' severity and
# cross-validation lists. It is the only file without a list entry and the only entry without a
# file, so the two are the same image. The name of the lists is used.
COVIDGR_RENAMED = {"26c836ae7a2ed6c10b41017b62624c87": "c0eb1acccb145affa87bf791b60faebd"}

Record = dict[str, Any]
Item = tuple[Record, bytes]


def _record(source: str, name: str, label: str, **extra: Any) -> Record:
    record: Record = {
        "source": source,
        "name": name,
        "label": label,
        "patient": None,
        "view": "unknown",
        "age": None,
        "sex": None,
        "detail": None,
        "severity": None,
        "official_split": None,
        "licence": None,
        "in_2020_snapshot": None,
    }
    unknown = extra.keys() - record.keys()
    if unknown:
        raise KeyError(f"unknown manifest fields: {sorted(unknown)}")
    record.update(extra)
    return record


def _number(text: str | None) -> float | None:
    try:
        return float(text) if text not in (None, "") else None
    except ValueError:
        return None


def _sex(text: str | None) -> str | None:
    letter = (text or "").strip().upper()[:1]
    return letter if letter in {"M", "F"} else None


def _tar_text(archive: Path, suffix: str, encoding: str = "utf-8") -> str:
    with tarfile.open(archive) as tar:
        for member in tar:
            if member.isfile() and member.name.split("/", 1)[-1] == suffix:
                handle = tar.extractfile(member)
                assert handle is not None
                return handle.read().decode(encoding)
    raise FileNotFoundError(f"{suffix} is not in {archive}")


def _tar_files(archive: Path, folder: str) -> Iterator[tuple[str, bytes]]:
    """(file name, bytes) of every file directly inside ``folder`` of a GitHub source archive."""
    with tarfile.open(archive) as tar:
        for member in tar:
            parts = member.name.split("/")
            if member.isfile() and len(parts) == 3 and parts[1] == folder:
                handle = tar.extractfile(member)
                assert handle is not None
                yield parts[2], handle.read()


def _only(folder: Path, pattern: str) -> Path:
    matches = sorted(folder.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one {pattern} in {folder}, found {len(matches)}")
    return matches[0]


def kermany(raw: Path) -> Iterator[Item]:
    """Children from Guangzhou: healthy, or with bacterial or viral pneumonia."""
    person = re.compile(r"(person\d+)_(bacteria|virus)_")
    for path in sorted((raw / "kermany").glob("*.parquet")):
        split = path.name.split("-")[0]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                name = row["image"]["path"]
                match = person.match(name)
                # Patient numbers start again from 1 in the test folder: different children.
                side = "test" if split == "test" else "train"
                yield (
                    _record(
                        "kermany",
                        name,
                        "normal" if row["label"] == 0 else "pneumonia",
                        patient=f"{side}-{match[1]}" if match else None,
                        detail=match[2] if match else None,
                        view="AP",
                        official_split=split,
                    ),
                    row["image"]["bytes"],
                )


def cohen_label(finding: str) -> str | None:
    finding = finding.strip()
    if finding.startswith("Pneumonia/Viral/COVID-19"):
        return "covid"
    if finding == "No Finding":
        return "normal"
    if finding.startswith("Pneumonia"):
        return "pneumonia"
    if finding == "Tuberculosis":
        return "other"
    return None  # "todo" and "Unknown"


def cohen(raw: Path) -> Iterator[Item]:
    """Frontal X-rays of the Cohen collection, with their per-image licence."""
    folder = raw / "cohen"
    archive = _only(folder, "covid-chestxray-dataset-*.tar.gz")
    with (folder / "metadata-2020-06-19.csv").open(encoding="utf-8") as handle:
        known_in_2020 = {row["filename"] for row in csv.DictReader(handle)}
    rows = {}
    for row in csv.DictReader(io.StringIO(_tar_text(archive, "metadata.csv"))):
        view = FRONTAL_VIEWS.get(row["view"].strip().upper())
        label = cohen_label(row["finding"])
        if row["modality"] == "X-ray" and row["folder"] == "images" and view and label:
            rows[row["filename"]] = (row, view, label)
    for name, data in _tar_files(archive, "images"):
        if name in rows:
            row, view, label = rows[name]
            yield (
                _record(
                    "cohen",
                    name,
                    label,
                    patient=row["patientid"],
                    view=view,
                    age=_number(row["age"]),
                    sex=_sex(row["sex"]),
                    detail=row["finding"].strip(),
                    licence=row["license"].strip() or None,
                    in_2020_snapshot=name in known_in_2020,
                ),
                data,
            )


def hannover(raw: Path) -> Iterator[Item]:
    """COVID-19 patients of Hannover Medical School."""
    archive = _only(raw / "hannover", "covid-19-image-repository-*.tar.gz")
    rows = {
        row["image_id"] + ".png": row
        for row in csv.DictReader(io.StringIO(_tar_text(archive, "data.csv")))
    }
    for name, data in _tar_files(archive, "png"):
        if name in rows:
            row = rows[name]
            yield (
                _record(
                    "hannover",
                    name,
                    "covid",
                    patient=row["patient_id"],
                    view=FRONTAL_VIEWS.get(row["projection"].strip().upper(), "unknown"),
                    sex=_sex(row["sex"]),
                    licence="CC BY 3.0",
                ),
                data,
            )


def _covidnet_label(finding: str) -> str | None:
    return {"covid-19": "covid", "no finding": "normal", "pneumonia": "pneumonia"}.get(
        finding.strip().lower()
    )


def figure1(raw: Path) -> Iterator[Item]:
    """Cases submitted by clinicians through the Figure 1 platform."""
    archive = _only(raw / "figure1", "Figure1-COVID-chestxray-dataset-*.tar.gz")
    table = csv.DictReader(io.StringIO(_tar_text(archive, "metadata.csv", encoding="latin-1")))
    rows = {row["patientid"]: row for row in table}
    for name, data in _tar_files(archive, "images"):
        row = rows.get(Path(name).stem)
        label = _covidnet_label(row["finding"]) if row else None
        if row and label:
            yield (
                _record(
                    "figure1",
                    name,
                    label,
                    patient=re.sub(r"[a-z]$", "", row["patientid"]),  # COVID-00003a, COVID-00003b
                    view=FRONTAL_VIEWS.get(row["view"].strip().upper(), "unknown"),
                    age=_number(row["age"]),
                    sex=_sex(row["sex"]),
                ),
                data,
            )


def actualmed(raw: Path) -> Iterator[Item]:
    """Patients with and without COVID-19 from one Spanish provider."""
    archive = _only(raw / "actualmed", "Actualmed-COVID-chestxray-dataset-*.tar.gz")
    table = csv.DictReader(io.StringIO(_tar_text(archive, "metadata.csv", encoding="latin-1")))
    rows = {row["imagename"]: row for row in table}
    for name, data in _tar_files(archive, "images"):
        row = rows.get(name)
        label = _covidnet_label(row["finding"]) if row else None  # blank means inconclusive
        if row and label:
            yield (
                _record(
                    "actualmed",
                    name,
                    label,
                    patient=row["patientid"],
                    view=FRONTAL_VIEWS.get(row["view"].strip().upper(), "unknown"),
                ),
                data,
            )


def nih_label(findings: str) -> str:
    if findings == "No Finding":
        return "normal"
    return "pneumonia" if "Pneumonia" in findings.split("|") else "other"


def nih(raw: Path) -> Iterator[Item]:
    """The sampled adults of the NIH Clinical Center, all imaged before the pandemic."""
    for row in nih_sample.sample_rows():
        yield (
            _record(
                "nih",
                row["image"],
                nih_label(row["findings"]),
                patient=row["patient"],
                view=row["view"],
                age=_number(row["age"]),
                sex=_sex(row["sex"]),
                detail=row["findings"],
                licence="No restrictions on use",
            ),
            (raw / "nih" / "images" / row["image"]).read_bytes(),
        )


def covidgr(raw: Path) -> Iterator[Item]:
    """Granada: positive and negative patients of one hospital, X-rayed on the same equipment."""
    folder = raw / "covidgr"
    with (folder / "severity.csv").open(encoding="utf-8-sig") as handle:
        severity = {row["Name"]: row["Severity"] for row in csv.DictReader(handle)}
    with zipfile.ZipFile(folder / "COVIDGR_1.0.zip") as archive:
        for info in archive.infolist():
            folder_name, _, file_name = info.filename.partition("/")
            if info.is_dir() or folder_name not in {"P", "N"}:
                continue
            stem = Path(file_name).stem
            stem = COVIDGR_RENAMED.get(stem, stem)
            yield (
                _record(
                    "covidgr",
                    stem,
                    "covid" if folder_name == "P" else "normal",
                    view="PA",
                    severity=severity.get(stem) if folder_name == "P" else None,
                    detail="positive RT-PCR" if folder_name == "P" else "negative class",
                ),
                archive.read(info),
            )


READERS = {
    "kermany": kermany,
    "cohen": cohen,
    "hannover": hannover,
    "figure1": figure1,
    "actualmed": actualmed,
    "nih": nih,
    "covidgr": covidgr,
}


def process(item: Item) -> tuple[Record, np.ndarray, np.ndarray, np.ndarray | None]:
    """Decode one image and derive everything that is kept of it."""
    record, data = item
    image = images.decode(data)
    grey = images.grey_square(image, GREY_SIZE)
    record = dict(record)
    record.update(
        width=image.width,
        height=image.height,
        colour=image.mode not in {"L"},
        mean=float(grey.mean()),
        std=float(grey.std()),
        hash=images.difference_hash(grey),
    )
    large = images.grey_square(image, LARGE_SIZE) if record["source"] == "covidgr" else None
    return record, grey, images.legacy_input(image), large


def build(
    raw: Path,
    out: Path,
    *,
    sources: tuple[str, ...] = SOURCE_ORDER,
    workers: int = 8,
    log: bool = True,
) -> pd.DataFrame:
    """Read every source, write the manifest and the pixel arrays, and return the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    records: list[Record] = []
    grey: list[np.ndarray] = []
    legacy: list[np.ndarray] = []
    large: list[np.ndarray] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for source in sources:
            before = len(records)
            for chunk in itertools.batched(READERS[source](raw), 4 * workers):
                for record, grey_image, legacy_image, large_image in pool.map(process, chunk):
                    records.append(record)
                    grey.append(grey_image)
                    legacy.append(legacy_image)
                    if large_image is not None:
                        large.append(large_image)
            if log:
                print(f"  {source}: {len(records) - before} images")
    manifest = pd.DataFrame.from_records(records)
    manifest.insert(0, "image", manifest["source"] + "/" + manifest["name"])
    if manifest["image"].duplicated().any():
        raise ValueError("two images share an identifier")
    # A patient is only ever compared with patients of the same source.
    manifest["patient"] = manifest["source"] + ":" + manifest["patient"].fillna(manifest["name"])
    manifest["duplicate_of"] = find_duplicates(manifest)
    manifest["group"] = patient_groups(manifest)
    manifest.to_parquet(out / "manifest.parquet", index=False)
    np.save(out / "grey256.npy", np.stack(grey))
    np.save(out / "legacy150.npy", np.stack(legacy))
    if large:
        np.save(out / "covidgr512.npy", np.stack(large))
    return manifest


def find_duplicates(manifest: pd.DataFrame, *, max_distance: int = 6) -> pd.Series:
    """For every image that repeats an earlier one, the identifier of that earlier image.

    "Earlier" follows the order of the manifest, so of two copies the one from the source read
    first is kept. Two images count as the same if at most ``max_distance`` of the 256 bits of
    their perceptual hashes differ. That finds re-saved copies, not re-processed ones: the Cohen
    collection took 81 of its images from Hannover, which later published them again with a
    different grey scale. Those are matched by their file name, which both collections kept.
    """
    distances = images.hash_distances(manifest["hash"].tolist())
    close = np.triu(distances <= max_distance, k=1)
    stems = manifest["name"].str.rsplit(".", n=1).str[0]
    cohen = dict(
        zip(
            stems[manifest["source"] == "cohen"],
            np.flatnonzero(manifest["source"] == "cohen"),
            strict=True,
        )
    )
    for position in np.flatnonzero(manifest["source"] == "hannover"):
        twin = cohen.get(stems.iloc[position])
        if twin is not None:
            close[min(twin, position), max(twin, position)] = True
    duplicate_of: list[str | None] = [None] * len(manifest)
    identifiers = manifest["image"].tolist()
    for later in np.flatnonzero(close.any(axis=0)):
        earlier = int(np.flatnonzero(close[:, later])[0])
        original = duplicate_of[earlier] or identifiers[earlier]
        duplicate_of[int(later)] = original
    return pd.Series(duplicate_of, index=manifest.index, dtype="object")


def patient_groups(manifest: pd.DataFrame) -> pd.Series:
    """The unit that must stay on one side of a split: a patient, or patients that share an image.

    When the same X-ray is in two collections, the two patient records are one person, and that
    person's other images must not end up on the other side.
    """
    parent = {patient: patient for patient in manifest["patient"].unique()}

    def root(patient: str) -> str:
        while parent[patient] != patient:
            parent[patient] = parent[parent[patient]]
            patient = parent[patient]
        return patient

    patient_of = dict(zip(manifest["image"], manifest["patient"], strict=True))
    copies = manifest[manifest["duplicate_of"].notna()]
    for patient, original in zip(copies["patient"], copies["duplicate_of"], strict=True):
        first, second = sorted((root(patient), root(patient_of[original])))
        parent[second] = first
    return manifest["patient"].map(root)


def load(processed: Path) -> pd.DataFrame:
    return pd.read_parquet(processed / "manifest.parquet").reset_index(drop=True)
