"""A random sample of adults from NIH ChestX-ray14, fetched image by image.

The sample is defined by the list in ``nih_sample.csv``, which is part of the repository, so
everybody gets the same images. ``draw_sample`` documents how that list was drawn.
"""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from covid_cxr import remote_zip
from covid_cxr.sources import NIH_BASE, USER_AGENT

ARCHIVES = tuple(f"images/images_{number:03d}.zip" for number in range(1, 13))
SAMPLE_FILE = "nih_sample.csv"


def draw_sample(entries: pd.DataFrame, *, healthy: int, other: int, seed: int) -> pd.DataFrame:
    """One image per adult patient: ``healthy`` without any finding and ``other`` with one.

    ``entries`` is the collection's own table (Data_Entry_2017_v2020.csv). Each patient is
    represented by the first examination on record. Ages above 95 are data-entry errors.
    """
    first = entries.sort_values(["Patient ID", "Follow-up #"]).drop_duplicates("Patient ID")
    adults = first[first["Patient Age"].between(18, 95)]
    is_healthy = adults["Finding Labels"] == "No Finding"
    rng = np.random.default_rng(seed)
    chosen = [
        group.iloc[np.sort(rng.choice(len(group), size=count, replace=False))]
        for group, count in ((adults[is_healthy], healthy), (adults[~is_healthy], other))
    ]
    return pd.concat(chosen).sort_values("Image Index").reset_index(drop=True)


def sample_rows() -> list[dict[str, str]]:
    """The committed sample: image, patient, age, sex, view and findings of every image."""
    text = resources.files("covid_cxr").joinpath(SAMPLE_FILE).read_text(encoding="utf-8")
    return list(csv.DictReader(text.splitlines()))


def sample_names() -> list[str]:
    """The image file names of the committed sample."""
    return [row["image"] for row in sample_rows()]


def download_sample(folder: Path, *, workers: int = 16, log: bool = True) -> int:
    """Fetch the sampled images that are not in ``folder`` yet. Returns how many were fetched."""
    folder.mkdir(parents=True, exist_ok=True)
    missing = {name for name in sample_names() if not (folder / name).is_file()}
    if not missing:
        return 0
    fetched = 0
    for archive in ARCHIVES:
        if not missing:
            break
        url = f"{NIH_BASE}/{archive}"
        read = remote_zip.http_range_reader(url, user_agent=USER_AGENT)
        size = remote_zip.http_size(url, user_agent=USER_AGENT)
        members = {
            Path(member.name).name: member
            for member in remote_zip.list_members(read, size).values()
        }
        wanted = sorted(missing & members.keys())

        def fetch(name: str, read=read, members=members, size=size) -> str:  # type: ignore[no-untyped-def]
            data = remote_zip.read_member(read, members[name], size)
            partial = folder / (name + ".part")
            partial.write_bytes(data)
            partial.replace(folder / name)
            return name

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for name in pool.map(fetch, wanted):
                missing.discard(name)
                fetched += 1
        if log:
            print(f"  {archive}: {len(wanted)} images")
    if missing:
        raise remote_zip.RemoteZipError(f"{len(missing)} sampled images are in none of the zips")
    return fetched
