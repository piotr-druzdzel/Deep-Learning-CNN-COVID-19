"""Where every image comes from.

Each file is pinned. Release assets and Hugging Face files are pinned by SHA-256. Source archives
that GitHub generates on demand are pinned by the commit they were made from, because GitHub
does not promise that the bytes of such an archive stay the same. Nothing here needs an account.
"""

from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

USER_AGENT = "covid-cxr dataset downloader"

NIH_REVISION = "36778e3b0e4f4b4fad31d1728d6190f3eda5b543"
NIH_BASE = (
    f"https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/{NIH_REVISION}/data"
)
_KERMANY = (
    "https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia/resolve/"
    "c1a67c18df1a52ec332ffc00418f4eaa61a9f2bc/data"
)
_GITHUB = "https://codeload.github.com"


@dataclass(frozen=True)
class RemoteFile:
    """One file to download into ``data/raw/<source>/<name>``."""

    url: str
    name: str
    size: int
    sha256: str | None = None
    commit: str | None = None  # for GitHub source archives, instead of a checksum


@dataclass(frozen=True)
class Source:
    key: str
    title: str
    people: str  # who is on the images, and where they were taken
    licence: str
    reference: str
    homepage: str
    files: tuple[RemoteFile, ...]


def _kermany(name: str, size: int, sha256: str) -> RemoteFile:
    return RemoteFile(f"{_KERMANY}/{name}", name, size, sha256=sha256)


SOURCES: dict[str, Source] = {
    source.key: source
    for source in (
        Source(
            key="kermany",
            title="Chest X-ray images (pneumonia)",
            people="Children aged 1 to 5, one hospital in Guangzhou, China, before the pandemic",
            licence="CC BY 4.0",
            reference=(
                "Kermany et al., Identifying medical diagnoses and treatable diseases by "
                "image-based deep learning, Cell 172 (2018). Data: doi:10.17632/rscbjbr9sj.2"
            ),
            homepage="https://data.mendeley.com/datasets/rscbjbr9sj/2",
            files=(
                _kermany(
                    "train-00000-of-00007.parquet",
                    445645421,
                    "227b73ef3790c32ecbb2efaaf78839f8c0b1267e4ed2e64a86a1b1abceea074e",
                ),
                _kermany(
                    "train-00001-of-00007.parquet",
                    385357455,
                    "ba92095c5f4a7b5dded8d8b61d2e7a6480ad330f1cacb2cbe600e3a0b46bfe42",
                ),
                _kermany(
                    "train-00002-of-00007.parquet",
                    68881979,
                    "5e40f14714c5126bb272d9d796a19d9c9bfa7cca51ec62322a3ea6606dd9743f",
                ),
                _kermany(
                    "train-00003-of-00007.parquet",
                    74102944,
                    "d2142f869242235c1093734c532a84e3ff881a2e78d5b55fabd69dc00f49531a",
                ),
                _kermany(
                    "train-00004-of-00007.parquet",
                    59908378,
                    "7168809cc22643a8426372c28b425fbc8c1a1018ef3582faa199d57141b9abf4",
                ),
                _kermany(
                    "train-00005-of-00007.parquet",
                    57583689,
                    "011149292c7dce14150342b7c20d08f2878d123c2dcc467db956c13d1359636d",
                ),
                _kermany(
                    "train-00006-of-00007.parquet",
                    57769360,
                    "492c6ff395ef1254d37b2d537c7f91031ce2d1d755854b7ca6350907d0d8e1df",
                ),
                _kermany(
                    "validation-00000-of-00001.parquet",
                    3017264,
                    "4bbf00eaae44862bedfbf9b5a315834143aa87caa6f0a4be122d711d041ad436",
                ),
                _kermany(
                    "test-00000-of-00001.parquet",
                    78220681,
                    "56c173b527abda58ca851a3ecfc094174b5ac9a0181204bcab4f66e999c65cfc",
                ),
            ),
        ),
        Source(
            key="cohen",
            title="COVID-19 image data collection",
            people="Mostly adults with COVID-19 or another pneumonia, from papers and "
            "radiology websites world-wide",
            licence="Per image: mostly CC BY-NC-SA, also CC BY and Apache 2.0",
            reference=(
                "Cohen et al., COVID-19 image data collection: prospective predictions are "
                "the future, arXiv:2006.11988 (2020)"
            ),
            homepage="https://github.com/ieee8023/covid-chestxray-dataset",
            files=(
                RemoteFile(
                    f"{_GITHUB}/ieee8023/covid-chestxray-dataset/tar.gz/"
                    "78543292f8b01d5e0ed1d0e15dce71949f0657bb",
                    "covid-chestxray-dataset-78543292.tar.gz",
                    549921928,
                    commit="78543292f8b01d5e0ed1d0e15dce71949f0657bb",
                ),
                # The collection as it stood the day before the 2020 model was trained.
                RemoteFile(
                    "https://raw.githubusercontent.com/ieee8023/covid-chestxray-dataset/"
                    "a2367315d62718832c60c5477a2f2d03f23cd61d/metadata.csv",
                    "metadata-2020-06-19.csv",
                    496254,
                    sha256="e46ffab4cdeb4866491d32afe466baefd7acbcf268a75c260f81d8520b8664a0",
                ),
            ),
        ),
        Source(
            key="covidgr",
            title="COVIDGR-1.0",
            people="Adults X-rayed on the same equipment at Hospital Universitario San Cecilio, "
            "Granada, Spain: 426 with a positive RT-PCR test and 426 in the negative class",
            licence="Released by the authors to the scientific community; cite the paper",
            reference=(
                "Tabik et al., COVIDGR dataset and COVID-SDNet methodology for predicting "
                "COVID-19 based on chest X-ray images, IEEE J. Biomed. Health Inform. 24 (2020)"
            ),
            homepage="https://github.com/ari-dasci/OD-covidgr",
            files=(
                RemoteFile(
                    "https://github.com/ari-dasci/OD-covidgr/releases/download/1.0/COVIDGR_1.0.zip",
                    "COVIDGR_1.0.zip",
                    995465872,
                    sha256="4538d8ee9a21eefed96086786b75430db9720e2f1c42f07e8cf50a0fd86252e6",
                ),
                RemoteFile(
                    "https://github.com/ari-dasci/OD-covidgr/releases/download/1.0/severity.csv",
                    "severity.csv",
                    17576,
                    sha256="aa6c998d310bc44226423cbb438febdebf89e2cf1a651a058868e055696380a4",
                ),
                RemoteFile(
                    "https://github.com/ari-dasci/OD-covidgr/releases/download/1.0/"
                    "CrossValidations.zip",
                    "CrossValidations.zip",
                    396345,
                    sha256="44d38d907f1b54641c0bc603348f46fd173d0c15c10f425338c866c63d5dd243",
                ),
            ),
        ),
        Source(
            key="hannover",
            title="COVID-19 image repository",
            people="Adults with COVID-19, Hannover Medical School, Germany",
            licence="CC BY 3.0",
            reference="Winther et al., COVID-19 image repository, doi:10.6084/m9.figshare.12275009",
            homepage="https://github.com/ml-workgroup/covid-19-image-repository",
            files=(
                RemoteFile(
                    f"{_GITHUB}/ml-workgroup/covid-19-image-repository/tar.gz/"
                    "ad7ab099b425f16e06bba22322336b7d6a732965",
                    "covid-19-image-repository-ad7ab099.tar.gz",
                    51815911,
                    commit="ad7ab099b425f16e06bba22322336b7d6a732965",
                ),
            ),
        ),
        Source(
            key="figure1",
            title="Figure 1 COVID-19 chest X-ray dataset initiative",
            people="Adults, cases submitted by clinicians through the Figure 1 platform",
            licence="Research use only",
            reference="Wang, Wong et al., COVID-Net team (2020)",
            homepage="https://github.com/agchung/Figure1-COVID-chestxray-dataset",
            files=(
                RemoteFile(
                    f"{_GITHUB}/agchung/Figure1-COVID-chestxray-dataset/tar.gz/"
                    "95bb569e55f4110d3b734c0f355340e04e16989a",
                    "Figure1-COVID-chestxray-dataset-95bb569e.tar.gz",
                    14800896,
                    commit="95bb569e55f4110d3b734c0f355340e04e16989a",
                ),
            ),
        ),
        Source(
            key="actualmed",
            title="Actualmed COVID-19 chest X-ray dataset initiative",
            people="Adults with and without COVID-19, collected with Actualmed and "
            "Universitat Jaume I, Spain",
            licence="Research use only",
            reference="Wang, Wong et al., COVID-Net team (2020)",
            homepage="https://github.com/agchung/Actualmed-COVID-chestxray-dataset",
            files=(
                RemoteFile(
                    f"{_GITHUB}/agchung/Actualmed-COVID-chestxray-dataset/tar.gz/"
                    "27240dd8dec9454bc97f9f3c0c432ef434de2517",
                    "Actualmed-COVID-chestxray-dataset-27240dd8.tar.gz",
                    1137032921,
                    commit="27240dd8dec9454bc97f9f3c0c432ef434de2517",
                ),
            ),
        ),
        Source(
            key="nih",
            title="NIH ChestX-ray14",
            people="Patients of the NIH Clinical Center, USA, imaged between 1992 and 2015. "
            "A random sample of adults is used, one image per patient",
            licence="No restrictions on use; credit the NIH Clinical Center",
            reference=(
                "Wang et al., ChestX-ray8: hospital-scale chest X-ray database and "
                "benchmarks, CVPR (2017)"
            ),
            homepage="https://nihcc.app.box.com/v/ChestXray-NIHCC",
            files=(
                RemoteFile(
                    f"{NIH_BASE}/Data_Entry_2017_v2020.csv",
                    "Data_Entry_2017_v2020.csv",
                    9003499,
                    sha256="dc1d2df67fdc1c5a7601d48699cda2b13dc2c4841488b4183dcf04884dbaca11",
                ),
            ),
        ),
    )
}


class IntegrityError(RuntimeError):
    """A downloaded file is not the file this project was built against."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_commit(path: Path) -> str | None:
    """The commit a GitHub source archive was generated from (it is stored in the tar header)."""
    with tarfile.open(path) as archive:
        comment = archive.pax_headers.get("comment")
    return comment or None


def verify(path: Path, remote: RemoteFile) -> None:
    """Raise unless the file on disk is the pinned one."""
    if not path.is_file():
        raise IntegrityError(f"{path} is missing")
    if remote.sha256 is not None:
        actual = sha256_of(path)
        if actual != remote.sha256:
            raise IntegrityError(f"{path}: SHA-256 is {actual}, expected {remote.sha256}")
    elif remote.commit is not None:
        actual_commit = archive_commit(path)
        if actual_commit != remote.commit:
            raise IntegrityError(f"{path}: made from commit {actual_commit}, not {remote.commit}")
    elif path.stat().st_size != remote.size:
        raise IntegrityError(f"{path}: {path.stat().st_size} bytes, expected {remote.size}")


def _download(remote: RemoteFile, target: Path) -> None:
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(remote.url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
        for block in iter(lambda: response.read(1 << 20), b""):
            out.write(block)
    partial.replace(target)


def fetch(source: Source, raw_dir: Path, *, log: bool = True) -> list[Path]:
    """Download the files of one source that are not there yet, and verify all of them."""
    folder = raw_dir / source.key
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for remote in source.files:
        target = folder / remote.name
        if not target.is_file():
            if log:
                print(f"  downloading {source.key}/{remote.name} ({remote.size / 1e6:,.0f} MB)")
            _download(remote, target)
        verify(target, remote)
        paths.append(target)
    return paths
