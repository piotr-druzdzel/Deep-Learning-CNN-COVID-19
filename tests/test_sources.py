from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from conftest import COMMIT, source_archive
from covid_cxr import sources


def test_every_file_is_pinned_and_served_over_https() -> None:
    names = set()
    for source in sources.SOURCES.values():
        assert source.licence and source.reference and source.homepage.startswith("https://")
        for remote in source.files:
            assert remote.url.startswith("https://")
            assert (remote.sha256 is None) != (remote.commit is None), remote.name
            assert remote.size > 0
            names.add((source.key, remote.name))
    assert len(names) == sum(len(source.files) for source in sources.SOURCES.values())


def test_github_archives_are_pinned_by_the_commit_in_their_url() -> None:
    for source in sources.SOURCES.values():
        for remote in source.files:
            if remote.commit:
                assert remote.url.endswith(remote.commit)


def test_a_file_with_the_right_checksum_passes_and_a_changed_one_does_not(tmp_path: Path) -> None:
    path = tmp_path / "data.bin"
    path.write_bytes(b"x-ray")
    remote = sources.RemoteFile(
        "https://example.org/data.bin", "data.bin", 5, sha256=hashlib.sha256(b"x-ray").hexdigest()
    )

    sources.verify(path, remote)
    path.write_bytes(b"x-rai")
    with pytest.raises(sources.IntegrityError, match="SHA-256"):
        sources.verify(path, remote)


def test_a_source_archive_is_checked_against_its_commit(tmp_path: Path) -> None:
    path = tmp_path / "repository.tar.gz"
    source_archive(path, {"README.md": b"hello"})
    good = sources.RemoteFile(
        "https://example.org/x", path.name, path.stat().st_size, commit=COMMIT
    )
    other = sources.RemoteFile(
        "https://example.org/x", path.name, path.stat().st_size, commit="f" * 40
    )

    assert sources.archive_commit(path) == COMMIT
    sources.verify(path, good)
    with pytest.raises(sources.IntegrityError, match="commit"):
        sources.verify(path, other)


def test_a_missing_file_is_an_integrity_error(tmp_path: Path) -> None:
    remote = sources.RemoteFile("https://example.org/x", "x", 1, sha256="0" * 64)

    with pytest.raises(sources.IntegrityError, match="missing"):
        sources.verify(tmp_path / "x", remote)


def test_fetch_leaves_verified_files_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"already here"
    remote = sources.RemoteFile(
        "https://example.org/f", "f.bin", len(payload), sha256=hashlib.sha256(payload).hexdigest()
    )
    source = sources.Source(
        "demo", "Demo", "nobody", "CC0", "none", "https://example.org", (remote,)
    )
    (tmp_path / "demo").mkdir()
    (tmp_path / "demo" / "f.bin").write_bytes(payload)
    monkeypatch.setattr(sources, "_download", lambda *_: pytest.fail("must not download"))

    assert sources.fetch(source, tmp_path, log=False) == [tmp_path / "demo" / "f.bin"]
