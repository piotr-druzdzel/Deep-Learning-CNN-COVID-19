from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from covid_cxr import remote_zip


class LocalRanges:
    """Serves byte ranges of a local file and counts the requests, like a web server would."""

    def __init__(self, path: Path) -> None:
        self.data = path.read_bytes()
        self.requests: list[tuple[int, int]] = []

    def __call__(self, first: int, last: int) -> bytes:
        assert 0 <= first <= last < len(self.data), "a range outside the file"
        self.requests.append((first, last))
        return self.data[first : last + 1]

    @property
    def size(self) -> int:
        return len(self.data)


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    path = tmp_path / "images.zip"
    with zipfile.ZipFile(path, "w") as file:
        file.writestr("images/a.png", b"A" * 5000, compress_type=zipfile.ZIP_DEFLATED)
        file.writestr("images/b.png", bytes(range(256)) * 40, compress_type=zipfile.ZIP_STORED)
        file.writestr("images/", b"")
        with file.open("images/c.png", "w", force_zip64=True) as member:  # a longer header
            member.write(b"zip64 " * 300)
    return path


def test_the_table_of_contents_matches_the_archive(archive: Path) -> None:
    server = LocalRanges(archive)

    members = remote_zip.list_members(server, server.size)

    assert sorted(members) == ["images/a.png", "images/b.png", "images/c.png"]
    assert members["images/a.png"].size == 5000
    assert members["images/a.png"].method == zipfile.ZIP_DEFLATED
    assert members["images/b.png"].method == zipfile.ZIP_STORED


def test_every_member_is_read_back_exactly(archive: Path) -> None:
    server = LocalRanges(archive)
    members = remote_zip.list_members(server, server.size)

    with zipfile.ZipFile(archive) as local:
        for name, member in members.items():
            assert remote_zip.read_member(server, member, server.size) == local.read(name)


def test_one_member_costs_one_request(archive: Path) -> None:
    server = LocalRanges(archive)
    members = remote_zip.list_members(server, server.size)
    server.requests.clear()

    remote_zip.read_member(server, members["images/b.png"], server.size)

    assert len(server.requests) == 1


def test_damaged_data_is_noticed(archive: Path) -> None:
    server = LocalRanges(archive)
    member = remote_zip.list_members(server, server.size)["images/b.png"]
    start = member.header_offset + 60
    server.data = server.data[:start] + b"\x00" * 50 + server.data[start + 50 :]

    with pytest.raises(remote_zip.RemoteZipError, match="checksum"):
        remote_zip.read_member(server, member, server.size)


def test_a_wrong_offset_is_noticed(archive: Path) -> None:
    server = LocalRanges(archive)
    member = remote_zip.list_members(server, server.size)["images/a.png"]
    moved = remote_zip.Member(
        member.name,
        member.header_offset + 3,
        member.compressed_size,
        member.size,
        member.method,
        member.crc,
    )

    with pytest.raises(remote_zip.RemoteZipError, match="no zip entry"):
        remote_zip.read_member(server, moved, server.size)
