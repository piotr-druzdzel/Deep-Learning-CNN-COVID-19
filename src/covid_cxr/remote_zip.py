"""Read single files out of a large zip on a web server, without downloading the zip.

The NIH collection is 45 GB in twelve zip files, and this project needs a random sample of a few
thousand images from it. A zip file ends with a table of contents, so it is enough to read that
table and then ask the server for the byte ranges of the wanted images (HTTP range requests).
"""

from __future__ import annotations

import io
import struct
import urllib.request
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass

# (first byte, last byte inclusive) -> the bytes in between
RangeReader = Callable[[int, int], bytes]

_LOCAL_HEADER = struct.Struct("<4s5H3L2H")  # 30 bytes; the last two fields: name and extra length
_LOCAL_SIGNATURE = b"PK\x03\x04"
_TAIL = 8 << 20  # read this much of the end at once; the table of contents fits in it
_EXTRA_GUESS = 256


class RemoteZipError(RuntimeError):
    pass


@dataclass(frozen=True)
class Member:
    """Where one file sits inside the zip."""

    name: str
    header_offset: int
    compressed_size: int
    size: int
    method: int  # 0 = stored, 8 = deflated
    crc: int


def http_range_reader(
    url: str, *, user_agent: str = "covid-cxr", timeout: float = 60
) -> RangeReader:
    def read(first: int, last: int) -> bytes:
        request = urllib.request.Request(
            url, headers={"User-Agent": user_agent, "Range": f"bytes={first}-{last}"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 206:
                raise RemoteZipError(f"{url}: the server ignored the range request")
            data: bytes = response.read()
        if len(data) != last - first + 1:
            raise RemoteZipError(f"{url}: asked for {last - first + 1} bytes, got {len(data)}")
        return data

    return read


def http_size(url: str, *, user_agent: str = "covid-cxr", timeout: float = 60) -> int:
    """The size of the remote file, taken from a one-byte range request."""
    request = urllib.request.Request(url, headers={"User-Agent": user_agent, "Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content_range = response.headers.get("Content-Range", "")
    try:
        return int(content_range.rsplit("/", 1)[1])
    except (IndexError, ValueError) as error:
        raise RemoteZipError(f"{url}: no usable Content-Range header") from error


class _RangeFile(io.RawIOBase):
    """Just enough of a file for ``zipfile`` to read the table of contents through it."""

    def __init__(self, read: RangeReader, size: int) -> None:
        self._read, self._size, self._position = read, size, 0
        self._tail_start = max(0, size - _TAIL)
        self._tail = read(self._tail_start, size - 1) if size else b""

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self._size}[whence]
        self._position = max(0, base + offset)
        return self._position

    def read(self, count: int | None = -1) -> bytes:
        if count is None or count < 0:
            count = self._size - self._position
        count = max(0, min(count, self._size - self._position))
        if count == 0:
            return b""
        first = self._position
        self._position += count
        if first >= self._tail_start:
            start = first - self._tail_start
            return self._tail[start : start + count]
        return self._read(first, first + count - 1)


def list_members(read: RangeReader, size: int) -> dict[str, Member]:
    """The table of contents of a remote zip: one or two requests, however large the zip is."""
    with zipfile.ZipFile(_RangeFile(read, size)) as archive:
        return {
            info.filename: Member(
                name=info.filename,
                header_offset=info.header_offset,
                compressed_size=info.compress_size,
                size=info.file_size,
                method=info.compress_type,
                crc=info.CRC,
            )
            for info in archive.infolist()
            if not info.is_dir()
        }


def read_member(read: RangeReader, member: Member, size: int) -> bytes:
    """Fetch and unpack one file out of a remote zip of ``size`` bytes. Normally one request."""
    name_length = len(member.name.encode())
    first = member.header_offset
    wanted = _LOCAL_HEADER.size + name_length + _EXTRA_GUESS + member.compressed_size
    chunk = read(first, min(first + wanted, size) - 1)
    fields = _LOCAL_HEADER.unpack_from(chunk)
    if fields[0] != _LOCAL_SIGNATURE:
        raise RemoteZipError(f"{member.name}: no zip entry at offset {first}")
    start = _LOCAL_HEADER.size + fields[9] + fields[10]
    end = start + member.compressed_size
    if end > len(chunk):  # an unusually long extra field
        chunk += read(first + len(chunk), first + end - 1)
    data = chunk[start:end]
    if member.method == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -zlib.MAX_WBITS)
    elif member.method != zipfile.ZIP_STORED:
        raise RemoteZipError(f"{member.name}: unsupported compression method {member.method}")
    if len(data) != member.size or zlib.crc32(data) != member.crc:
        raise RemoteZipError(f"{member.name}: the unpacked data fails its checksum")
    return data
