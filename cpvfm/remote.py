"""Read single files from a remote zip archive with HTTP range requests.

The BBBC021 server answers range requests (HTTP 206), so a field's three TIFFs can be fetched
without downloading the 0.8 GB plate archive. `zipfile` only needs a seekable file object.
"""
from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import requests

BBBC021_BASE = "https://data.broadinstitute.org/bbbc/BBBC021"


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file; each read is one range request."""

    def __init__(self, url: str, session: requests.Session | None = None, retries: int = 5):
        self.url, self.pos, self.retries = url, 0, retries
        self.s = session or requests.Session()
        r = self.s.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        hdr = {"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        for k in range(self.retries):
            try:
                r = self.s.get(self.url, headers=hdr, timeout=120)
                if r.status_code == 206 and len(r.content) == n:
                    break
            except requests.RequestException:
                pass
            time.sleep(2 ** k)
        else:
            raise IOError(f"range request failed: {self.url} {hdr['Range']}")
        b[:n] = r.content
        self.pos += n
        return n


def open_remote_zip(url: str, buffer: int = 4 << 20) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=buffer))


def fetch_plate_files(plate: str, names: list[str], out_dir: str | Path,
                      base: str = BBBC021_BASE) -> int:
    """Extract the listed TIFF basenames of one BBBC021 plate into out_dir/<plate>/.
    Files already present are skipped. Returns the number of files written."""
    out = Path(out_dir) / plate
    out.mkdir(parents=True, exist_ok=True)
    todo = {n for n in names if not (out / n).exists()}
    if not todo:
        return 0
    zf = open_remote_zip(f"{base}/BBBC021_v1_images_{plate}.zip")
    by_base = {Path(i.filename).name: i for i in zf.infolist() if not i.is_dir()}
    missing = todo - set(by_base)
    if missing:
        raise FileNotFoundError(f"{plate}: {len(missing)} files not in archive, e.g. {sorted(missing)[:2]}")
    written = 0
    for name in sorted(todo, key=lambda n: by_base[n].header_offset):  # sequential reads
        tmp = out / (name + ".part")
        with zf.open(by_base[name]) as src, open(tmp, "wb") as dst:
            dst.write(src.read())
        tmp.replace(out / name)
        written += 1
    return written
