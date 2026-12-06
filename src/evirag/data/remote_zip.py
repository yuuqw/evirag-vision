"""Read members of a remote zip with HTTP Range requests (no full download).

The TextVQA train/val image archive is ~7 GB but only ``textvqa_count`` (300)
images are needed. ``zipfile`` only needs a seekable file object, so reading
the central directory plus the selected members costs a few MB.
"""

from __future__ import annotations

import io
import logging
import time
import urllib.error
import urllib.request

from evirag.data.download import USER_AGENT

log = logging.getLogger(__name__)


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP. The server must support ``Range``."""

    def __init__(self, url: str, *, timeout: float = 60.0, retries: int = 5):
        self.url, self.timeout, self.retries = url, timeout, retries
        self.pos = 0
        self.requests = 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            self.size = int(resp.headers["Content-Length"])
            if resp.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise OSError(f"{url} does not advertise HTTP range support")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def readinto(self, buffer) -> int:
        if self.pos >= self.size or len(buffer) == 0:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        chunk = self._get(self.pos, end)
        n = len(chunk)
        buffer[:n] = chunk
        self.pos += n
        return n

    def _get(self, start: int, end: int) -> bytes:
        headers = {"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"}
        for attempt in range(1, self.retries + 1):
            try:
                req = urllib.request.Request(self.url, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    if resp.status != 206:
                        raise OSError(f"server ignored the Range header (status {resp.status})")
                    data = resp.read()
                self.requests += 1
                if len(data) != end - start + 1:
                    raise ConnectionError(f"short range read: {len(data)} of {end - start + 1} bytes")
                return data
            except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
                if attempt == self.retries:
                    raise
                wait = min(30, 2**attempt)
                log.warning("range read error (%s), retry %d/%d in %ds", exc, attempt, self.retries, wait)
                time.sleep(wait)
        raise AssertionError("unreachable")  # pragma: no cover


def open_remote_zip(url: str, buffer_size: int = 1 << 20):
    """``zipfile.ZipFile`` over HTTP. Close it when done."""
    import zipfile

    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=buffer_size))
