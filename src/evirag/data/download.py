"""Download raw dataset archives with HTTP-range resume.

Usage (Colab):
    python -m evirag.data.download --config configs/default.yaml

Archives go to ``paths.downloads`` (fast local disk). A partially downloaded
file is kept as ``<name>.part`` and continued on the next run.
"""

from __future__ import annotations

import argparse
import logging
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from evirag.config import Config, add_config_arguments, config_from_args

log = logging.getLogger(__name__)

USER_AGENT = "evirag-vision/0.1 (dataset download)"
CHUNK = 1 << 20


def download(url: str, dest: Path, *, retries: int = 5, timeout: float = 60.0) -> Path:
    """Download ``url`` to ``dest`` unless it already exists. Resumes ``.part`` files."""
    dest = Path(dest)
    if dest.exists():
        log.info("already downloaded: %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    for attempt in range(1, retries + 1):
        try:
            _fetch(url, part, timeout)
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            if attempt == retries:
                raise
            wait = min(60, 2**attempt)
            log.warning("download error (%s), retry %d/%d in %ds", exc, attempt, retries, wait)
            time.sleep(wait)

    part.replace(dest)
    return dest


def _fetch(url: str, part: Path, timeout: float) -> None:
    pos = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if pos:
        headers["Range"] = f"bytes={pos}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and pos:  # range not satisfiable: file already complete
            return
        raise
    with resp:
        if pos and resp.status != 206:  # server ignored the range: start over
            pos = 0
        length = resp.headers.get("Content-Length")
        total = int(length) + pos if length is not None else None
        try:
            from tqdm.auto import tqdm

            bar = tqdm(total=total, initial=pos, unit="B", unit_scale=True, desc=part.name)
        except ImportError:  # pragma: no cover
            bar = None
        with open(part, "ab" if pos else "wb") as fh:
            while chunk := resp.read(CHUNK):
                fh.write(chunk)
                if bar is not None:
                    bar.update(len(chunk))
        if bar is not None:
            bar.close()
    if total is not None and part.stat().st_size != total:
        raise ConnectionError(f"incomplete download: {part.stat().st_size} of {total} bytes")


def archive_name(url: str) -> str:
    return url.rstrip("/").rsplit("/", 1)[-1]


def download_all(cfg: Config) -> dict[str, Path]:
    """Download every archive the selected datasets need. Returns name -> path.

    TextVQA: only the question JSON is downloaded. Its 7 GB image archive is read
    remotely with HTTP Range requests by ``prepare`` (only the selected images),
    unless the archive already exists in ``paths.downloads``.
    """
    out: dict[str, Path] = {}
    for key, url in (
        ("coco_annotations", cfg.data.coco_annotations_url),
        ("coco_images", cfg.data.coco_images_url),
    ):
        path = download(url, cfg.paths.downloads_dir / archive_name(url))
        if not zipfile.is_zipfile(path):
            path.unlink()
            raise RuntimeError(f"{path} is not a valid zip; deleted, run again")
        out[key] = path
    if cfg.data.include_textvqa:
        url = cfg.data.textvqa_json_url
        out["textvqa_json"] = download(url, cfg.paths.downloads_dir / archive_name(url))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for key, path in download_all(config_from_args(args)).items():
        print(f"{key}: {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
