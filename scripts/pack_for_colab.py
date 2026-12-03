"""Zip the code (no data, no venv) for uploading to Google Drive.

    python scripts/pack_for_colab.py            -> dist/evirag-vision.zip

Upload the zip to ``MyDrive/evirag/evirag-vision.zip``; the notebooks unzip it
into /content/evirag-vision. Uses `git ls-files` so .gitignore is respected.
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "evirag-vision.zip"


def tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT, check=True, capture_output=True,
    ).stdout
    return sorted({p for p in out.decode("utf-8").split("\0") if p})


def main() -> None:
    files = [f for f in tracked_files() if (ROOT / f).is_file()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            zf.write(ROOT / rel, arcname=rel)
    print(f"{OUT} ({len(files)} files, {OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    sys.exit(main())
