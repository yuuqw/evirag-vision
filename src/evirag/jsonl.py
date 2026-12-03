"""JSONL helpers with resume support for long-running batch jobs.

Long Colab steps append one record per line and flush after every batch; on a
restart ``load_done_ids`` tells the job which items to skip. A trailing
half-written line (session killed mid-write) is ignored rather than crashing.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def read_jsonl(path: str | os.PathLike[str], *, skip_partial_last: bool = True) -> Iterator[dict[str, Any]]:
    """Yield records. A malformed *last* line is skipped if ``skip_partial_last``."""
    with open(path, encoding="utf-8") as fh:
        lines = fh.readlines()
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            if skip_partial_last and lineno == len(lines):
                return
            raise ValueError(f"{path}:{lineno}: invalid JSON line") from None


def write_jsonl(path: str | os.PathLike[str], records: Iterable[dict[str, Any]]) -> int:
    """Atomically (re)write a whole JSONL file. Returns the number of records."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def append_jsonl(path: str | os.PathLike[str], records: Iterable[dict[str, Any]]) -> int:
    """Append a batch and fsync, so a finished batch survives a disconnect."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _drop_partial_tail(path)
    n = 0
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
        fh.flush()
        os.fsync(fh.fileno())
    return n


def load_done_ids(path: str | os.PathLike[str], key: str) -> set[str]:
    """IDs already written to ``path`` (empty set if the file does not exist)."""
    if not Path(path).exists():
        return set()
    return {rec[key] for rec in read_jsonl(path) if key in rec}


def _drop_partial_tail(path: Path) -> None:
    """Truncate an unterminated last line left by an interrupted write."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as fh:
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) == b"\n":
            return
        fh.seek(0)
        data = fh.read()
        cut = data.rfind(b"\n") + 1  # 0 if there is no complete line at all
        fh.truncate(cut)
