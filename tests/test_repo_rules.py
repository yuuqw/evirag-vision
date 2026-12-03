"""Guards for repo-level rules from CLAUDE.md."""

import re
import subprocess
import sys

from evirag.config import REPO_ROOT

FORBIDDEN_REQUIREMENTS = {"torch", "torchvision", "torchaudio", "numpy"}


def _requirement_names(path):
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.add(re.split(r"[<>=!~\[; ]", line, maxsplit=1)[0].lower())
    return names


def test_requirements_do_not_reinstall_colab_torch_or_numpy():
    names = _requirement_names(REPO_ROOT / "requirements.txt")
    assert not names & FORBIDDEN_REQUIREMENTS


def test_no_transformers_pipeline_usage():
    """Transformers 5.x removed the pipelines we need: call model classes directly."""
    offenders = []
    for py in (REPO_ROOT / "src").rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        if re.search(r"from\s+transformers\s+import[^\n]*\bpipeline\b|transformers\.pipeline\s*\(", text):
            offenders.append(str(py))
    assert not offenders


def test_package_imports_without_ml_libraries():
    """Core modules must import on a CPU dev box without torch/transformers."""
    code = (
        "import sys, evirag.config, evirag.schemas, evirag.jsonl;"
        "bad = {'torch', 'transformers', 'faiss'} & set(sys.modules);"
        "sys.exit(1 if bad else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
