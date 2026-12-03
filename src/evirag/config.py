"""Typed, validated loader for ``configs/default.yaml``.

All model names and thresholds used anywhere in the package come from here.
Unknown keys, wrong types and out-of-range values fail loudly at load time so a
typo in the YAML cannot silently fall back to a default.
"""

from __future__ import annotations

import dataclasses
import os
import types
import typing
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"

ENV_HOME = "EVIRAG_HOME"
ENV_LOCAL_DATA = "EVIRAG_LOCAL_DATA"
DEFAULT_HOME = "artifacts"

_DEVICES = ("auto", "cuda", "cpu")
_DTYPES = ("float16", "bfloat16", "float32")


class ConfigError(ValueError):
    """Raised when the configuration file is malformed or inconsistent."""


# --------------------------------------------------------------------------- sections


@dataclass(frozen=True)
class PathsConfig:
    home: str
    data: str
    index: str
    cache: str
    results: str
    local_data: str
    downloads: str

    @property
    def downloads_dir(self) -> Path:
        return Path(self.downloads)

    @property
    def metadata_drive_path(self) -> Path:
        """Canonical metadata.jsonl (persistent, on Drive)."""
        return self.data_dir / "metadata.jsonl"

    @property
    def metadata_local_path(self) -> Path:
        """Working copy next to the unzipped images (fast local disk)."""
        return self.local_data_dir / "metadata.jsonl"

    @property
    def images_bundle_path(self) -> Path:
        """Zip of the selected images kept on Drive, restored on each new session."""
        return self.data_dir / "images_selected.zip"

    @property
    def home_dir(self) -> Path:
        return Path(self.home)

    @property
    def data_dir(self) -> Path:
        return self.home_dir / self.data

    @property
    def index_dir(self) -> Path:
        return self.home_dir / self.index

    @property
    def cache_dir(self) -> Path:
        return self.home_dir / self.cache

    @property
    def results_dir(self) -> Path:
        return self.home_dir / self.results

    @property
    def local_data_dir(self) -> Path:
        return Path(self.local_data)


@dataclass(frozen=True)
class DataConfig:
    include_textvqa: bool
    seed: int
    coco_count: int
    textvqa_count: int
    coco_images_url: str
    coco_annotations_url: str
    textvqa_json_url: str
    textvqa_images_url: str
    textvqa_license: str

    def __post_init__(self) -> None:
        if self.coco_count < 0 or self.textvqa_count < 0:
            raise ConfigError("data: image counts must be >= 0")


@dataclass(frozen=True)
class ModelsConfig:
    clip: str
    itm: str
    caption: str
    vqa: str
    generator: str
    text_reranker: str
    nli: str
    ocr_languages: list[str]


@dataclass(frozen=True)
class RuntimeConfig:
    device: str
    blip_dtype: str
    generator_dtype: str
    batch_size: int

    def __post_init__(self) -> None:
        if self.device not in _DEVICES:
            raise ConfigError(f"runtime.device must be one of {_DEVICES}, got {self.device!r}")
        for name in ("blip_dtype", "generator_dtype"):
            if getattr(self, name) not in _DTYPES:
                raise ConfigError(f"runtime.{name} must be one of {_DTYPES}")
        if self.batch_size < 1:
            raise ConfigError("runtime.batch_size must be >= 1")


@dataclass(frozen=True)
class RetrievalConfig:
    faiss_top_k: int
    rerank_top_n: int

    def __post_init__(self) -> None:
        if not 1 <= self.rerank_top_n <= self.faiss_top_k:
            raise ConfigError("retrieval: need 1 <= rerank_top_n <= faiss_top_k")


@dataclass(frozen=True)
class EvidenceConfig:
    caption_max_new_tokens: int
    caption_num_beams: int
    vqa_max_new_tokens: int
    min_itm: float

    def __post_init__(self) -> None:
        for name in ("caption_max_new_tokens", "caption_num_beams", "vqa_max_new_tokens"):
            if getattr(self, name) < 1:
                raise ConfigError(f"evidence.{name} must be >= 1")
        if not 0.0 <= self.min_itm <= 1.0:
            raise ConfigError("evidence.min_itm must be in [0, 1]")


@dataclass(frozen=True)
class GenerationConfig:
    max_context_tokens: int
    max_new_tokens: int
    num_beams: int
    insufficient_token: str

    def __post_init__(self) -> None:
        for name in ("max_context_tokens", "max_new_tokens", "num_beams"):
            if getattr(self, name) < 1:
                raise ConfigError(f"generation.{name} must be >= 1")
        if not self.insufficient_token.strip():
            raise ConfigError("generation.insufficient_token must be non-empty")


@dataclass(frozen=True)
class GatesConfig:
    tau_retrieval: float
    nli_entailment_min: float
    contradiction_min: float

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if not 0.0 <= value <= 1.0:
                raise ConfigError(f"gates.{f.name} must be in [0, 1], got {value}")


@dataclass(frozen=True)
class EvalConfig:
    recall_ks: list[int]
    latency_warmup: int

    def __post_init__(self) -> None:
        if not self.recall_ks or any(k < 1 for k in self.recall_ks):
            raise ConfigError("eval.recall_ks must be a non-empty list of positive ints")
        if list(self.recall_ks) != sorted(set(self.recall_ks)):
            raise ConfigError("eval.recall_ks must be strictly increasing")
        if self.latency_warmup < 0:
            raise ConfigError("eval.latency_warmup must be >= 0")


@dataclass(frozen=True)
class Config:
    paths: PathsConfig
    data: DataConfig
    models: ModelsConfig
    runtime: RuntimeConfig
    retrieval: RetrievalConfig
    evidence: EvidenceConfig
    generation: GenerationConfig
    gates: GatesConfig
    eval: EvalConfig

    def to_dict(self) -> dict[str, Any]:
        """Plain dict, e.g. to store next to results for reproducibility."""
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------- loading


def load_config(
    path: str | os.PathLike[str] | None = None,
    overrides: Mapping[str, Any] | Iterable[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> Config:
    """Load and validate a YAML config.

    Args:
        path: YAML file; defaults to ``configs/default.yaml`` in the repo.
        overrides: dotted-key overrides, either a mapping
            (``{"gates.tau_retrieval": 0.3}``) or CLI-style strings
            (``["gates.tau_retrieval=0.3"]``). Keys must already exist.
        env: environment used to resolve null paths; defaults to ``os.environ``.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    try:
        with open(cfg_path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {cfg_path}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{cfg_path}: top level must be a mapping")

    if overrides:
        pairs = (
            overrides.items()
            if isinstance(overrides, Mapping)
            else (parse_override(item) for item in overrides)
        )
        for key, value in pairs:
            _set_dotted(raw, key, value)

    _resolve_paths(raw, os.environ if env is None else env)
    return _build(Config, raw, "config")


def parse_override(item: str) -> tuple[str, Any]:
    """Parse ``"a.b=value"``; the value is parsed as YAML (numbers, bools, lists)."""
    key, sep, value = item.partition("=")
    if not sep or not key.strip():
        raise ConfigError(f"override must look like key.path=value, got {item!r}")
    return key.strip(), yaml.safe_load(value)


def _set_dotted(raw: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    node: Any = raw
    for depth, part in enumerate(parts):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"override key does not exist: {'.'.join(parts[: depth + 1])}")
        if depth == len(parts) - 1:
            node[part] = value
        else:
            node = node[part]


def _resolve_paths(raw: dict[str, Any], env: Mapping[str, str]) -> None:
    paths = raw.get("paths")
    if not isinstance(paths, dict):
        return  # _build reports the error
    if paths.get("home") is None:
        paths["home"] = env.get(ENV_HOME) or DEFAULT_HOME
    if paths.get("local_data") is None:
        paths["local_data"] = env.get(ENV_LOCAL_DATA) or str(
            Path(paths["home"]) / str(paths.get("data", "data"))
        )
    if paths.get("downloads") is None:
        paths["downloads"] = str(Path(paths["local_data"]) / "raw")


def add_config_arguments(parser: Any) -> None:
    """Standard ``--config`` / ``--set key=value`` options for every CLI."""
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="YAML config file")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set gates.tau_retrieval=0.3 (repeatable)",
    )


def config_from_args(args: Any) -> Config:
    return load_config(args.config, overrides=args.overrides)


_T = typing.TypeVar("_T")


def _build(cls: type[_T], raw: Any, where: str) -> _T:
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{where}: expected a mapping, got {type(raw).__name__}")
    fields = dataclasses.fields(cls)  # type: ignore[arg-type]
    hints = typing.get_type_hints(cls)
    names = {f.name for f in fields}

    unknown = sorted(set(raw) - names)
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}")
    missing = sorted(names - set(raw))
    if missing:
        raise ConfigError(f"{where}: missing keys {missing}")

    kwargs = {}
    for f in fields:
        hint = hints[f.name]
        sub = f"{where}.{f.name}"
        if dataclasses.is_dataclass(hint):
            kwargs[f.name] = _build(hint, raw[f.name], sub)
        else:
            kwargs[f.name] = _coerce(raw[f.name], hint, sub)
    return cls(**kwargs)


def _coerce(value: Any, hint: Any, where: str) -> Any:
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        for option in typing.get_args(hint):
            if option is type(None):
                if value is None:
                    return None
                continue
            try:
                return _coerce(value, option, where)
            except ConfigError:
                continue
        raise ConfigError(f"{where}: {value!r} does not match {hint}")
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {type(value).__name__}")
        (item_hint,) = typing.get_args(hint)
        return [_coerce(v, item_hint, f"{where}[{i}]") for i, v in enumerate(value)]
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected bool, got {value!r}")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected int, got {value!r}")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected number, got {value!r}")
        return float(value)
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected string, got {value!r}")
        return value
    raise ConfigError(f"{where}: unsupported type {hint}")  # pragma: no cover
