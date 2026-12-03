from pathlib import Path

import pytest
import yaml

from evirag.config import DEFAULT_CONFIG_PATH, ConfigError, load_config, parse_override


def _write(tmp_path: Path, mutate) -> Path:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    mutate(raw)
    out = tmp_path / "cfg.yaml"
    out.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return out


def test_default_config_loads():
    cfg = load_config(env={})
    assert cfg.retrieval.faiss_top_k == 20
    assert cfg.retrieval.rerank_top_n == 5
    assert cfg.generation.max_context_tokens == 512
    assert cfg.data.seed == 42
    assert cfg.data.coco_count + cfg.data.textvqa_count >= 1000
    assert cfg.models.clip == "openai/clip-vit-base-patch32"
    assert isinstance(cfg.gates.tau_retrieval, float)


def test_all_model_ids_present():
    cfg = load_config(env={})
    for name in ("clip", "itm", "caption", "vqa", "generator", "text_reranker", "nli"):
        assert "/" in getattr(cfg.models, name)


def test_home_from_env_and_fallback():
    cfg = load_config(env={"EVIRAG_HOME": "/content/drive/MyDrive/evirag"})
    assert cfg.paths.index_dir == Path("/content/drive/MyDrive/evirag") / "index"
    assert cfg.paths.local_data_dir == Path("/content/drive/MyDrive/evirag") / "data"

    cfg = load_config(env={})
    assert cfg.paths.home_dir == Path("artifacts")


def test_local_data_env_override():
    cfg = load_config(env={"EVIRAG_HOME": "/drive", "EVIRAG_LOCAL_DATA": "/content/data"})
    assert cfg.paths.local_data_dir == Path("/content/data")
    assert cfg.paths.data_dir == Path("/drive") / "data"


def test_overrides_mapping_and_strings():
    cfg = load_config(overrides={"gates.tau_retrieval": 0.25}, env={})
    assert cfg.gates.tau_retrieval == 0.25
    cfg = load_config(overrides=["retrieval.faiss_top_k=10", "eval.recall_ks=[1, 3]"], env={})
    assert cfg.retrieval.faiss_top_k == 10
    assert cfg.eval.recall_ks == [1, 3]


def test_override_unknown_key_rejected():
    with pytest.raises(ConfigError, match="does not exist"):
        load_config(overrides={"gates.tau_retrival": 0.3}, env={})


def test_parse_override_requires_equals():
    assert parse_override("a.b=true") == ("a.b", True)
    with pytest.raises(ConfigError):
        parse_override("a.b")


def test_unknown_key_in_file_rejected(tmp_path):
    path = _write(tmp_path, lambda r: r["gates"].update(tau_retrival=0.3))
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(path, env={})


def test_missing_key_rejected(tmp_path):
    path = _write(tmp_path, lambda r: r["models"].pop("nli"))
    with pytest.raises(ConfigError, match="missing keys"):
        load_config(path, env={})


@pytest.mark.parametrize(
    "override, message",
    [
        ({"gates.tau_retrieval": 1.5}, r"\[0, 1\]"),
        ({"retrieval.rerank_top_n": 30}, "rerank_top_n"),
        ({"runtime.device": "tpu"}, "runtime.device"),
        ({"runtime.blip_dtype": "int8"}, "blip_dtype"),
        ({"retrieval.faiss_top_k": "20"}, "expected int"),
        ({"runtime.batch_size": True}, "expected int"),
        ({"eval.recall_ks": [5, 1]}, "increasing"),
        ({"generation.max_new_tokens": 0}, "max_new_tokens"),
    ],
)
def test_invalid_values_rejected(override, message):
    with pytest.raises(ConfigError, match=message):
        load_config(overrides=override, env={})


def test_int_accepted_for_float():
    cfg = load_config(overrides={"gates.tau_retrieval": 0}, env={})
    assert cfg.gates.tau_retrieval == 0.0 and isinstance(cfg.gates.tau_retrieval, float)


def test_missing_file():
    with pytest.raises(ConfigError, match="not found"):
        load_config("does/not/exist.yaml")


def test_to_dict_roundtrip_keys():
    d = load_config(env={}).to_dict()
    assert set(d) == {
        "paths", "data", "models", "runtime", "retrieval", "evidence", "generation", "gates", "eval"
    }


def test_derived_paths():
    cfg = load_config(env={"EVIRAG_HOME": "/drive", "EVIRAG_LOCAL_DATA": "/content/data"})
    assert cfg.paths.downloads_dir == Path("/content/data") / "raw"
    assert cfg.paths.metadata_drive_path == Path("/drive") / "data" / "metadata.jsonl"
    assert cfg.paths.metadata_local_path == Path("/content/data") / "metadata.jsonl"
