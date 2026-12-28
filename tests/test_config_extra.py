"""Extra tests for mempalace.config to cover remaining gaps."""

import json
import os

import pytest

from mempalace.config import MempalaceConfig


def test_config_bad_json(tmp_path):
    """Bad JSON in config file falls back to empty."""
    (tmp_path / "config.json").write_text("not json", encoding="utf-8")
    cfg = MempalaceConfig(config_dir=str(tmp_path))
    assert cfg.palace_path  # still returns default


def test_people_map_from_file(tmp_path):
    (tmp_path / "people_map.json").write_text(json.dumps({"bob": "Robert"}), encoding="utf-8")
    cfg = MempalaceConfig(config_dir=str(tmp_path))
    assert cfg.people_map == {"bob": "Robert"}


def test_people_map_bad_json(tmp_path):
    (tmp_path / "people_map.json").write_text("bad", encoding="utf-8")
    cfg = MempalaceConfig(config_dir=str(tmp_path))
    assert cfg.people_map == {}


def test_people_map_missing(tmp_path):
    cfg = MempalaceConfig(config_dir=str(tmp_path))
    assert cfg.people_map == {}


def test_extension_and_entity_config(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "readable_extensions": ["mem", ".TID"],
                "entity_patterns": [{"name": "lar-address", "regex": r"lar:///[a-z0-9./-]+"}],
                "entity_max": 7,
                "entity_max_len": 90,
            }
        ),
        encoding="utf-8",
    )

    cfg = MempalaceConfig(config_dir=str(tmp_path))

    assert cfg.readable_extensions == [".mem", ".tid"]
    assert [(name, pattern.pattern) for name, pattern in cfg.entity_patterns] == [
        ("lar-address", r"lar:///[a-z0-9./-]+")
    ]
    assert cfg.entity_max == 7
    assert cfg.entity_max_len == 90


def test_readable_extensions_preserves_wildcard(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"readable_extensions": ["*"]}), encoding="utf-8"
    )

    assert MempalaceConfig(config_dir=str(tmp_path)).readable_extensions == ["*"]


def test_entity_max_len_defaults_to_64(tmp_path):
    assert MempalaceConfig(config_dir=str(tmp_path)).entity_max_len == 64


def test_convo_rooms_default_to_builtin_and_accept_config(tmp_path):
    assert MempalaceConfig(config_dir=str(tmp_path)).convo_rooms is None
    assert MempalaceConfig(config_dir=str(tmp_path)).convo_tunnels is False
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "convo_rooms": [{"name": "garden", "keywords": ["Orchid"]}],
                "convo_tunnels": True,
            }
        ),
        encoding="utf-8",
    )

    assert MempalaceConfig(config_dir=str(tmp_path)).convo_rooms == {"garden": ["orchid"]}
    assert MempalaceConfig(config_dir=str(tmp_path)).convo_tunnels is True


def test_bad_entity_regex_names_pattern_at_config_load(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"entity_patterns": [{"name": "broken-route", "regex": "["}]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="broken-route"):
        MempalaceConfig(config_dir=str(tmp_path))


def test_hall_keywords_default(tmp_path):
    cfg = MempalaceConfig(config_dir=str(tmp_path))
    assert isinstance(cfg.hall_keywords, dict)
    assert "technical" in cfg.hall_keywords


def test_init_idempotent(tmp_path):
    cfg = MempalaceConfig(config_dir=str(tmp_path))
    cfg.init()
    (tmp_path / "config.json").write_text('{"palace_path": "/edited"}', encoding="utf-8")
    cfg.init()  # second call should not overwrite
    with open(tmp_path / "config.json") as f:
        data = json.load(f)
    assert data == {"palace_path": "/edited"}


def test_save_people_map(tmp_path):
    cfg = MempalaceConfig(config_dir=str(tmp_path))
    result = cfg.save_people_map({"alice": "Alice Smith"})
    assert result.exists()
    with open(result) as f:
        data = json.load(f)
    assert data["alice"] == "Alice Smith"


def test_env_mempal_palace_path(tmp_path):
    """MEMPAL_PALACE_PATH (legacy) should also work."""
    os.environ.pop("MEMPALACE_PALACE_PATH", None)
    raw = "/legacy/path"
    os.environ["MEMPAL_PALACE_PATH"] = raw
    try:
        cfg = MempalaceConfig(config_dir=str(tmp_path))
        # palace_path is normalized via abspath + expanduser — compare
        # against the normalized form so the test is portable between
        # POSIX (no-op) and Windows (prepends current drive letter).
        assert cfg.palace_path == os.path.abspath(os.path.expanduser(raw))
    finally:
        del os.environ["MEMPAL_PALACE_PATH"]


def test_collection_name_from_config(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"collection_name": "custom_col"}), encoding="utf-8"
    )
    cfg = MempalaceConfig(config_dir=str(tmp_path))
    assert cfg.collection_name == "custom_col"
