from pathlib import Path

import pytest

from devlm.config import Config, ConfigError, config_from_dict, config_to_dict, load_config, save_config, validate

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def test_defaults_are_valid():
    assert validate(Config()).run_name == "first-child"


def test_repository_config_file_loads():
    cfg = load_config(REPO_CONFIG)
    assert cfg.child.model_name == "roneneldan/TinyStories-33M"
    assert cfg.world.arrival_days == (8, 16, 24)
    assert isinstance(cfg.sleep.learning_rate, float)


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError, match="Unknown key"):
        config_from_dict({"sleep": {"epochz": 3}})


def test_wrong_type_is_rejected():
    with pytest.raises(ConfigError, match="must be an integer"):
        config_from_dict({"sleep": {"epochs": "three"}})


def test_bool_is_not_accepted_as_int():
    with pytest.raises(ConfigError):
        config_from_dict({"sleep": {"epochs": True}})


def test_int_is_coerced_to_float():
    assert config_from_dict({"sleep": {"learning_rate": 1}}).sleep.learning_rate == 1.0


def test_all_invalid_values_are_reported_together():
    with pytest.raises(ConfigError) as info:
        config_from_dict({"sleep": {"train_mode": "dream"}, "teacher": {"backend": "owl"}})
    assert "train_mode" in str(info.value) and "backend" in str(info.value)


@pytest.mark.parametrize("name", ["../escape", "a/b", "", "x" * 65])
def test_unsafe_run_names_are_rejected(name):
    with pytest.raises(ConfigError, match="run_name"):
        config_from_dict({"run_name": name})


def test_growth_only_requires_growth():
    with pytest.raises(ConfigError, match="growth_only"):
        config_from_dict({"sleep": {"train_mode": "growth_only"}, "growth": {"enabled": False}})


def test_missing_file_gives_clear_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_invalid_yaml_gives_clear_error(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("sleep: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(path)


def test_save_and_reload_round_trip(tmp_path):
    cfg = config_from_dict({"probes": {"metacog_lags": [2, 4]}})
    path = tmp_path / "c.yaml"
    save_config(cfg, path)
    assert load_config(path) == cfg
    assert config_to_dict(cfg)["probes"]["metacog_lags"] == [2, 4]


def test_scenes_per_day_must_not_be_negative(tmp_path):
    from conftest import small_config_dict
    data = small_config_dict(tmp_path)
    data["world"]["scenes_per_day"] = -1
    with pytest.raises(ConfigError):
        config_from_dict(data)


@pytest.mark.parametrize("count", [1, 5])
def test_control_facts_need_at_least_six_or_none(count):
    with pytest.raises(ConfigError, match="control_facts"):
        config_from_dict({"world": {"control_facts": count}})


def test_control_facts_zero_disables_controls():
    assert config_from_dict({"world": {"control_facts": 0}}).world.control_facts == 0


def test_snapshots_are_kept_every_fifth_day_by_default():
    assert Config().snapshots.keep_every == 5 and load_config(REPO_CONFIG).snapshots.keep_every == 5


@pytest.mark.parametrize("url", ["", "localhost:11434", "ftp://host", "http://", "not a url", "http:// spaced"])
def test_ollama_url_must_be_an_http_address(url):
    with pytest.raises(ConfigError, match="ollama_url"):
        config_from_dict({"teacher": {"ollama_url": url}})


@pytest.mark.parametrize("url", ["http://localhost:11434", "https://ollama.example.org/", "http://10.0.0.5:11434"])
def test_ollama_url_accepts_http_addresses(url):
    assert config_from_dict({"teacher": {"ollama_url": url}}).teacher.ollama_url == url


@pytest.mark.parametrize("device", ["tpu", "cuda:", "cuda:x", "gpu", ""])
def test_child_device_must_be_a_known_device(device):
    with pytest.raises(ConfigError, match="child.device"):
        config_from_dict({"child": {"device": device}})


@pytest.mark.parametrize("device", ["auto", "cpu", "cuda", "cuda:1", "mps"])
def test_child_device_accepts_known_devices(device):
    assert config_from_dict({"child": {"device": device}}).child.device == device


def test_teacher_model_names_must_not_be_blank():
    with pytest.raises(ConfigError, match="teacher.model"):
        config_from_dict({"teacher": {"model": "  "}})
    with pytest.raises(ConfigError, match="anthropic_model"):
        config_from_dict({"teacher": {"anthropic_model": ""}})


@pytest.mark.parametrize("length", [15, 0, -5, 100_000])
def test_child_max_length_must_be_sensible(length):
    with pytest.raises(ConfigError, match="max_length"):
        config_from_dict({"child": {"max_length": length}})


@pytest.mark.parametrize("name", ["child.model_name", "child.tokenizer_name"])
def test_model_names_must_not_be_blank(name):
    section, key = name.split(".")
    if key == "tokenizer_name":                                  # blank is allowed: reuse the model's tokenizer
        assert config_from_dict({section: {key: ""}}).child.tokenizer_name == ""
    else:
        with pytest.raises(ConfigError, match=key):
            config_from_dict({section: {key: ""}})


def test_revisions_are_safe_refs_or_empty():
    with pytest.raises(ConfigError, match="model_revision"):
        config_from_dict({"child": {"model_revision": "../../etc"}})
