from pathlib import Path

import pydantic
import pytest
import yaml

from echocg_osc.cli import parse_set
from echocg_osc.config import Config, load_config, merge_overrides, read_yaml_config

REPO = Path(__file__).resolve().parents[1]
BASE_YAML = REPO / "configs" / "base.yaml"


def test_default_config_is_valid():
    cfg = Config.model_validate({"_env_file": None})
    assert cfg.backbone == "resnet18"
    assert cfg.k == 3 and cfg.prob_threshold == 0.9
    assert cfg.decoder == "D2" and cfg.latent_dim == 128
    assert cfg.beta == 1.0e-3 and cfg.kl_warmup_epochs == 5 and cfg.eta == 1.0
    assert cfg.val_windows_per_clip == 4 and cfg.eval_windows_per_clip == 16
    assert cfg.cache_rate == 1.0 and cfg.replace_rate == 0.0
    assert cfg.amp_dtype == "bfloat16" and cfg.scheduler == "cosine"


def test_shipped_base_yaml_loads():
    data = read_yaml_config(BASE_YAML)
    assert "fold" not in data and "windows_per_clip" not in data and "stride_ms" not in data
    assert "pools" not in data["paths"]
    cfg = load_config(BASE_YAML, env_file=None)
    assert cfg.cache_num == 50000 and cfg.replace_rate == 0.0 and cfg.cache_rate == 1.0
    assert cfg.sector.threshold == 0.02 and cfg.sector.closing_radius == 5
    assert cfg.paths.splits == Path("data/splits")


def test_zero_cache_rate_is_allowed_for_no_cache_runs():
    cfg = Config.model_validate({"cache_rate": 0.0, "_env_file": None})
    assert cfg.cache_rate == 0.0


def test_runtime_cache_defaults_to_false():
    cfg = Config.model_validate({"_env_file": None})
    assert cfg.runtime_cache is False
    assert Config.model_validate({"runtime_cache": True, "_env_file": None}).runtime_cache is True


def test_unknown_key_is_rejected():
    with pytest.raises(pydantic.ValidationError):
        Config.model_validate({"nope": 1, "_env_file": None})
    with pytest.raises(pydantic.ValidationError):
        Config.model_validate({"sector": {"threshold": 0.1, "unknown": 1}, "_env_file": None})


def test_clip_limits_default_to_none_and_must_be_positive():
    cfg = Config.model_validate({"_env_file": None})
    assert cfg.max_train_clips is None and cfg.max_val_clips is None
    with pytest.raises(pydantic.ValidationError):
        Config.model_validate({"max_train_clips": 0, "_env_file": None})
    with pytest.raises(pydantic.ValidationError):
        Config.model_validate({"max_val_clips": -1, "_env_file": None})


def test_invalid_values_are_rejected():
    with pytest.raises(pydantic.ValidationError):
        Config.model_validate({"ssim_window": 10, "_env_file": None})
    with pytest.raises(pydantic.ValidationError):
        Config.model_validate({"spatial_size": [224, 256], "_env_file": None})
    with pytest.raises(pydantic.ValidationError):
        Config.model_validate({"decoder": "D9", "_env_file": None})


def test_cli_override_wins_over_yaml(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"beta": 0.25, "sector": {"threshold": 0.05}}), encoding="utf-8")
    cfg = load_config(path, {"beta": 0.5, "decoder": "D3"}, env_file=None)
    assert cfg.beta == 0.5 and cfg.decoder == "D3"
    assert cfg.sector.threshold == 0.05


def test_nested_cli_override_keeps_other_keys(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(
        yaml.safe_dump({"sector": {"threshold": 0.05, "closing_radius": 3}}), encoding="utf-8"
    )
    cfg = load_config(path, merge_overrides({}, parse_set(["sector.threshold=0.1"])), env_file=None)
    assert cfg.sector.threshold == 0.1 and cfg.sector.closing_radius == 3
    cfg = load_config(path, parse_set(["sector.threshold=0.1"]), env_file=None)
    assert cfg.sector.threshold == 0.1 and cfg.sector.closing_radius == 3


def test_env_variables_are_picked_up(tmp_path, monkeypatch):
    monkeypatch.setenv("DATASET_MIMIC_IV_ECHO_PATH", str(tmp_path / "mimic"))
    monkeypatch.setenv("DATASET_ECHO_VIEW_PATH", "")
    cfg = Config.model_validate({"_env_file": None})
    assert cfg.dataset_mimic_iv_echo_path == tmp_path / "mimic"
    assert cfg.dataset_echo_view_path is None


def test_env_file_is_read_and_process_env_wins(tmp_path):
    env = tmp_path / ".env"
    env.write_text("DATASET_CAMEO_PATH=/data/cameo\nDATASET_CAMUS_PATH=\n", encoding="utf-8")
    cfg = Config.model_validate({"_env_file": env})
    assert cfg.dataset_cameo_path == Path("/data/cameo")
    assert cfg.dataset_camus_path is None


def test_parse_set():
    assert parse_set(["beta=1e-2", "pretrained=false", "backbone=efficientnet_b0"]) == {
        "beta": 1e-2,
        "pretrained": False,
        "backbone": "efficientnet_b0",
    }
    assert parse_set(["sector.threshold=0.03"]) == {"sector": {"threshold": 0.03}}
    with pytest.raises(Exception, match="key=value"):
        parse_set(["beta"])


def test_to_yaml_round_trip():
    cfg = Config.model_validate({"beta": 0.5, "_env_file": None})
    again = Config.model_validate({**yaml.safe_load(cfg.to_yaml()), "_env_file": None})
    assert again == cfg
