from pathlib import Path

import pydantic
import pytest
import yaml

from echocg_osc.cli import parse_set
from echocg_osc.config import (
    Config,
    config_from_stored,
    load_config,
    merge_overrides,
    read_yaml_config,
)

REPO = Path(__file__).resolve().parents[1]
BASE_YAML = REPO / "configs" / "base.yaml"

#: The truly retired fields of the SmartCacheDataset-era checkpoints: dropped by
#: ``config_from_stored`` and rejected as unknown keys.
TRULY_RETIRED = {
    "cache_rate": 1.0,
    "runtime_cache": False,
    "scheduler": "cosine",
}

#: The pool knobs of the old runs that are validated again as live fields: a stored value is
#: kept (and ignored by ``completed_run``'s execution-field comparison).
REVALIDATED_POOL_KEYS = {
    "cache_num": 50000,
    "replace_rate": 0.25,
    "num_init_workers": 16,
    "num_replace_workers": 16,
}


def test_default_config_is_valid():
    cfg = Config.model_validate({"_env_file": None})
    assert cfg.backbone == "resnet18"
    assert cfg.k == 3 and cfg.prob_threshold == 0.9
    assert cfg.decoder == "D2" and cfg.latent_dim == 256
    assert cfg.eta == 1.0 and cfg.ssim_window == 11
    assert cfg.val_windows_per_clip == 4 and cfg.eval_windows_per_clip == 16
    assert cfg.lr_steps == 4 and cfg.lr_decay == 0.1
    assert cfg.patience == 5 and cfg.min_delta == 1.0e-3
    assert cfg.max_step_epochs == 100 and cfg.max_epochs == 400
    assert cfg.cache_dir == Path("data/persistent-cache")
    assert cfg.amp_dtype == "bfloat16"
    assert cfg.cache_num == 8192 and cfg.replace_rate == 0.25
    assert cfg.num_init_workers == 8 and cfg.num_replace_workers == 4
    assert cfg.tensorboard is False


def test_default_embed_config():
    cfg = Config.model_validate({"_env_file": None})
    embed = cfg.embed
    assert embed.margin == 0.2
    assert embed.classes_per_batch == 16 and embed.samples_per_class == 4
    assert embed.exclude_classes == [] and embed.joint_epochs == 30
    assert embed.onecycle_pct_start == 0.3
    assert embed.onecycle_div_factor == 25.0
    assert embed.onecycle_final_div_factor == 1.0e4
    assert embed.max_lr is None
    assert embed.normalize_features is False
    assert embed.arcface_margin == 0.0 and embed.arcface_scale == 64.0
    assert embed.arcface_weight == 1.0


def test_shipped_base_yaml_loads():
    data = read_yaml_config(BASE_YAML)
    assert "fold" not in data and "windows_per_clip" not in data and "stride_ms" not in data
    assert "cache_rate" not in data and "scheduler" not in data
    assert data.get("tensorboard") is True  # the base config turns the logger on
    assert "pools" not in data["paths"]
    cfg = load_config(BASE_YAML, env_file=None)
    assert cfg.lr_steps == 4 and cfg.cache_dir == Path("data/persistent-cache")
    assert cfg.embed.classes_per_batch == 16
    assert cfg.sector.threshold == 0.02 and cfg.sector.closing_radius == 5
    assert cfg.paths.splits == Path("data/splits")


def test_cache_dir_null_selects_no_cache():
    cfg = Config.model_validate({"cache_dir": None, "_env_file": None})
    assert cfg.cache_dir is None
    absolute = Config.model_validate({"cache_dir": "D:/cache", "_env_file": None})
    assert absolute.cache_dir == Path("D:/cache")


def test_lr_chain_values_are_validated():
    for key, value, message in (
        ("lr_steps", 0, "lr_steps"),
        ("lr_decay", 0.0, "lr_decay"),
        ("lr_decay", 1.5, "lr_decay"),
        ("patience", 0, "patience"),
        ("max_step_epochs", 0, "max_step_epochs"),
        ("min_delta", -1.0, "min_delta"),
    ):
        with pytest.raises(pydantic.ValidationError, match=message):
            Config.model_validate({key: value, "_env_file": None})


def test_embed_values_are_validated():
    for overrides in (
        {"embed": {"margin": 0.0}},
        {"embed": {"classes_per_batch": 0}},
        {"embed": {"joint_epochs": 0}},
        {"embed": {"max_lr": 0.0}},
        {"embed": {"unknown": 1}},
        {"embed": {"arcface_margin": -0.1}},
        {"embed": {"arcface_scale": 0.0}},
        {"embed": {"arcface_weight": -1.0}},
        {"embed": {"arcface_margin": 0.5, "arcface_weight": 0.0}},
    ):
        with pytest.raises(pydantic.ValidationError):
            Config.model_validate({**overrides, "_env_file": None})


def test_config_from_stored_drops_the_retired_fields():
    stored = {
        **Config.model_validate(
            {"latent_dim": 128, "max_epochs": 250, "_env_file": None}
        ).model_dump(mode="json"),
        **TRULY_RETIRED,
        **REVALIDATED_POOL_KEYS,
    }
    cfg = config_from_stored(stored)
    assert cfg.latent_dim == 128 and cfg.max_epochs == 250
    for key in TRULY_RETIRED:
        assert key not in cfg.model_dump()
    # the pool knobs are live fields again: the stored values are kept
    for key, value in REVALIDATED_POOL_KEYS.items():
        assert getattr(cfg, key) == value


def test_config_from_stored_rejects_genuinely_unknown_keys():
    stored = {**TRULY_RETIRED, **REVALIDATED_POOL_KEYS, "totally_new": 1, "_env_file": None}
    with pytest.raises(pydantic.ValidationError):
        config_from_stored(stored)


def test_retired_keys_are_rejected_as_unknown():
    for key, value in TRULY_RETIRED.items():
        with pytest.raises(pydantic.ValidationError):
            Config.model_validate({key: value, "_env_file": None})


def test_pool_keys_are_validated():
    cfg = Config.model_validate({"cache_num": 128, "_env_file": None})
    assert cfg.cache_num == 128
    for overrides in (
        {"cache_num": -1},
        {"replace_rate": 0.0},
        {"replace_rate": 1.5},
        {"num_init_workers": 0},
        {"num_replace_workers": 0},
    ):
        with pytest.raises(pydantic.ValidationError):
            Config.model_validate({**overrides, "_env_file": None})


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
    path.write_text(yaml.safe_dump({"eta": 0.25, "sector": {"threshold": 0.05}}), encoding="utf-8")
    cfg = load_config(path, {"eta": 0.5, "decoder": "D3"}, env_file=None)
    assert cfg.eta == 0.5 and cfg.decoder == "D3"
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


def test_embed_is_a_nested_override_target(tmp_path):
    overrides = parse_set(["embed.margin=0.35", "embed.joint_epochs=5"])
    cfg = load_config(BASE_YAML, overrides, env_file=None)
    assert cfg.embed.margin == 0.35 and cfg.embed.joint_epochs == 5
    assert cfg.embed.samples_per_class == 4  # siblings kept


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
    assert parse_set(["eta=0.5", "pretrained=false", "backbone=efficientnet_b0"]) == {
        "eta": 0.5,
        "pretrained": False,
        "backbone": "efficientnet_b0",
    }
    assert parse_set(["sector.threshold=0.03"]) == {"sector": {"threshold": 0.03}}
    with pytest.raises(Exception, match="key=value"):
        parse_set(["eta"])


def test_to_yaml_round_trip():
    cfg = Config.model_validate({"eta": 0.5, "_env_file": None})
    again = Config.model_validate({**yaml.safe_load(cfg.to_yaml()), "_env_file": None})
    assert again == cfg
