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


GAN_YAML = REPO / "configs" / "gan.yaml"


def test_default_gan_section_is_valid_and_checks_its_resolutions():
    cfg = Config.model_validate({"_env_file": None})
    assert cfg.gan.resolutions == (14, 28, 56, 112, 224) and cfg.gan.widths[-1] == 16
    assert cfg.gan.steps_fade == 4000 and cfg.gan.steps_stab == 7000
    assert cfg.gan.lambda_cycle == 1.0 and cfg.gan.sampling == "buffer"
    assert cfg.clip_store_dir is None  # no clip store unless asked for
    assert cfg.gan.lambda_l1 == 0.0  # the auxiliary L1 term is off by default
    assert cfg.gan.clip_non_mse is None  # and the adversarial / cycle terms are not capped
    assert cfg.gan.balance_grads is None
    assert (
        Config.model_validate({"gan": {"balance_grads": 1.0}, "_env_file": None}).gan.balance_grads
        == 1.0
    )
    with pytest.raises(pydantic.ValidationError, match="greater than 0"):
        Config.model_validate({"gan": {"balance_grads": 0.0}, "_env_file": None})
    assert (
        Config.model_validate({"gan": {"clip_non_mse": 0.3}, "_env_file": None}).gan.clip_non_mse
        == 0.3
    )
    with pytest.raises(pydantic.ValidationError, match="greater than or equal to 0"):
        Config.model_validate({"gan": {"clip_non_mse": -0.5}, "_env_file": None})
    assert cfg.gan.val_fewshot is True and cfg.gan.val_every == 500
    small = Config.model_validate(
        {
            "spatial_size": [32, 32],
            "gan": {"resolutions": [8, 16, 32], "widths": [8, 4, 2]},
            "_env_file": None,
        }
    )
    assert small.gan.resolutions == (8, 16, 32)
    with pytest.raises(pydantic.ValidationError, match="twice the previous"):
        Config.model_validate({"gan": {"resolutions": [14, 30, 56, 112, 224]}, "_env_file": None})
    with pytest.raises(pydantic.ValidationError, match="share one length"):
        Config.model_validate({"gan": {"widths": [256, 128]}, "_env_file": None})
    with pytest.raises(pydantic.ValidationError, match="at least 2"):
        Config.model_validate({"gan": {"resolutions": [224], "widths": [16]}, "_env_file": None})
    with pytest.raises(pydantic.ValidationError, match="last gan resolution"):
        Config.model_validate({"spatial_size": [128, 128], "_env_file": None})
    with pytest.raises(pydantic.ValidationError, match="sampling"):
        Config.model_validate({"gan": {"sampling": "lazy"}, "_env_file": None})
    with pytest.raises(pydantic.ValidationError, match="250"):
        Config.model_validate({"gan": {"default_heart_rate": 300.0}, "_env_file": None})
    with pytest.raises(pydantic.ValidationError, match="greater than or equal to 0"):
        Config.model_validate({"gan": {"lambda_l1": -1.0}, "_env_file": None})
    # fewer than nine frames per clip only with the cycle loss off
    assert (
        Config.model_validate(
            {"gan": {"lambda_cycle": 0.0, "frames_per_clip": 2}, "_env_file": None}
        ).gan.frames_per_clip
        == 2
    )
    with pytest.raises(pydantic.ValidationError, match="nine frames of a clip"):
        Config.model_validate(
            {"gan": {"lambda_cycle": 1.0, "frames_per_clip": 2}, "_env_file": None}
        )
    with pytest.raises(pydantic.ValidationError, match="less than or equal to 9"):
        Config.model_validate({"gan": {"frames_per_clip": 10}, "_env_file": None})
    assert (
        Config.model_validate({"gan": {"lambda_l1": 1.5}, "_env_file": None}).gan.lambda_l1 == 1.5
    )


def test_shipped_gan_yaml_loads():
    cfg = load_config(GAN_YAML, env_file=None)
    assert cfg.backbone == "mobilenetv4_conv_s" and cfg.pretrained is True
    assert cfg.label_space == "echoview" and cfg.prob_threshold == 0.9
    assert cfg.cache_num == 10240 and cfg.replace_rate == 0.025 and cfg.runtime_cache is False
    assert cfg.num_init_workers == 16 and cfg.num_replace_workers == 16 and cfg.num_workers == 0
    assert cfg.max_train_clips is None and cfg.max_val_clips == 256
    # the embedding of the GAN runs is 256 (the author's decision of 2026-12-13); the VAE
    # base configuration keeps 128
    assert cfg.eval_windows_per_clip == 16 and cfg.k == 3 and cfg.latent_dim == 256
    assert cfg.lr == 1.0e-4 and cfg.weight_decay == 1.0e-4 and cfg.grad_clip == 1.0
    assert cfg.amp is True and cfg.amp_dtype == "bfloat16"
    assert cfg.gan.resolutions == (14, 28, 56, 112, 224) and cfg.gan.widths == (
        256,
        128,
        64,
        32,
        16,
    )
    assert cfg.gan.batch_clips == 16 and cfg.gan.enc_gen_rounds == 2
    assert cfg.gan.frames_per_clip == 9 and cfg.gan.val_batch_clips == 16  # nine frames each
    assert cfg.gan.steps_fade == 4000 and cfg.gan.steps_stab == 7000
    assert cfg.gan.lambda_cycle == 1.0 and cfg.gan.adam_betas == (0.5, 0.999)
    assert cfg.gan.lambda_l1 == 0.0 and cfg.gan.clip_non_mse is None
    assert cfg.gan.balance_grads is None
    assert cfg.gan.lr_generator == cfg.gan.lr_discriminator == 2.0e-4
    assert cfg.gan.default_heart_rate == 65.0 and cfg.gan.default_fps == 30.0
    assert cfg.gan.timing_workers == 16 and cfg.gan.sampling == "buffer"
    assert cfg.gan.lr_generator_peak is None and cfg.gan.lr_decay == "none"  # one constant rate
    assert cfg.gan.lr_warmup == 0 and cfg.gan.l2_embed is True  # the GAN embedding is unit length
    # the switches of a resolution change are off: BCE, nearest, nothing frozen or clipped
    assert cfg.gan.gan_loss == "bce" and cfg.gan.upsample_previous == "nearest"
    assert cfg.gan.freeze_old_steps == 0 and cfg.gan.grad_clip_g is None
    assert cfg.sector.threshold == 0.02 and cfg.sector.closing_radius == 5


def test_gan_overrides_by_set_and_round_trip():
    cfg = load_config(
        GAN_YAML,
        parse_set(["gan.lambda_cycle=1", "gan.sampling=buffer", "gan.steps_stab=9000"]),
        env_file=None,
    )
    assert cfg.gan.lambda_cycle == 1.0 and cfg.gan.sampling == "buffer"
    assert cfg.gan.steps_stab == 9000 and cfg.gan.steps_fade == 4000  # the other keys stay
    again = Config.model_validate({**yaml.safe_load(cfg.to_yaml()), "_env_file": None})
    assert again == cfg and again.gan.sampling == "buffer"
