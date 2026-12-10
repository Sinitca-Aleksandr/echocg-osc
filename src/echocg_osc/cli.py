"""Command line interface: split, inspect-masks, train, train-gan, gan-pool, export-embeddings."""

import json
import logging
from pathlib import Path
from typing import Annotated

import typer
import yaml

from echocg_osc.cine import freeze_pool
from echocg_osc.config import (
    Config,
    describe_environment,
    find_repo_root,
    load_config,
    load_settings,
    merge_overrides,
)
from echocg_osc.export import export_embeddings, load_encoder
from echocg_osc.inspect import inspect_masks
from echocg_osc.mimic_echo import MimicEchoDataset, build_dataset
from echocg_osc.seeds import derive_seed
from echocg_osc.splits import (
    assert_manifest_disjoint,
    build_split_manifests,
    load_echoview,
    load_split_manifests,
    role_counts,
)
from echocg_osc.train import Trainer
from echocg_osc.train_gan import GanTrainer, default_run_name

app = typer.Typer(add_completion=False, no_args_is_help=True)
LOGGER = logging.getLogger("echocg_osc")

ConfigOption = Annotated[Path | None, typer.Option("--config", help="YAML base configuration.")]
SplitArg = Annotated[str, typer.Argument(help="Dataset split: train or val.")]
DeviceOption = Annotated[str, typer.Option(help="cuda or cpu.")]
VerboseOption = Annotated[bool, typer.Option("--verbose")]


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S"
    )
    logging.getLogger("monai").setLevel(logging.WARNING)


def _set_nested(overrides: dict, key: str, value: object) -> None:
    parts = key.split(".")
    target = overrides
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value


def _scalar(raw: str) -> object:
    """Parse a ``--set`` value: YAML first, then int/float for forms YAML 1.1 leaves as strings."""
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        for cast in (int, float):
            try:
                return cast(value)
            except ValueError:
                continue
    return value


def parse_set(items: list[str]) -> dict:
    """``key=value`` CLI overrides (values parsed as YAML scalars; dotted keys nest)."""
    overrides: dict = {}
    for item in items:
        if "=" not in item:
            raise typer.BadParameter(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        _set_nested(overrides, key.strip(), _scalar(raw))
    return overrides


@app.command()
def split(
    config: ConfigOption = None,
    val_fraction: Annotated[float | None, typer.Option(min=0.01, max=0.99)] = None,
    split_seed: Annotated[int | None, typer.Option()] = None,
    verbose: VerboseOption = False,
) -> None:
    """Build the patient-level 80/20 manifests from the ECHOVIEW table and the study list."""
    _configure_logging(verbose)
    settings = load_settings()
    overrides = {
        k: v
        for k, v in (("val_fraction", val_fraction), ("split_seed", split_seed))
        if v is not None
    }
    cfg = load_config(config, overrides)
    LOGGER.info("settings %s", describe_environment(settings))
    clips = load_echoview(
        settings.require("dataset_echo_view_path") / "MIMIC_ECHO_View_Classifications.csv",
        settings.require("dataset_mimic_iv_echo_path") / "echo-study-list.csv",
    )
    manifest = build_split_manifests(clips, cfg.split_dir, cfg.split_seed, cfg.val_fraction)
    assert_manifest_disjoint(manifest)
    LOGGER.info("roles %s", role_counts(manifest.clips))
    LOGGER.info(
        "subjects train %d / val %d -> %s",
        len(manifest.subjects["train"]),
        len(manifest.subjects["val"]),
        manifest.directory,
    )


@app.command("inspect-masks")
def inspect_masks_cmd(
    split: SplitArg = "val",
    config: ConfigOption = None,
    n: Annotated[int, typer.Option(min=1)] = 50,
    out: Annotated[Path | None, typer.Option()] = None,
    verbose: VerboseOption = False,
) -> None:
    """Save PNG overlays (DICOM geometry vs threshold mask) for visual QA of the sector masks."""
    _configure_logging(verbose)
    settings = load_settings()
    cfg = load_config(config)
    raw = MimicEchoDataset(
        settings.require("dataset_mimic_iv_echo_path"),
        cfg.split_dir,
        split=split,
        prob_threshold=None,
        label_space=cfg.label_space,
        refresh_index=cfg.refresh_index,
    )
    out_dir = out or cfg.output_root / "inspect-masks"
    written = inspect_masks(raw.datalist, out_dir, n=n, seed=cfg.seed, sector=cfg.sector)
    LOGGER.info("wrote %d overlays to %s", len(written), out_dir)


@app.command()
def train(
    name: Annotated[
        str,
        typer.Option(
            "--name", help="Run name; defaults to <backbone>-<decoder>-beta<beta>-seed<seed>."
        ),
    ] = "",
    config: ConfigOption = None,
    backbone: Annotated[str | None, typer.Option()] = None,
    decoder: Annotated[str | None, typer.Option()] = None,
    beta: Annotated[float | None, typer.Option(min=0.0)] = None,
    max_epochs: Annotated[int | None, typer.Option(min=1)] = None,
    seed: Annotated[int | None, typer.Option(min=0)] = None,
    latent_dim: Annotated[int | None, typer.Option(min=1)] = None,
    eta: Annotated[float | None, typer.Option(min=0.0)] = None,
    lr: Annotated[float | None, typer.Option(min=1e-9)] = None,
    batch_size: Annotated[int | None, typer.Option(min=1)] = None,
    device: DeviceOption = "cuda",
    set: Annotated[
        list[str] | None, typer.Option("--set", help="Extra override key=value (repeatable).")
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Train regime (a): a VAE over the MIMIC-IV-ECHO clips (MONAI cache dataset)."""
    _configure_logging(verbose)
    overrides = {
        k: v
        for k, v in (
            ("backbone", backbone),
            ("decoder", decoder),
            ("beta", beta),
            ("max_epochs", max_epochs),
            ("seed", seed),
            ("latent_dim", latent_dim),
            ("eta", eta),
            ("lr", lr),
            ("batch_size", batch_size),
        )
        if v is not None
    }
    cfg = load_config(config, merge_overrides(overrides, parse_set(set or [])))
    run_name = name or f"{cfg.backbone}-{cfg.decoder}-beta{cfg.beta:g}-seed{cfg.seed}"
    root = load_settings().require("dataset_mimic_iv_echo_path")
    summary = Trainer(cfg, run_name, data_root=root, device=device).fit()
    typer.echo(summary)


@app.command("export-embeddings")
def export_embeddings_cmd(
    run: Annotated[Path, typer.Argument(help="Run directory (runs/<name>).")],
    split: SplitArg = "val",
    checkpoint: Annotated[str, typer.Option()] = "best.pt",
    windows_per_clip: Annotated[int | None, typer.Option(min=1)] = None,
    batch_size: Annotated[int, typer.Option(min=1)] = 32,
    workers: Annotated[int, typer.Option(min=0)] = 16,
    device: DeviceOption = "cuda",
    out: Annotated[Path | None, typer.Option()] = None,
    verbose: VerboseOption = False,
) -> None:
    """Export frame embeddings (posterior means) of a trained run for one split."""
    _configure_logging(verbose)
    encoder, payload = load_encoder(run, checkpoint, device)
    cfg = Config.model_validate(payload["config"])
    assert_manifest_disjoint(load_split_manifests(cfg.split_dir))
    root = load_settings().require("dataset_mimic_iv_echo_path")
    raw = MimicEchoDataset(
        root,
        cfg.split_dir,
        split=split,
        prob_threshold=cfg.prob_threshold,
        label_space=cfg.label_space,
        refresh_index=cfg.refresh_index,
    )
    m = int(windows_per_clip or cfg.eval_windows_per_clip)
    dataset = build_dataset(
        root,
        cfg.split_dir,
        split=split,
        frames_per_clip=cfg.k,
        image_size=cfg.size,
        seed=cfg.seed,
        windows_per_clip=m,
        num_workers=workers,
        raw=raw,
    )
    result = export_embeddings(
        dataset,
        encoder,
        out or run / "embeddings",
        split,
        k=cfg.k,
        windows_per_clip=m,
        batch_size=batch_size,
        device=device,
    )
    typer.echo(
        f"{result.n_windows} windows x {result.k} frames x {result.latent_dim} dims "
        f"-> {result.mu_path}"
    )


@app.command("train-gan")
def train_gan_cmd(
    name: Annotated[
        str,
        typer.Option("--name", help="Run name; defaults to gan-full-<tag>-lam<lambda_cycle>."),
    ] = "",
    config: ConfigOption = None,
    backbone: Annotated[str | None, typer.Option()] = None,
    seed: Annotated[int | None, typer.Option(min=0)] = None,
    device: DeviceOption = "cuda",
    resume: Annotated[
        bool, typer.Option("--resume", help="Continue an interrupted run from checkpoints/last.pt.")
    ] = False,
    set: Annotated[
        list[str] | None, typer.Option("--set", help="Extra override key=value (repeatable).")
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Train the encoder inside the progressive GAN with the cardiac-cycle constraint."""
    _configure_logging(verbose)
    base = config if config is not None else find_repo_root() / "configs" / "gan.yaml"
    overrides = {k: v for k, v in (("backbone", backbone), ("seed", seed)) if v is not None}
    cfg = load_config(base, merge_overrides(overrides, parse_set(set or [])))
    run_name = name or default_run_name(cfg)
    root = load_settings().require("dataset_mimic_iv_echo_path")
    summary = GanTrainer(cfg, run_name, data_root=root, device=device, resume=resume).fit()
    typer.echo(summary)


@app.command("gan-pool")
def gan_pool_cmd(
    config: ConfigOption = None,
    set: Annotated[
        list[str] | None, typer.Option("--set", help="Extra override key=value (repeatable).")
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Stage 0 of the GAN cycle task: rescan the DICOM index, audit the cine timing, freeze
    the pool.

    ``--set refresh_index=true`` rebuilds the DICOM index (a full SHA-256 pass); without it the
    cached index is used.
    """
    _configure_logging(verbose)
    base = config if config is not None else find_repo_root() / "configs" / "gan.yaml"
    cfg = load_config(base, parse_set(set or []))
    root = load_settings().require("dataset_mimic_iv_echo_path")
    summary = freeze_pool(
        root,
        cfg.split_dir,
        prob_threshold=cfg.prob_threshold,
        label_space=cfg.label_space,
        default_heart_rate=cfg.gan.default_heart_rate,
        default_fps=cfg.gan.default_fps,
        refresh_index=cfg.refresh_index,
        timing_workers=cfg.gan.timing_workers,
        max_val_clips=cfg.max_val_clips,
        limit_seed=derive_seed(cfg.seed, "limit-val"),
    )
    typer.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
