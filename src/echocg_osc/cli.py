"""Command line interface: split, inspect-masks, index, train, train-gan, gan-pool, clip-store."""

import functools
import json
import logging
from pathlib import Path
from typing import Annotated, NoReturn

import typer
import yaml
from monai.transforms import Compose

from echocg_osc.cine import freeze_pool
from echocg_osc.clipstore import ClipStores, fill
from echocg_osc.config import (
    Config,
    describe_environment,
    find_repo_root,
    load_config,
    load_settings,
    merge_overrides,
)
from echocg_osc.export import decode_windows, export_embeddings, load_encoder
from echocg_osc.inspect import inspect_masks
from echocg_osc.mimic_echo import (
    MimicEchoDataset,
    default_checksums_path,
    default_index_path,
    scan_dicom_index,
)
from echocg_osc.seeds import derive_seed
from echocg_osc.splits import (
    assert_manifest_disjoint,
    build_split_manifests,
    load_echoview,
    load_split_manifests,
    role_counts,
)
from echocg_osc.train import Trainer, completed_run
from echocg_osc.train_gan import GanTrainer, default_run_name
from echocg_osc.transforms import CYCLE_CACHED_TRANSFORMS, build_cycle_chain

app = typer.Typer(add_completion=False, no_args_is_help=True)
LOGGER = logging.getLogger("echocg_osc")

ConfigOption = Annotated[Path | None, typer.Option("--config", help="YAML base configuration.")]
SplitArg = Annotated[str, typer.Argument(help="Dataset split: train or val.")]
DeviceOption = Annotated[str, typer.Option(help="cuda or cpu.")]
VerboseOption = Annotated[bool, typer.Option("--verbose")]
ForceOption = Annotated[
    bool,
    typer.Option("--force", help="Discard an interrupted run of that name and start over."),
]


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S"
    )
    logging.getLogger("monai").setLevel(logging.WARNING)


def _base_config(config: Path | None, name: str) -> Path | None:
    """The YAML base of a command: the one given, or the default file of the repository."""
    return config if config is not None else find_repo_root() / "configs" / name


def _fail(error: Exception) -> NoReturn:
    """A refused request is one line on stderr and exit code 2, not a traceback."""
    typer.secho(f"error: {error}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=2)


def _skip_if_trained(cfg: Config, run_name: str) -> bool:
    """Report a finished run of *run_name* and this configuration as skipped."""
    done = completed_run(cfg, run_name)
    if done is None:
        return False
    typer.echo(f"[skip] {run_name} already trained: {json.dumps(done)}")
    return True


def _refusals_only(command):
    """Turn the errors by which the commands refuse a request into :func:`_fail`."""

    @functools.wraps(command)
    def wrapper(*args, **kwargs):
        try:
            command(*args, **kwargs)
        except typer.Exit:
            raise
        except (ValueError, RuntimeError, OSError) as error:
            _fail(error)

    return wrapper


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
@_refusals_only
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
    cfg = load_config(_base_config(config, "base.yaml"), overrides)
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
@_refusals_only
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
    cfg = load_config(_base_config(config, "base.yaml"))
    raw = MimicEchoDataset(
        settings.require("dataset_mimic_iv_echo_path"),
        cfg.split_dir,
        split=split,
        prob_threshold=None,
        label_space=cfg.label_space,
        refresh_index=cfg.refresh_index,
    )
    out_dir = out or cfg.runs_root / "inspect-masks"
    written = inspect_masks(raw.datalist, out_dir, n=n, seed=cfg.seed, sector=cfg.sector)
    LOGGER.info("wrote %d overlays to %s", len(written), out_dir)


@app.command("index")
@_refusals_only
def index_cmd(
    config: ConfigOption = None,
    set: Annotated[
        list[str] | None, typer.Option("--set", help="Extra override key=value (repeatable).")
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Build the DICOM index of the local MIMIC-IV-ECHO mirror, or rebuild it after new downloads.

    The first build verifies every file against ``SHA256SUMS.txt``: a full SHA-256 pass over
    the corpus. Every other command only reads the cached index.
    """
    _configure_logging(verbose)
    cfg = load_config(_base_config(config, "base.yaml"), parse_set(set or []))
    root = load_settings().require("dataset_mimic_iv_echo_path")
    index, counters = scan_dicom_index(
        root,
        default_index_path(cfg.split_dir, root),
        refresh=True,
        checksum_cache_path=default_checksums_path(cfg.split_dir, root),
    )
    typer.echo(
        f"{len(index)} DICOM files indexed, {index['subject_id'].nunique()} subjects "
        f"({counters}) -> {default_index_path(cfg.split_dir, root)}"
    )


@app.command()
@_refusals_only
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
    force: ForceOption = False,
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
    cfg = load_config(
        _base_config(config, "base.yaml"), merge_overrides(overrides, parse_set(set or []))
    )
    run_name = name or f"{cfg.backbone}-{cfg.decoder}-beta{cfg.beta:g}-seed{cfg.seed}"
    if _skip_if_trained(cfg, run_name):
        return
    root = load_settings().require("dataset_mimic_iv_echo_path")
    summary = Trainer(cfg, run_name, data_root=root, device=device, force=force).fit()
    typer.echo(summary)


@app.command("export-embeddings")
@_refusals_only
def export_embeddings_cmd(
    run: Annotated[Path, typer.Argument(help="Run directory (runs/<name>).")],
    split: SplitArg = "val",
    checkpoint: Annotated[str, typer.Option()] = "best.pt",
    windows_per_clip: Annotated[int | None, typer.Option(min=1)] = None,
    batch_size: Annotated[int, typer.Option(min=1)] = 32,
    processes: Annotated[
        int,
        typer.Option(
            "--processes",
            min=1,
            help="Decoding processes (the pass is Python-bound: one per core is the fastest).",
        ),
    ] = 1,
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
        refresh_index=False,  # an export reads the index; it never rebuilds it
    )
    m = int(windows_per_clip or cfg.eval_windows_per_clip)
    # one pass over the split, nothing cached: the selected frames are decoded as uint8 and
    # scaled on the device (caching the split would cost 9.6 MB per clip)
    windows = decode_windows(
        raw.datalist,
        frames_per_clip=cfg.k,
        image_size=cfg.size,
        windows_per_clip=m,
        processes=processes,
    )
    result = export_embeddings(
        None,
        encoder,
        out or run / "embeddings",
        split,
        k=cfg.k,
        windows_per_clip=m,
        batch_size=batch_size,
        device=device,
        checkpoint=checkpoint,
        entries=raw.datalist,
        windows=windows,
    )
    typer.echo(
        f"{result.n_windows} windows x {result.k} frames x {result.latent_dim} dims "
        f"-> {result.mu_path}"
    )


@app.command("train-gan")
@_refusals_only
def train_gan_cmd(
    name: Annotated[
        str, typer.Option("--name", help="Run name; defaults to gan-full-<tag>-lam<lambda_cycle>.")
    ] = "",
    config: ConfigOption = None,
    backbone: Annotated[str | None, typer.Option()] = None,
    seed: Annotated[int | None, typer.Option(min=0)] = None,
    device: DeviceOption = "cuda",
    resume: Annotated[
        bool, typer.Option("--resume", help="Continue an interrupted run from checkpoints/last.pt.")
    ] = False,
    force: ForceOption = False,
    set: Annotated[
        list[str] | None, typer.Option("--set", help="Extra override key=value (repeatable).")
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Train the encoder inside the progressive GAN with the cardiac-cycle constraint."""
    _configure_logging(verbose)
    cfg = load_config(_base_config(config, "gan.yaml"), _gan_overrides(backbone, seed, set))
    run_name = name or default_run_name(cfg)
    if not resume and _skip_if_trained(cfg, run_name):
        return
    root = load_settings().require("dataset_mimic_iv_echo_path")
    trainer = GanTrainer(cfg, run_name, data_root=root, device=device, resume=resume, force=force)
    typer.echo(trainer.fit())


def _gan_overrides(backbone: str | None, seed: int | None, set: list[str] | None) -> dict:
    return merge_overrides(
        {k: v for k, v in (("backbone", backbone), ("seed", seed)) if v is not None},
        parse_set(set or []),
    )


@app.command("clip-store")
@_refusals_only
def clip_store_cmd(
    config: ConfigOption = None,
    list: Annotated[
        Path | None,
        typer.Option(
            "--list", help="Pool list, one DICOM relpath per line (default: both frozen lists)."
        ),
    ] = None,
    workers: Annotated[
        int,
        typer.Option(
            "--processes",
            min=1,
            help="Fill processes (decoding is Python-bound: one per core is the fastest).",
        ),
    ] = 1,
    set: Annotated[
        list[str] | None, typer.Option("--set", help="Extra override key=value (repeatable).")
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Fill the clip store of the cardiac-cycle chain ahead of a run.

    Reads the clips in path order -- one direction over the dataset disk, where the cache of a
    run reads a random order -- so that the train cache and the swaps of the runs to come are
    reads from the store. Needs ``clip_store_dir`` in the configuration.
    """
    _configure_logging(verbose)
    cfg = load_config(_base_config(config, "gan.yaml"), parse_set(set or []))
    stores = ClipStores.from_config(cfg)
    if stores is None:
        raise ValueError(
            "clip_store_dir is not set, so no run would read the store "
            "(--set clip_store_dir=data/clip-store)"
        )
    root = Path(load_settings().require("dataset_mimic_iv_echo_path"))
    lists = (
        [list]
        if list is not None
        else [cfg.split_dir / f"gan-pool.{split}.txt" for split in ("train", "val")]
    )
    relpaths = [
        line.strip()
        for path in lists
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    chain = build_cycle_chain(
        "train",
        int(cfg.size),
        sector=cfg.sector,
        default_heart_rate=cfg.gan.default_heart_rate,
        default_fps=cfg.gan.default_fps,
        buffer=True,
    )[:CYCLE_CACHED_TRANSFORMS]
    store = stores.for_chain("cycle", chain, image_size=int(cfg.size), sector=cfg.sector)
    entries = [{"image": root / rel, "dicom_relpath": rel} for rel in relpaths]
    counters = fill(store, Compose(chain), entries, processes=workers)
    typer.echo(f"{counters['clips']} clips, {counters['writes']} stored -> {stores.root}")


@app.command("gan-pool")
@_refusals_only
def gan_pool_cmd(
    config: ConfigOption = None,
    force: ForceOption = False,
    set: Annotated[
        list[str] | None, typer.Option("--set", help="Extra override key=value (repeatable).")
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Stage 0 of the GAN cycle task: audit the cine timing and freeze the pool.

    ``--set refresh_index=true`` rebuilds the DICOM index first (a full SHA-256 pass); a
    frozen pool is replaced only with ``--force`` (the previous lists are kept under
    ``gan-pool-history/``).
    """
    _configure_logging(verbose)
    cfg = load_config(_base_config(config, "gan.yaml"), parse_set(set or []))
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
        force=force,
    )
    typer.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
