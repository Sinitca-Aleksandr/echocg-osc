# echocg-osc

Code for the article on reliability-aware open-set echocardiographic view classification.
The pipeline trains a variational autoencoder (ImageNet backbone + latent head, shared
convolutional decoder) over the locally available MIMIC-IV-ECHO clips on masked L1 + SSIM +
KL (stage 1), then an L2 embedding head on the frozen encoder with a batch-hard triplet loss
(stage 2) and finally the whole encoder + head under a OneCycleLR (stage 3). The resulting
unit-sphere embeddings are evaluated few-shot and open-set on MIMIC-IV-ECHO and CAMEO.

## Installation

```powershell
uv sync --python 3.11          # torch cu128 wheel (Linux/Windows); CPU-only is fine for tests
uv run pytest                  # ruff check src tests / ruff format --check / pytest
```

## Environment

Copy `.env.template` to `.env` and fill in the paths (the process environment wins):

| Variable | Content |
|---|---|
| `DATASET_MIMIC_IV_ECHO_PATH` | MIMIC-IV-ECHO root: `files/pNN/p<subject>/s<study>/*.dcm` and `echo-study-list.csv` |
| `DATASET_ECHO_VIEW_PATH` | ECHOVIEW root with `MIMIC_ECHO_View_Classifications.csv` |
| `DATASET_CAMEO_PATH` | CAMEO root (optional; read through the committed `split.csv` / `manifest.csv`) |

Derived artefacts live under the gitignored `data/` (split manifests: they contain subject ids,
and the persistent clip cache) and `runs/` (training runs).

## Command order

```powershell
uv run echocg split                                   # patient-level 80/20 manifests -> data/splits/mimic-echoview
uv run echocg index                                   # DICOM index of the local mirror (a full SHA-256 pass the first time)
uv run echocg inspect-masks --split val --n 50        # PNG overlays for visual QA of the sector masks
uv run echocg train --backbone resnet18 --name full-d4                        # stage 1: the VAE
uv run echocg train-embed --vae-run full-d4 --stage head                      # stage 2: the L2 head
uv run echocg train-embed --vae-run full-d4 --stage joint                     # stage 3: encoder + head
uv run echocg export-embeddings runs/full-d4-joint val --processes 8   # L2 embeddings (mu for a VAE run)
.\scripts\run_pipeline.ps1 -Name full-d4              # the four commands above in order
.\scripts\run_grid.ps1 -Stage All                     # beta / decoder / backbone grid (tables in artifacts/paper/tables)
```

`configs/base.yaml` is the base of every command even when `--config` is not given; CLI flags and
`--set key=value` override it. Each stage's run directory contains `config.yaml`, `metrics.jsonl`,
`checkpoints/best.pt`, `env.txt` and `train.log` (plus `recon/` for stage 1 and `tensorboard/`,
which the base config turns on); the embedding stages add `stage` and `parent` (the parent run and
the SHA-256 of its `best.pt`) to the checkpoint.

Runs and caches are never replaced on one's own. A run of a name that finished with the requested
configuration is skipped; one that finished with another configuration, or that was interrupted
and is started again, is an error (`--force` discards an interrupted run; checkpoints of a
completed run are compared through `config_from_stored`, so the retired SmartCacheDataset-era
fields of old runs do not matter). The DICOM index is rebuilt only by `echocg index` or
`--set refresh_index=true`: every other command reads the cached one and stops with a message
when it is missing.

## Stage 1: the VAE (training)

Stage 1's LR is a chain of `lr_steps` convergence steps at `lr * lr_decay**i`, constant inside a
step (`LrChain`): a step ends when `val_elbo` has not improved by `min_delta` (relative) for
`patience` validations or after `max_step_epochs`; the run ends after the last step or at
`max_epochs`. The LR and KL warm-ups run once, at the start of step 1. Validation reports the
ELBO at the final beta so epochs stay comparable across the KL warm-up; `best.pt` holds the
lowest validation ELBO over all steps, and `COMPLETE` records the per-step summary
(`{step, lr, epochs, best_epoch, best_val}`) and the final LR. Stage 2 drives the same chain
from the 5-shot few-shot accuracy (higher is better); stage 3 runs a fixed-length OneCycleLR
(`embed.onecycle_*`, peak `embed.max_lr` or `lr * lr_decay`).

## Datasets (MONAI)

Both corpora expose the same two layers: a raw `Dataset` of
`{"image": <dicom path>, "label": int | None}` items and a `build_dataset()` that wraps it in a
MONAI persistent dataset with the full preprocessing chain. The persistent cache holds ONE file
per clip under `<cache_dir>/<corpus>/<split>-<fingerprint>/`, written on first use (a hash of
the DICOM path is the file name): for train everything before the random frame selection (the
whole clip as uint8 `(N, 224, 224)`), for val/test the entire chain through its output adapter.
A cache hit refreshes the item's metadata (label, view, confidence) with the current raw entry,
so changed label spaces never re-decode; a changed chain parameter changes the directory through
`chain_fingerprint` instead of silently reusing stale pixels, and bumping
`transforms.PREPROCESSING_VERSION` moves every corpus to fresh directories. K-frame selection
and augmentation run per access (train). `cache_dir=null` selects no cache: a plain dataset
whose lazy reader decodes only the selected frames per access. Stage 1's trainer additionally
wraps the train dataset in a MONAI `SmartCacheDataset` RAM pool over the persistent cache
(`cache_num` > 0; see Notes -- an epoch becomes pool-sized). The trainer's train windows are
handed out as uint8 and scaled on the device (`prepare_batch_on_device`): the same floats as
the chain's `ScaleIntensityRanged` (`x / 255`), without its per-item arithmetic on the training
thread. An export decodes the selected frames of every clip once; `--processes N` (and
`EXPORT_PROCESSES` in the few-shot notebooks) decodes them with N processes whose file reads are
serialised, the frames being the chain's, as uint8.

```python
from echocg_osc import cameo, mimic_echo

train = mimic_echo.build_dataset(
    data_root, "data/splits/mimic-echoview", split="train",
    frames_per_clip=3, seed=0, cache_dir="data/persistent-cache",
)
clip, label = train[0]        # clip (3, 224, 224) float32 in [0, 1]; label = class index or None
test = cameo.build_dataset(data_root, "configs/cameo/split.csv", split="test", frames_per_clip=3)
```

* MIMIC-IV-ECHO takes the LOCAL DATASET as its base: a scan of `files/**/*.dcm`, cached as a
  parquet index keyed by the corpus root and built once by `uv run echocg index` (or
  `--set refresh_index=true`, also after new downloads); no other command starts the scan on
  its own. Place
  PhysioNet's `SHA256SUMS.txt` at the dataset root and the scan verifies every file against it:
  corrupt files are skipped with a warning listing them (re-download those from the files
  panel), files missing from the sums (version drift) stay indexed with an `unverified` count.
  Verification is incremental: verdicts are cached next to the index, so a re-scan after new
  downloads hashes only new or changed files. The
  ECHOVIEW annotations are joined by `(study_id, instance_seq)` where available; subjects come
  from `echo-study-list.csv`, so the directory layout is never interpreted. Every clip follows
  its subject's split (`echocg split` manifests, patient-level 80/20 over all annotated
  subjects); clips without any annotation stay in `train` only, with `label=None`, for
  label-free training. `label_space` selects the supervised classes: the nine designated views
  (`view9`) or the 23 raw ECHOVIEW keys (`echoview`, the VAE default; the reserved unknowns
  `a5c`/`rvinf`/`suprasternal`/`other` never receive a supervised label). `label` is `None`
  when the ECHOVIEW confidence is not above `prob_threshold` (default 0.9) or the clip is
  unannotated; such clips stay in the dataset for label-free training. Batch such datasets
  with `collate_fn=collate_cine_batches` (torch's default collate rejects `None` labels).
* CAMEO reads two committed artifacts, `configs/cameo/split.csv` (subject-level)
  and the `manifest.csv` (`subject,view,dicom_path,frame_count,split`) next to it.
  `split.csv` is converted from the official `CAMEO_Train_Test_Split.txt`
  (`load_official_split` / `convert_split_txt`: 80 training / 20 testing subjects) and
  `manifest.csv` is scanned from the dataset tree (`<subject>/<View>/*.dcm`). Regenerate
  both after a new download with
  `cameo.write_cameo_artifacts(data_root, split_txt, "configs/cameo")` (deterministic:
  an unchanged tree gives byte-identical files; a split subject without a folder or an
  unreadable DICOM raises, local deviations warn).
* `with_mask=True` returns `{"image", "mask", "label"}` with the sector mask instead of a tuple;
  `windows_per_clip=m` (val/test) stacks `m` evenly spaced windows of one clip.
* Pass the chain as a flat list (or one `Compose`): a `Compose` nested inside another counts as
  random for MONAI and would disable caching.

## Notes

* **Persistent cache (disk L1 + RAM L2).** One file per clip on the `cache_dir` drive: about 230 GB for the full
  MIMIC train split plus the val split at 224x224 (the trainer refuses a drive with less free
  space than the estimate; `cache_disk_estimate` computes it). A smaller `cache_dir` (or a
  second drive) just moves the cache; `cache_dir=null` trades disk for per-access decodes of
  the selected frames only. Stage 1 additionally wraps the train dataset in a MONAI
  `SmartCacheDataset` RAM pool (`cache_num` clips, ~4 MB each; `replace_rate` of the pool is
  replaced per epoch by background threads, `num_init_workers` / `num_replace_workers` fill and
  refresh it): the pool serves whole pre-selection clips from RAM while the random frame
  selection still runs per access. **An epoch is then `cache_num` samples, not the whole
  split** -- the window slides `cache_num * replace_rate` positions per epoch, so a full pass of
  the split takes about `split_size / (cache_num * replace_rate)` pool-epochs (logged at
  startup). `cache_num=0` disables the layer and restores the plain persistent dataset exactly;
  `cache_num` at or above the split size warns and does the same. Stages 2-3 and validation keep
  the plain persistent dataset (the PK sampler needs stable class-conditional indices).
* **Embedding stages.** Stage 2 trains only the `embed.head` (linear or MLP) on the frozen
  encoder with a batch-hard triplet loss over P-K batches (`embed.classes_per_batch` classes x
  `embed.samples_per_class` clips, one random window per clip); classes with fewer than two
  labelled clips (at the defaults `a2c_lvocc_s`, `a3c_lvocc_s`) are not trained and logged.
  Stage 3 unfreezes the encoder under a fixed-length OneCycleLR. Both monitor the 5-shot
  prototype accuracy on the labelled val clips; `best.pt` holds the best few-shot accuracy.
  The few-shot / open-set evaluation itself lives in `echocg_osc.fewshot` and the notebook.
* **TensorBoard.** On by default (`configs/base.yaml`; `tensorboard: false` or
  `--set tensorboard=false` to turn off): every epoch's scalars of stages 1-3 are written to
  `<run>/tensorboard/`: `train_*` metrics under `train/`, `val_*` under `val/`, the rest (`lr`,
  `epoch_s`, ...) at the top level, against the epoch axis. `metrics.jsonl` stays the source of
  record; the flag is an execution field, so turning it on or off never makes a finished run a
  different run. View with `tensorboard --logdir runs`.
* **Reproducibility.** Seeds fix the split, the model, the transform chain and the loader.
  A persistent cache hit returns the cached pixels and only the current metadata; every random
  decision (window start, augmentation, loader shuffle) is drawn fresh per access or per epoch
  from the seeded chain.
* **Sector masks.** The mask comes from the DICOM Ultrasound Region Calibration module when it
  passes the sanity checks, else from a threshold on the frames, else the full frame; the source
  is kept per clip (`mask_source`) and its share over the items the train cache has loaded is
  written to `env.txt` after the first epoch.
* **Throughput gate** before a long run: `uv run echocg train ... --max-epochs 2` and check that
  `train_data_wait_frac` stays low (or run the whole pipeline once with
  `.\scripts\run_pipeline.ps1 -Name smoke -SkipIndex -Smoke`).
