# echocg-osc

Code for the article on reliability-aware open-set echocardiographic view classification.
Block 1 implements training regime (a): a variational autoencoder (ImageNet backbone + latent
head, shared convolutional decoder) over the locally available MIMIC-IV-ECHO clips, trained on
masked L1 + SSIM + KL. The trusted ECHOVIEW labels are not in that loss: they label the clips
for the monitoring (prototype accuracy) and for the few-shot evaluation.
The same frame encoder is also trained inside a progressive GAN with a cardiac-cycle
constraint (`echocg train-gan`, configured by `configs/gan.yaml`: embedding of 256 there, 128
for the VAE).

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

Derived artefacts live under the gitignored `data/` (split manifests: they contain subject ids)
and `runs/` (training runs).

## Command order

```powershell
uv run echocg split                                   # patient-level 80/20 manifests -> data/splits/mimic-echoview
uv run echocg index                                   # DICOM index of the local mirror (a full SHA-256 pass the first time)
uv run echocg inspect-masks --split val --n 50        # PNG overlays for visual QA of the sector masks
uv run echocg train --backbone resnet18 --decoder D2 --beta 0.001 --name r18-D2-b1e-3
uv run echocg export-embeddings runs/r18-D2-b1e-3 --split val --processes 8   # N decoding processes
.\scripts\run_grid.ps1 -Stage All                     # beta / decoder / backbone grid (tables in artifacts/paper/tables)

uv run echocg gan-pool                                # GAN stage 0: cine timing audit, frozen pool
uv run echocg train-gan --set gan.lambda_cycle=1     # GAN: the frame encoder inside a progressive GAN
.\scripts\run_gan.ps1 -Stage Fast                     # Fast / Pilot / Full profiles of the GAN task
```

`configs/base.yaml` (the GAN: `configs/gan.yaml`) is the base of every command even when
`--config` is not given; CLI flags and `--set key=value` override it. Each run directory contains
`config.yaml`, `metrics.jsonl`, `cache_hash.jsonl`, `checkpoints/best.pt`, `recon/`, `env.txt` and
`train.log`.

Runs, the frozen pool and the caches are never replaced on one's own. A run of a name that
finished with the requested configuration is skipped; one that finished with another
configuration, or that was interrupted and is started again without `--resume`, is an error
(`--force` discards an interrupted run). A frozen pool is written again only with
`echocg gan-pool --force` (the previous lists are kept under `gan-pool-history/`), and the DICOM
index is rebuilt only by `echocg index` or `--set refresh_index=true`: every other command reads
the cached one and stops with a message when it is missing.

A GAN run (`echocg train-gan`, base file `configs/gan.yaml`) contains `config.yaml`,
`env.txt` (pool sizes and digests, cycle counters), `train.log`, `metrics.jsonl` (every
`gan.val_every` steps and at every segment end, with the few-shot accuracy at segment ends),
`cache_hash.jsonl`, `checkpoints/{last,final}.pt`, `checkpoints/seg<NN>-<r>-<fade|stab>.pt`
(one per schedule segment), `samples/` (generated and reconstructed frames per segment) and
`COMPLETE`; there is no `best.pt`. `--resume` continues an interrupted run from `last.pt`; it
refuses to continue a run with another schedule, objective or data configuration (optimiser
settings may change: a warm restart). The sample sheets and `val_rec` / `val_l1` read the
generator with BatchNorm running statistics estimated per path (prior samples with those of
prior batches, reconstructions with those of reconstruction batches): in training the generator
collects one set for both, and after a fade-in that set washes the reconstructions of unseen
clips into grey sectors although the same weights reconstruct them. `val_rec_mixed` and
`val_l1_mixed` keep the error with the statistics of training.
Every training run checks its clips against the frozen pool `gan-pool.{train,val}.txt` written
by `echocg gan-pool` and stops when a frozen list does not match. Two optional terms for a run
that does not get off the ground are off by default: `gan.lambda_l1` (an auxiliary L1 between
the encoder input and the generator output) and `gan.clip_non_mse` (a cap on the adversarial and
cycle terms, so that the reconstruction dominates first). The generator may follow a per-level
learning-rate schedule: it starts every level at `gan.lr_generator_peak` -- rising there from
`gan.lr_generator` over the first `gan.lr_warmup` steps of the level, when a warm-up is set --
and settles to `gan.lr_generator` over the stabilisation (`gan.lr_decay`: cosine or linear); the
rates of every record are in `metrics.jsonl` (`lr_g`, `lr_d`, `lr_e`), and `run_gan.ps1` takes
`-LrPeak`, `-LrWarmup`, `-LrDecay` and `-LrD`. With `gan.l2_embed` (the default of
`configs/gan.yaml`) the frame embedding is of unit length (`Encoder(embed_l2=True)`, restored
by `export.load_encoder` from the run's config): nothing in the GAN objective bounds the
scale of an embedding, and in eval mode the BatchNorm running statistics of the backbone can
blow a few dark clips up a thousand times, which every consumer of the embedding then reads
instead of its content. A resolution change starts from an output the discriminator separates
at once, and the saturated adversarial term broke the reconstruction path at 56 px in four
full runs; four switches against it, all off by default: `gan.gan_loss` (`bce` or `hinge`,
which leaves the discriminator nothing to gain beyond one unit of margin),
`gan.upsample_previous` (`nearest` or `bilinear`: how a fade-in doubles the image of the
previous level), `gan.freeze_old_steps` (the generator's blocks of the previous levels stay
frozen for the first that many steps of a level, from its fade-in on) and `gan.grad_clip_g`
(the norm the generator's gradient is clipped at). A training step takes nine cycle frames from
each of `gan.batch_clips` clips; with the cycle loss off it may take `gan.frames_per_clip` of
them at random and so hold more clips for the same number of frames (72 clips of 2 frames see
4.5 times the scenes of 16 of 9); the validation keeps `gan.val_batch_clips` clips of nine.

## Datasets (MONAI)

Both corpora expose the same two layers: a raw `Dataset` of
`{"image": <dicom path>, "label": int | None}` items and a `build_dataset()` that wraps it in a
MONAI cache dataset with the full preprocessing chain. The cache holds the whole clip as uint8
`(N, 224, 224)`; K-frame selection and augmentation run per access (train), while val/test chains
are cached end to end. The trainer's train windows are handed out as uint8 and scaled on the
device (`prepare_batch_on_device`): the same floats as the chain's `ScaleIntensityRanged`
(`x / 255`), without its per-item arithmetic on the training thread. An export decodes the
selected frames of every clip once; `--processes N` (and `EXPORT_PROCESSES` in the few-shot
notebooks) decodes them with N processes whose file reads are serialised, the frames being the
chain's, as uint8.

```python
from echocg_osc import cameo, mimic_echo

train = mimic_echo.build_dataset(data_root, "data/splits/mimic-echoview", split="train", frames_per_clip=3, seed=0)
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
* **Cardiac-cycle chain** (`echocg train-gan`). Every clip feeds nine frames of one cardiac
  cycle instead of K consecutive frames: eight at phase steps `i0 + round(j*tau/8)` and the
  closing frame `i0 + round(tau)`, with `tau = 60 fps / heart rate` in frames. The timing comes
  from the headers (`FrameTime`, else `CineRate`, else `gan.default_fps`; `HeartRate` inside
  20-250 bpm, else `gan.default_heart_rate`) in a table next to the DICOM index
  (`data/splits/index/cine-timing-<digest>.parquet`, one header read per file, cached by the
  index's file list); clips that hold no cycle are dropped. The cache still holds the whole uint8
  clip and the cycle is gathered in the collate from the cached clip (`gan.sampling=buffer`, the
  default: 1 ms per batch against 79 ms for `chain`, which draws it per clip on the training
  thread).
* **Clip store** (`clip_store_dir`, off unless set; `run_gan.ps1 -Store`). Every run used to decode
  its clips again from the dataset disk: 51 minutes for the train cache of a full GAN run and
  about 230 s for every cache swap. With a store the first run that meets a clip stores what the
  chain computes before its random part (uint8 clip, mask, metadata) under `data/clip-store`,
  keyed by the clip and by a fingerprint of the chain, and every later run reads it:
  `run_gan.ps1 -Stage Fill` fills it ahead of the runs, one process per core and in path order
  (about 4 MB per clip, 300 GB for the frozen pool). A run with a store trains on the clips a run
  without one trains on.

## Notes

* **Memory.** The whole MIMIC train split is about 45 GB as uint8 clips at 224x224. Set
  `replace_rate > 0` (with `cache_num` clips) to use a `SmartCacheDataset` instead, or lower
  `cache_rate`.
* **Reproducibility.** Seeds fix the split, the model, the transform chain and the loader.
  `SmartCacheDataset` swaps clips between epochs in a seeded order; `cache_hash.jsonl` records
  the cache composition of every epoch.
* **Sector masks.** The mask comes from the DICOM Ultrasound Region Calibration module when it
  passes the sanity checks, else from a threshold on the frames, else the full frame; the source
  is kept per clip (`mask_source`) and its share over the train cache is written to `env.txt`.
* **Throughput gate** before a long run: `uv run echocg train ... --max-epochs 2` and check that
  `train_data_wait_frac` stays low.
