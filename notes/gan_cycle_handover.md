# Handover: the GAN cycle task (progressive GAN with the cardiac-cycle constraint)

**Status 2026-12-14 23:25: no run is training. Stage 5 has two complete runs. The sixth,
`gan-full-slow-mnv4-lam0` (section 6.5.5; finished 22:20:08, 126 000 steps in 12 h 14 min): the
fifth attempt's configuration - the freeze of the generator's old blocks at every level, the
cycle loss off, the embedding on the unit sphere, `latent_dim` 256, the clip store - with, by
the author's reading of the fifth attempt ("too large LR and not enough steps", and fewer
frames per clip for a more diverse batch), 72 clips x 2 frames per step (`gan.frames_per_clip`,
`9b93720`), the encoder at 3e-5, the generator at 3e-4 -> 5e-4 -> 3e-4, the discriminator at
1e-4, and 9 000 + 18 000 steps per level. Few-shot at the segment ends: 0.441, 0.592, 0.661,
0.649, 0.596, 0.555, 0.563, 0.494, 0.473 - the fifth attempt's 0.396, 0.486, 0.659, 0.576,
0.612, 0.578, 0.489, 0.572, 0.496; the unseen clips reconstruct at every level (0.0123 at the
end of the run, below a constant image), the validation readings are steady; the few-shot falls
from level to level (the best at the end of 28 px: 0.661) and the discriminator saturates from
56 px on, the encoder trained by the reconstruction of the cached clips alone. Stage 6 has
begun (section 6.6.1, by the author's word of 22:31): `notebooks/vae_baseline_fewshot_tsne.ipynb`
now takes a run and a checkpoint per encoder row and evaluates the sixth attempt at 28 px
(`seg03-28-stab.pt`) and at the end (`final.pt`) - rule A at `k = all` 0.661 [0.629, 0.694]
and 0.475 [0.441, 0.507] against 0.718 [0.692, 0.744] for the VAE of the same backbone; the
loss sits in two frequent dark views, subcostal (recall 0.70 -> 0.24) and psax_az (0.64 ->
0.14); tables `artifacts/paper/tables/gan_fewshot_*.csv`, figures `gan_*.png`, executed
notebook under `runs/gan-baseline-fewshot-tsne/` - all new and uncommitted; the VAE family of
the notebook reproduces its committed tables byte for byte. The fifth attempt,
`gan-full-freeze-mnv4-lam0` (section 6.5.4): 84 000 steps in 8 h 33 min. The code: HEAD
`ee0da1b` (not pushed; `origin/init-repo` is at `cec1d99`), 312 tests; every finding of the
review is fixed except the three on patient-derived content that the author keeps. The earlier
attempts are in sections 6.4a-6.5.5; the diagnosis of the eval-mode BatchNorm blow-up and the
dead channels of the backbone in 6.5.1 (nothing applied after training removes it; the author
asked to hold those measurements). Open, the author's: the rest of stage 6 (the CAMEO notebook,
the cycle diagnostics, the fifth attempt, the four runs of the task), which encoder is the
deliverable, and what to do about the discriminator's saturation and the few-shot falling over
the levels. The power settings of section 5.4 are still in the long-run mode (to restore when
the task closes).** Sections 1-5 are the runbook, section 6 the results as they arrived,
section 7 what is not verified.

## 1. Goal

Train the frame encoder of the VAE inside a progressive GAN with a cardiac-cycle constraint
(`echocg train-gan`), compare it with the regime-(a) runs, and evaluate both with the few-shot /
t-SNE notebooks. Statements and plans, when present on the machine:

* `docs/tasks/gan_cycle_progressive.md` - the task statement (Russian, not edited);
* `notes/1796919308939-gan-cycle-progressive.md` - the plan note, revision 4 (Russian): the
  single source of truth for the procedure, the gates and the stop rules;
* `.kilo/plans/1796933481307-gan-cycle-local-g.md` - the execution plan (gitignored; optional).

One rule runs through the data side: **the training pool is frozen at stage 0**
(`data/splits/mimic-echoview/gan-pool.{train,val}.txt`). Every training run compares its clips
with the frozen lists and stops at a mismatch; nothing may delete or rewrite a pooled clip on
`G:` until stage 6 is done.

## 2. State

| Item | State (2026-12-11) |
| --- | --- |
| `HEAD` | `eabbdf3` on `init-repo`: the GAN code to `1c29893` (pushed), then the review fixes of 2026-12-12 - `e3e782b` runs, pools and caches are never replaced on one's own, `376ab61` one region for padding and mask, `9f55c74` the diagnostics notebook, `1ada137` learning-rate schedule of the generator, `a3ed514` clip store and buffer by default, `6f942cb` VAE train windows scaled on the device and the export decoding in processes, `6e7c9b2` docs - and of 2026-12-13 `bb6f9e1` BatchNorm statistics per path for the sheets and `val_rec`, `cec1d99` latent_dim 256 for the GAN runs, `1c66dbe` warm-up of the generator's rate, `eabbdf3` the embedding on the unit sphere, `11f8877` four switches for the resolution change, `31df78f` the frozen backbone counted from the start of the level, `9b93720` fewer frames from each clip in a step, `ee0da1b` the monitoring line without a cycle term (not pushed; `origin/init-repo` is at `cec1d99`). Both notes are uncommitted: the handover carries patient identifiers (review finding 5, kept by the author); the run of section 6.5.1 therefore records `1c66dbe+dirty`, the difference being the plan note alone |
| `src/echocg_osc/clipstore.py` | new: `ClipStore`, `ClipStores`, `FromClipStore` (the cached part of a chain served from `data/clip-store`), `fill` (one process per core) |
| `src/echocg_osc/cine.py` | new: timing resolution, frame positions, header audit, `with_cine_timing`, pool files, `freeze_pool` (refuses a frozen pool unless forced) |
| `src/echocg_osc/gan.py` | new: `Generator`, `Discriminator`, `init_gan`, losses, `cycle_loss`, schedule, `cycle_diagnostics` |
| `src/echocg_osc/train_gan.py` | new: `GanTrainer` (`setup`, `train_step`, `validate`, `fewshot`, `render_samples`, `fit`, resume), `save_gan_checkpoint`, `summarize_metrics` |
| `src/echocg_osc/transforms.py` | cycle chain (`SelectCycleFramesd`, `RandSelectCycleFramesd`, `collate_cycle_clips`, `build_cycle_chain`, `compose_cycle_dataset`) |
| `src/echocg_osc/mimic_echo.py` | `seeded_subset`, `limit_dataset`, `build_cycle_dataset` (behaviour of the existing dataset unchanged) |
| `src/echocg_osc/train.py` | `save_payload` (atomic), `RunPaths.create(..., dirs=, resume=)`, `configure_logging` / `release_handlers`, `RunPaths.samples` |
| `src/echocg_osc/config.py`, `configs/gan.yaml` | `GanConfig` (`gan` section), the base file of the GAN runs |
| `src/echocg_osc/cli.py` | commands `train-gan` and `gan-pool` |
| `scripts/run_gan.ps1` | stages `Fill` / `Pool` / `Fast` / `Pilot` / `Full`, `-Sampling`, `-LambdaCyc`, `-CacheNum`, `-ReplaceRate`, `-StepsFade`, `-StepsStab`, `-LrPeak`, `-LrWarmup`, `-LrDecay`, `-LrD`, `-Store`, `-Resume`, `-Force`, `-RefreshIndex`, `-DryRun`; a finished run is skipped by `echocg` itself, and only when its configuration equals the request |
| `README.md` | commands, GAN run directory, cycle chain and clip store paragraphs |
| `notebooks/vae_baseline_fewshot_tsne.ipynb`, `notebooks/vae_cameo_ood_fewshot_tsne.ipynb` | parameterised by `RUN_FAMILY` (`"gan"` default, `"vae"` = the former behaviour), outputs cleared; VAE-only sections run under `RUN_FAMILY == "vae"`. Since 2026-12-14 the first also takes a run and a checkpoint per encoder row (`RUNS`), and its `gan` family evaluates `gan-full-slow-mnv4-lam0` at 28 px and at the end of the schedule (section 6.6.1); uncommitted |
| `notebooks/gan_cycle_diagnostics.ipynb` | committed without outputs (`9f55c74`); smoke-tested on a toy run (section 6.7) |
| `tests/` | 86 new tests: `test_cine.py` (24), `test_gan.py` (23), `test_train_gan.py` (23), `test_transforms.py` (+9), `test_config.py` (+3), `test_train.py` (+3), `test_mimic_echo.py` (+1) |
| `uv run pytest` | **312 passed** (309 before `gan.frames_per_clip`, 308 before the freeze counted from the start of the level) |
| `configs/gan.yaml` | base of the GAN: `latent_dim` 256 since `cec1d99` (128 in every run so far), `gan.sampling` buffer, learning-rate schedule off by default |
| `uv run ruff check src tests scripts` | All checks passed |
| `uv run ruff format --check src tests scripts` | `src/echocg_osc/splits.py` reported - a drift that predates this task (file untouched); left alone |
| `.env` | `DATASET_MIMIC_IV_ECHO_PATH=G:\Datasets\mimic-iv-echo-1.0.1`, `DATASET_ECHO_VIEW_PATH=G:\Datasets\echoview-0.1` |
| scratch | `scratch/gan-cycle/` (gitignored through `/scratch/`; until 2026-12-12 12:05 `.kilo/gan-cycle/`, moved at the user's word): `tools/` (notebook and smoke scripts), `work/` (toy run, smoke outputs, probes), `console/` (console logs of background runs). `%TEMP%\kilo` is closed to the executor by a user rule, and `.kilo/` without the user's confirmation (ground rule 7) |

## 3. Ground rules

1. **Never pass `refresh_index=true` after stage 0** and never run anything with `X:` in `.env`
   once `G:` is the data root: both overwrite the X-keyed baseline caches
   (`dicom-index-2e39eee088d4.parquet`, `checksums-2e39eee088d4-e114ad735708.parquet`), the
   only record of the baseline pool and of its 33 corrupt files.
2. No mirror into `G:\Datasets` and no deletion there while the pool is frozen (adding files is
   harmless: the index cache and the frozen lists pin the pool).
3. Two training runs never in parallel. A long run is started as a background process that
   outlives the session; its state is read from `metrics.jsonl` / `COMPLETE` at scheduled
   checks, never in a waiting loop.
4. Commits only on the user's word: (1) code + config + tests + script + README, (2) notebooks
   and this note, (3) `gan_*` artefacts. No push without a separate word.
5. Before any run trained on real data, the code should be committed: `env.txt` records a bare
   `git rev-parse HEAD` (no dirty marker), so uncommitted GAN code would be reported under
   `2712eb3`, a commit without GAN code.
6. From the coverage gate on, the schedule of the full runs (`cache_num`, `replace_rate`,
   `gan.steps_fade`, `gan.steps_stab`) is the user's choice, passed through the wrapper; stage 5
   does not start before the answer.
7. **Nothing under `.kilo/` is written without the user's confirmation** (user's word,
   2026-12-12 12:11): `.kilo/` holds the Kilo configuration; the scratch of this task lives in
   `scratch/gan-cycle/` (gitignored through `/scratch/`). A scratch script that builds datasets
   takes the split dir from `cfg.split_dir` and asserts that the cached index exists there. The
   reconstruction probe of section 6.4a was first pointed at `cfg.paths.splits`: no index at that
   path, so `scan_dicom_index` began its SHA-256 pass over `G:` (read only) - twice, 11:58-12:05
   and 12:06-12:08, stopped both times before anything was written: no file under `data/` newer
   than 2026-12-11, `G:\Datasets` unchanged, the frozen lists keep their sha-256.
8. At an instability of training the run is stopped and the author is told (section 11.9 of the
   task); the loss, the coupling of the encoder and the terms are not changed on the executor's
   own.

## 4. The machine and the data

* Windows 11 Pro, RTX 5090 (32 GB, driver 621.47), Ryzen 9 9950X, 125.6 GB RAM; Python 3.12.11,
  torch 2.11.0+cu128, MONAI 1.6.2.
* **`G:` is a rotational USB HDD** ("ShuoLe Disk", UAS bridge). Measured at stage 0: 210-220 MB/s
  while the SHA-256 pass read one file after another (471 GB in 38 min), about 260 header reads
  per second in the timing audit (117 156 headers in 7 min). The rate is fine for the index and
  the cache fill; random access during training is not measured yet (stage 2).
* Power on AC, scheme "Balanced": sleep never. Original values: disk idle timeout 1 200 s
  (battery: 600 s) and USB selective suspend enabled (AC and battery). **Both were taken off on
  AC at 01:59 on 2026-12-11 for stages 2-5 and verified with `powercfg /query`** (disk 0x0, USB
  0x0, sleep 0x0 on AC); restore them after stage 5 (section 5.4).
* The dataset on `G:` is a FreeFileSync mirror of `\\digiratory_nas\home\Datasets` (`X:`). At the
  cut (01:00): 117 190 `.dcm` files, 471.0 GB, `SHA256SUMS.txt` and `echo-study-list.csv`
  present; all 59 560 files of the baseline index present. **A PhysioNet CLI download into `X:`
  was still running** (PID 26116, started 22:27:54) when the pool was cut, so the NAS keeps
  growing behind this cut.

## 5. Runbook

### 5.1 Stage 1 / 1a (done)

Code, tests, wrapper, README and notebooks as listed in section 2. Entry check before the first
edit: `HEAD 2712eb3`, clean tree, `ruff check` clean, one format drift (`splits.py`), 175 passed.
Exit check: `ruff check` clean, 261 passed, only the old format drift.

Helper scripts (`scratch/gan-cycle/tools/`, gitignored):

* `run_notebook.py` - executes a copy of a notebook with patched cells and writes the executed
  copy to scratch:
  `uv run --with nbclient --with ipykernel python scratch/gan-cycle/tools/run_notebook.py NOTEBOOK OUT.ipynb --replace OLD NEW ...`
  (the `uv run --with` launch fails intermittently with `os error -2147024786`: retry);
* `make_toy_run.py` - a toy GAN run on the synthetic cycle corpus (tiny backbone, CPU, 4 s) under
  `scratch/gan-cycle/work/toy/runs/_smoke-gan-cycle`: the stand-in of notebook smokes;
* `build_diagnostics.py`, `parameterise.py`, `nb.py` - builders of the notebooks (already run).

### 5.2 Stage 0 (done 2026-12-11 01:54)

```
uv run echocg gan-pool --set refresh_index=true        # = .\scripts\run_gan.ps1 -Stage Pool
```

Runs about 45 min on `G:` and prints nothing for the first 38 min (the SHA-256 pass is silent).
Console log: `scratch/gan-cycle/console/pool.log`; summary: `data/splits/mimic-echoview/gan-pool.json`.
Expected lines (all seen):

```
warning: 34 corrupt files skipped (SHA256SUMS.txt mismatch): ...
train: 111460 clips (4855 annotated, 106605 label-free; 0 skipped: DICOM missing)
train cycle filter: 71621 of 111460 clips hold one cycle (39610 single-frame, 229 too short, ...)
train pool frozen: 71621 clips -> gan-pool.train.txt (sha256 6abffac7...)
val: 5696 clips (1153 annotated, 4543 label-free; 1 skipped: DICOM missing)
val cycle filter: 5685 of 5696 clips hold one cycle (0 single-frame, 11 too short, ...)
val pool frozen: 5685 clips -> gan-pool.val.txt (sha256 b8b186ee...)
monitoring subset: val: 256 clips (51 annotated, 205 label-free; 1 skipped: DICOM missing)
```

Files created under `data/splits/index/`: `dicom-index-d1600474f248.parquet` (117 156 rows),
`checksums-d1600474f248-e114ad735708.parquet` (117 190 verdicts),
`cine-timing-531eeee7f74e.parquet` (117 156 rows). The two `2e39eee088d4` files kept their
timestamps of 2026-12-05 20:34:37.

**Re-running stage 0** (only on purpose, before any training run exists): the command is
incremental - the SHA-256 verdicts are cached by `(size, mtime_ns)`, so a re-run after a further
mirror hashes new and changed files only; the timing table is keyed by the index's file list, so
a changed index means a new audit of every header (7 min).

### 5.3 Stage 2, 2b, 3 (waiting for the decision of section 6.1)

```
.\scripts\run_gan.ps1 -Stage Fast            # gan-fast-512, then gan-fast-512-buffer
```

as a persistent background process with the console log under `scratch/gan-cycle/console/`.
Checks: nine segments 14 -> 224 in `metrics.jsonl` for both runs, `COMPLETE`, the §8 catalogue
of the task (losses finite, D accuracies not stuck, `val_cycle_relative_radius` away from 0,
`samples/seg*.png` readable). Stage 2b: smoke of the three notebooks on `gan-fast-512` as the
stand-in (copies under `scratch/gan-cycle/work/`, outputs redirected to scratch) and the VAE
regression (decision 17): a copy of `vae_baseline_fewshot_tsne.ipynb` with `RUN_FAMILY = "vae"`
and scratch outputs on the cached export must give `[skip]` and CSV files byte-identical to
`artifacts/paper/tables/vae_*.csv`. Stage 3: `summarize_metrics` of both profiles - step time
per resolution, `train_data_wait_frac`, cache fill seconds per clip, one few-shot evaluation -
and the gate: waiting for data > 30 % with `chain` -> every later run in `buffer`.

### 5.4 Power settings for stages 2-5 (AC only; original values in brackets)

Applied 2026-12-11 01:59; to be restored after stage 5. **Still applied on 2026-12-13 02:50**
(verified: disk 0x0, USB 0x0 on AC) although no run is active since 02:45 - left for the run
that may follow the author's decision (section 6.5); restore before the task is closed.

```
powercfg /change disk-timeout-ac 0                                                   (1200 s)
powercfg /setacvalueindex SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 48e6b7a6-50f5-4782-a5d4-53bb8f07e226 0
powercfg /setactive SCHEME_CURRENT                                                   (USB selective suspend: enabled)
```

Restore after stage 5: `powercfg /change disk-timeout-ac 20` and the same `setacvalueindex` with
`1`, then `powercfg /setactive SCHEME_CURRENT`; verify with `powercfg /query SCHEME_CURRENT
SUB_DISK DISKIDLE` and the USB GUID pair. Sleep is already "never" on AC: verify only.

### 5.5 Coverage gate, stages 4, 5, 6

After stage 3: the table of distinct clips for `cache_num` x `replace_rate` x step budget built
from measured inputs only (`P` from `gan-pool.json`, `t` and `c` from stages 2-3); the user
chooses the schedule of the four full runs. Stage 4:
`.\scripts\run_gan.ps1 -Stage Pilot -Sampling <chain|buffer>` (four `lambda_cyc` on 2 048 clips).
Stage 5: `.\scripts\run_gan.ps1 -Stage Full -LambdaCyc <lambda> -Sampling <...>` with the chosen
schedule flags. Stage 6: the notebooks in the `gan` family (export, few-shot tables, t-SNE) and
the diagnostics notebook; conclusions of both notebooks rewritten from the real tables.

## 6. Results

### 6.1 Stage 0: the data on `G:` (numbers of `gan-pool.json`)

| Quantity | Baseline (`X:`, 2026-12-05) | `G:` at the cut (2026-12-11) |
| --- | --- | --- |
| `.dcm` files on the disk | 59 593 | 117 190 |
| verified files in the index | 59 560 | 117 156 |
| `skipped_corrupt` | 33 | 34 |
| train-side datalist | 53 864 (4 855 annotated) | 111 460 (4 855 annotated, 106 605 label-free) |
| **train pool (holds one cardiac cycle)** | 39 954 of its 53 864 (13 785 single-frame) | **71 621** (39 610 single-frame, 229 too short) |
| val datalist | 5 696 | 5 696 (1 153 annotated, 4 543 label-free, 1 missing) |
| **val pool** | - | 5 685 (11 too short, 0 single-frame) |
| monitoring subset | `256 clips (51 annotated, 205 label-free; 1 skipped)` | identical |
| unreadable headers / `unverified` | - | 0 / 0 |

* **Data section for the final handover.** The training pool is 71 621 clips against the 53 864
  clips of the baseline datalist. Every clip beyond the baseline is label-free and belongs to a
  subject outside the ECHOVIEW manifests (the 4 855 annotated train clips are the same; val did
  not change: 5 696 clips, same monitoring subset). Against the 39 954 baseline clips that hold
  a cycle, the pool adds 31 667 clips (all label-free); the baseline list itself holds 13 785
  single-frame files that never entered a cycle pool. Pool digests: train
  `6abffac7a623d47eaa09bacb727727e7d535726f0c1deac9f016ea70be9b86bb`, val
  `b8b186ee8aaa8378d429e2879c285742b43283b8a6442029935e8f8b37d9fcfb`.
* **Single-frame share 33.8 % > 25 % and usable share 64.2 % < 70 %: two stop rules of the plan
  fire.** Cause: the 57 596 new files are 44.8 % single-frame (the baseline files: 23.1 %), by
  folder `p100xxxxx` 44.9 %, `p15` 45.1 %, `p18` 44.8 %, `p19` 0 %. No annotated clip is
  single-frame (0 of the manifest), val has none, and the headers are all readable: the dataset
  is not wrong, it holds more single-frame stills than the laptop copy suggested. The
  consequence is a smaller pool (71 621 instead of the 98-103 000 expected): 1.79 times the
  39 954 clips of the baseline list that hold a cycle (53 864 minus 13 785 single-frame and the
  too-short ones).
* **Corrupt files: 34 against the 33 known - not a transfer fault.** 8 of the 33 baseline files
  healed (they were truncated downloads, re-downloaded since; their `G:` copies are complete and
  verify). 9 new mismatches are partial downloads that live on the NAS: 7 have the same
  (truncated) size on `X:` and `G:` (interrupted downloads not yet repeated:
  `p10933538/s93299862` 0064-0065, `p10933538/s95097748` 0038-0039, `p15657609/s97913467`
  0059-0060, `p15660028/s99599371` 0061-0062, `p15673733/s93994681` 0035), 2 of them have grown
  on the NAS since the mirror (`95097748_0038`: 14 MB on `G:`, 76 MB on `X:`; `_0039`: 5 MB /
  9 MB). None is a baseline file, none is annotated. They are excluded from the pool; recovering
  them needs a complete download on the NAS, a mirror and a re-run of stage 0.
* Timing header statistics (117 156 files): heart rate present in 99.8 % (q01 / q50 / q99 = 45 /
  72 / 130 bpm), `FrameTime` and `CineRate` present in every multi-frame file, 99.5 % of the
  multi-frame files hold one cycle; median clip 78 frames (q25-q95: 66-116).
* `G:` throughput: see section 4.

### 6.2 Stages 2 and 3: timing profiles (2026-12-11 02:29-02:50)

`\.\scripts\run_gan.ps1 -Stage Fast`: `gan-fast-512` (chain, few-shot on) COMPLETE at 02:43:32,
`gan-fast-512-buffer` (buffer, no few-shot) COMPLETE at 02:49:53. Both went through the nine
segments 14 -> 224 px and wrote the run directory of section 8 of the task (`config.yaml`,
`env.txt`, `train.log`, `metrics.jsonl`, `cache_hash.jsonl`, `checkpoints/{last,final}.pt`, nine
`checkpoints/seg*.pt`, nine `samples/*.png`, `COMPLETE`; no `best.pt`).

*First attempt (01:59:58) failed at the first monitoring record* (step 20): `prototype_accuracy`
received its labels as a Python list instead of an array, every class mask degraded and the
broadcast failed on the real shape (51 trusted clips, 15 classes). The toy runs had hidden it:
three clips in three classes happen to broadcast. Fixed in `fc929cd` with a regression test on
that shape (262 tests); the failed log is kept as `fast-attempt1-failed.log`.

Setup lines of the second attempt (all as at stage 0): `train: 111460 clips (4855 annotated,
106605 label-free; 0 skipped: DICOM missing)`, `val: 256 clips (51 annotated, 205 label-free; 1
skipped: DICOM missing)`, both frozen pools matched (`71621 clips, sha256 6abffac7a623`, `5685
clips, sha256 b8b186ee8aaa`), train pool limited to 512 clips, 37 few-shot support and 1 236
query clips.

**Throughput (`summarize_metrics`, means per segment).**

| Resolution | Chain: s/step, wait share | Buffer: s/step, wait share |
| --- | --- | --- |
| 14 (stab, 40 steps) | 0.348, 34 % | 0.320, 3 % |
| 28 (fade 20 / stab 40) | 0.296, 20 % / 0.132, 49 % | 0.242, 2 % / 0.125, 4 % |
| 56 (fade / stab) | 0.314, 21 % / 0.175, 37 % | 0.304, 2 % / 0.178, 3 % |
| 112 (fade / stab) | 0.476, 13 % / 0.308, 21 % | 0.464, 1 % / 0.306, 2 % |
| 224 (fade / stab) | 0.809, 7 % / 0.575, 11 % | 0.808, 1 % / 0.575, 1 % |

* Whole profile, time-weighted wait share: **chain 17.9 %, buffer 1.6 %**. Pure step time of the
  280 steps: 1.7 min (chain), 1.6 min (buffer); wall time 14.2 min and 6.6 min including the
  cache fill.
* The encoder always runs at 224 px, so the step time falls with the generator's resolution only
  down to about 0.13 s; a fade-in costs 40-55 % more than a stabilisation at the same
  resolution (both branches are computed).
* **Gate (> 30 % waiting with `chain` -> `buffer`): not triggered** on the whole profile
  (17.9 %). It is exceeded in the cheap low-resolution stabilisations (34-49 %), where the cause
  is the swap stall of a 31-step cache epoch (13 clips every 31 steps); the real runs swap every
  127 (pilot) and 640 (full) steps, so their wait share will be lower still. Later runs stay on
  `chain`; `-Sampling buffer` gives the same step times with a 1-4 % wait if wanted.
* Cache fill from `G:`: 248 s and 220 s for 766 clips (train 511 whole clips, val 255) = **0.29-0.32
  s per clip** with 16 threads (first attempt: 277 s). Few-shot window cache: 383 s for 1 273
  clips = 0.30 s per clip; one few-shot evaluation: 3 s for 1 273 clips (about 420 clips/s).

**Forecast with the schedule of the task.**

| Run | Steps | Step time | Cache fill | Few-shot cache | Total |
| --- | --- | --- | --- | --- | --- |
| pilot (2 048 clips, 3 700 steps) | 1 338 s | 22 min | 12 min | 7 min | about 45 min per lambda, 3 h for four |
| full (51 000 steps) | 18 350 s | 5.1 h (chain; the profile overstates it) | 55 min (10 240 clips) | 30 min (about 6 000 clips, 15 GB as uint8) | **about 6.6 h**, 26 h for four |

The plan expected 10-11 h per full run; the machine needs about 6.6 h. Nine few-shot evaluations
add about 14 s each, 102 monitoring passes about 3 s each.

**What the 280 steps show (not a quality statement - the segments have 20-40 steps).**

* The discriminator wins everything from about step 200 on: accuracies on real and generated
  frames both 0.97-0.99 at 224 px, `L_D` 0.08 against `L_G` 15-30. The generator does not catch
  up within a 40-step segment; the 2 000-step warning of the training log is the instrument that
  matters in the long runs.
* Few-shot accuracy (13 classes, 1 088 queries, chance 0.077): 0.052, 0.142, 0.070, 0.087, 0.067,
  0.086, 0.097, 0.052, 0.069 at the nine segment ends - at chance from the first evaluation on.
  `val_proto_acc` falls from 0.431 at step 20 (ImageNet initialisation) to 0.06-0.29.
* **The encoder output collapses to one point at some records**: at steps 40 and 260 every
  validation clip has radius exactly 0 (`radius_spread 0.000`, `angle_error 45`, `relative_radius`
  undefined, `val_proto_acc 0.059`), near-collapse at step 240. Cause in the loss: a collapsed
  cycle costs about 14 (radius term 9, angle pi^2 / 2, plane and closure 0) against 20-30 for the
  poor geometry the run is in (the angle term alone 12-22), so the minimiser prefers the point
  until the reconstruction term pulls it out. This is the degeneration the pilot's criterion
  names (`val_cycle_relative_radius` not towards 0); the cycle plane and closure terms do fall
  (plane 10.8 -> 0.2, closure 5.4 -> 1.4) while the radius term rises (2.7 -> 7.2).
* Encoder gradient norms are 1e3-1e5 at every step and always clipped to 1: with Adam the
  clipping does not change the step (it rescales the gradient uniformly), so this is a
  diagnostic, not a problem.
* The buffer run follows the same trajectory as the chain run (e.g. `L_D` 1.337 / 1.338 and
  `L_E` 35.3 / 37.0 over the first 20 steps): the two paths gather the same frames.

### 6.3 Coverage gate (2026-12-11 12:40; decided 22:59)

Inputs, all measured: pool `P = 71 621` clips (`gan-pool.json`); step times per segment of the
lambda 0 pilot run with `chain` (14 px 0.126 s, 28 px 0.182 / 0.166 s, 56 px 0.275 / 0.245 s,
112 px 0.440 / 0.414 s, 224 px 0.743 / 0.596 s for fade / stab; 4.83 h of steps for the 51 000
steps of the task); `c = 0.30 s` per clip for the cache fill and the swap; 4.2 MB of uint8 cache
per clip; fixed costs 0.6 h (validation cache, few-shot window cache of about 6 000 clips, nine
evaluations, 102 monitorings). Formula: `L = N // 16`, `U = floor(S / L)`,
`R = min(ceil(N * replace_rate), P - N)`, distinct clips `min(P, N + U * R)`.

**One finding beyond the plan's arithmetic:** the swap of one cache epoch (`R * c`) lasts about as
long as the shortest epoch (640 steps at 14 px = 81 s) with the task's `replace_rate = 0.025`
(77 s) and longer than every low-resolution epoch at 0.05 and above; `update_cache()` waits for
it, so the run time grows with the rate: `swap wait h` below.

**Task budget: 51 000 steps.**

| cache_num | rate | distinct clips | trained x | RAM GB | swap s | epoch s (14 / 224 px) | swap wait h | run h | share of P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10240 | 0.025 | 30464 | 26.8 | 60.0 | 77 | 81/381 | 0.0 | 6.28 | 42.5% |
| 10240 | 0.050 | 50688 | 16.1 | 60.0 | 154 | 81/381 | 0.43 | 6.71 | 70.8% |
| 10240 | 0.075 | 70912 | 11.5 | 60.0 | 230 | 81/381 | 1.35 | 7.63 | 99.0% |
| 10240 | 0.100 | 71621 | 11.4 | 60.0 | 307 | 81/381 | 2.49 | 8.77 | 100.0% |
| 12288 | 0.025 | 32616 | 25.0 | 68.4 | 92 | 97/458 | 0.0 | 6.45 | 45.5% |
| 12288 | 0.050 | 52878 | 15.4 | 68.4 | 184 | 97/458 | 0.43 | 6.89 | 73.8% |
| 12288 | 0.075 | 71621 | 11.4 | 68.4 | 277 | 97/458 | 1.35 | 7.8 | 100.0% |
| 12288 | 0.100 | 71621 | 11.4 | 68.4 | 369 | 97/458 | 2.49 | 8.94 | 100.0% |
| 14336 | 0.025 | 34440 | 23.7 | 76.8 | 108 | 113/534 | 0.0 | 6.62 | 48.1% |
| 14336 | 0.050 | 54488 | 15.0 | 76.8 | 215 | 113/534 | 0.43 | 7.05 | 76.1% |
| 14336 | 0.075 | 71621 | 11.4 | 76.8 | 323 | 113/534 | 1.35 | 7.97 | 100.0% |
| 14336 | 0.100 | 71621 | 11.4 | 76.8 | 430 | 113/534 | 2.49 | 9.11 | 100.0% |
| 16384 | 0.025 | 36474 | 22.4 | 85.2 | 123 | 129/610 | 0.0 | 6.79 | 50.9% |
| 16384 | 0.050 | 56564 | 14.4 | 85.2 | 246 | 129/610 | 0.43 | 7.23 | 79.0% |
| 16384 | 0.075 | 71621 | 11.4 | 85.2 | 369 | 129/610 | 1.35 | 8.14 | 100.0% |
| 16384 | 0.100 | 71621 | 11.4 | 85.2 | 492 | 129/610 | 2.49 | 9.28 | 100.0% |

**Doubled budget: 102 000 steps** (1.5x in between: 76 500 steps, 7.2 h of steps).

| cache_num | rate | distinct clips | trained x | RAM GB | swap s | epoch s (14 / 224 px) | swap wait h | run h | share of P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10240 | 0.025 | 50944 | 32.0 | 60.0 | 77 | 81/381 | 0.0 | 11.11 | 71.1% |
| 10240 | 0.050 | 71621 | 22.8 | 60.0 | 154 | 81/381 | 0.86 | 11.97 | 100.0% |
| 10240 | 0.075 | 71621 | 22.8 | 60.0 | 230 | 81/381 | 2.7 | 13.81 | 100.0% |
| 10240 | 0.100 | 71621 | 22.8 | 60.0 | 307 | 81/381 | 4.98 | 16.09 | 100.0% |
| 12288 | 0.025 | 52944 | 30.8 | 68.4 | 92 | 97/458 | 0.0 | 11.28 | 73.9% |
| 12288 | 0.050 | 71621 | 22.8 | 68.4 | 184 | 97/458 | 0.86 | 12.15 | 100.0% |
| 12288 | 0.075 | 71621 | 22.8 | 68.4 | 277 | 97/458 | 2.7 | 13.98 | 100.0% |
| 12288 | 0.100 | 71621 | 22.8 | 68.4 | 369 | 97/458 | 4.98 | 16.26 | 100.0% |
| 14336 | 0.025 | 54903 | 29.7 | 76.8 | 108 | 113/534 | 0.0 | 11.45 | 76.7% |
| 14336 | 0.050 | 71621 | 22.8 | 76.8 | 215 | 113/534 | 0.86 | 12.32 | 100.0% |
| 14336 | 0.075 | 71621 | 22.8 | 76.8 | 323 | 113/534 | 2.7 | 14.15 | 100.0% |
| 14336 | 0.100 | 71621 | 22.8 | 76.8 | 430 | 113/534 | 4.98 | 16.43 | 100.0% |
| 16384 | 0.025 | 56974 | 28.6 | 85.2 | 123 | 129/610 | 0.0 | 11.62 | 79.5% |
| 16384 | 0.050 | 71621 | 22.8 | 85.2 | 246 | 129/610 | 0.86 | 12.49 | 100.0% |
| 16384 | 0.075 | 71621 | 22.8 | 85.2 | 369 | 129/610 | 2.7 | 14.32 | 100.0% |
| 16384 | 0.100 | 71621 | 22.8 | 85.2 | 492 | 129/610 | 4.98 | 16.6 | 100.0% |

**The user's decision (22:59):** objective lambda_cyc 1 with the gradient bound at kappa 1
("gan-pilot-bal-mnv4-lam1 is trainable"), for all four full runs; schedule **cache 10 240,
replace_rate 0.075** ("seems reasonable") at the step budget of the task (51 000 steps): 70 912
distinct clips = 99.0 % of the pool, each trained about 11.5 times, RAM about 60 GB, about 7.6 h
per run (31 h for four). The sampling path was not answered: `chain`, the task's default. Note
for the record: at kappa 1 the cycle term's scale is about 1e-5 - the run is trainable because
the bound keeps that term at a residue.

Reading: with the schedule of the task (10 240 / 0.025 / 51 000) a run trains on 30 464
distinct clips (42.5 % of the pool), each about 27 times, in 6.3 h; the pool is fully covered
from `replace_rate = 0.075` (7.6 h) or with cache 12 288 and 0.075 (7.8 h), and with the doubled
budget from 0.05 (12.0 h). RAM stays far below the 106 GB free in every row (85 GB at cache
16 384). The VAE baseline made 1.38 passes over its 53 864 clips. With `buffer` instead of
`chain` about one hour of waiting per run disappears (the low-resolution gather), which makes
the rates above 0.025 cheaper still. Full table: `scratch/gan-cycle/work/coverage_table.csv`.

### 6.4 Pilot and full runs

`\.\scripts\run_gan.ps1 -Stage Pilot -Sampling chain` started 2026-12-11 07:06 as a persistent
background process (`bgp_2634703b1001PHDcw9vZjccgMY`, console log
`scratch/gan-cycle/console/pilot.log`): `gan-pilot-mnv4-lam{0, 0.1, 1, 10}` in this order, each
2 048 clips, 3 700 steps, about 45 min by the forecast of section 6.2. Selection criterion of
the task: `val_fewshot_acc` at the end of the last segment in the absence of cycle degeneration
(`val_cycle_relative_radius` not towards 0, `val_cycle_angle_error_deg` falling over the 224 px
segments); read with `notebooks/gan_cycle_diagnostics.ipynb` (section 11 of the notebook).

Setup of `gan-pilot-mnv4-lam0`: `data ready in 687 s` (2 302 clips, 0.30 s per clip), few-shot
protocol 132 support and 1 236 query clips, training from 07:17:00.

**Convergence check (user's instructions of 07:10 and 07:24).** The user asked to watch whether
the GAN converges and, if it does not progress, to interrupt the pilot and (a) add an auxiliary
L1-like loss between the encoder input and the generator output and (b) clip the non-MSE losses
so that the reconstruction dominates at first. Both are implemented and committed, off by
default (the objective of the task is unchanged):

* `gan.lambda_l1` (`2bf5355`; `run_gan.ps1 -LambdaL1 <w>`): unmasked `mean |G(h) - x|` in the
  encoder and the generator step; the unweighted value is always logged (`train_l1`, `val_l1`);
* `gan.clip_non_mse` (`35e6d12`; `-ClipNonMse <cap>`): the adversarial and cycle terms of the
  encoder and generator losses are capped at a loss value; above the cap a term counts as the
  cap and keeps a gradient scaled by `cap / term`. A plain `clamp` was rejected: it would switch
  the gradient off above the cap and freeze the cycle loss there for good. The raw adversarial
  terms are logged (`train_adv_e`, `train_adv_g`).

*Verdict on the first pilot run (lambda_cyc = 0): the GAN trains - no interrupt.* With segments
of 500 steps the picture of the 280-step profile disappears:

| step | px | D acc real / fake | `train_l_rec` (mean) | `val_rec` | `val_fewshot_acc` |
| --- | --- | --- | --- | --- | --- |
| 500 | 14 | 0.53 / 0.46 | 0.0855 | 0.118 | 0.251 (17 classes, 1 203 queries; chance 0.059) |
| 800 | 28 fade | 0.47 / 0.46 | 0.0442 | 0.037 | 0.144 |
| 1000 | 28 stab | 0.44 / 0.44 | 0.0282 | 0.025 | - |
| 1300 | 28 stab | 0.46 / 0.46 | 0.0192 | 0.018 | 0.252 |
| 1500 | 56 fade | 0.70 / 0.71 | 0.0391 | 0.039 | - |
| 1600 | 56 fade | 0.41 / 0.41 | 0.0378 | 0.038 | 0.183 |

The discriminator stays balanced, the masked reconstruction falls inside every stabilisation
segment, the samples at 28 px (`samples/seg03-28-stab.png`) show echo-like generated frames and
reconstructions with the sector and the main structures of their targets, and the encoder keeps
a class structure four times above chance. The encoder gradient norm is 0.01-0.4 without the
cycle loss (1e3-1e5 with it in the 280-step profile): the large norms and the collapses belong
to the cycle term. Whether the runs with lambda_cyc > 0 stay stable is what the next three pilot
runs show; the two remedies are held for that case. The remedies were not needed for lambda 0.

**`gan-pilot-mnv4-lam0` COMPLETE (07:05:35-07:57, about 52 min).**

| Segment end (step) | px | D acc real / fake | `train_l_rec` | `val_rec` | `val_fewshot_acc` |
| --- | --- | --- | --- | --- | --- |
| 500 | 14 | 0.53 / 0.46 | 0.0855 | 0.118 | 0.251 |
| 800 | 28 | 0.47 / 0.46 | 0.0442 | 0.037 | 0.144 |
| 1300 | 28 | 0.46 / 0.46 | 0.0192 | 0.018 | 0.252 |
| 1600 | 56 | 0.41 / 0.41 | 0.0378 | 0.038 | 0.183 |
| 2100 | 56 | 0.48 / 0.47 | 0.0259 | 0.026 | 0.208 |
| 2400 | 112 | 0.58 / 0.57 | 0.0436 | 0.038 | 0.175 |
| 2900 | 112 | 0.54 / 0.53 | 0.0283 | 0.027 | 0.156 |
| 3200 | 224 | 0.84 / 0.84 | 0.0456 | 0.043 | 0.165 |
| 3700 | 224 | 0.65 / 0.64 | 0.0405 | 0.043 | **0.164** |

* Final record: `val_fewshot_acc` 0.164 (17 classes, 1 203 queries; chance 0.059), `val_proto_acc`
  0.373, cycle geometry untrained as expected without the cycle loss (`val_cycle_relative_radius`
  4.78, `val_cycle_angle_error_deg` 60.7, `val_cycle_closure` 1.70); `COMPLETE`:
  `{"lambda_cycle": 0.0, "sampling": "chain", "steps": 3700, "final_val_fewshot_acc": 0.1638}`.
* Converges from 14 to 112 px: balanced discriminator at every record, reconstruction falling
  inside every stabilisation segment, echo-like samples at 28 px.
* **Weak at 224 px.** The masked reconstruction stays near the cost of predicting black
  (0.0405-0.0456; a slowly moving 11 % over the 500 stabilisation steps), the reconstructions
  show a few bright landmarks on black (`samples/seg09-224-stab.png`), the prior samples `G(z)`
  are grey texture. Few-shot accuracy does not grow with the resolution (0.25 at 28 px, 0.16 at
  the end). This is the weak spot the auxiliary L1 term addresses; the full schedule has 14 times
  more steps at 224 px (4 000 + 7 000) than this pilot.
* Provenance: the run started on the code of `fc929cd` (clean tree apart from notebooks and
  notes); its `COMPLETE` names `35e6d12` because the hash was read at the end of the run - fixed
  in `2c0188c`. The runs that follow started on `35e6d12` (lambda 0.1) and `2c0188c` (lambda 1,
  10): the same training code, the options off.

**`gan-pilot-mnv4-lam0.1` COMPLETE (07:57-08:41): the cycle loss collapses the encoder.** The
adversarial game is healthy (discriminator balanced at every record, 0.46-0.86), the masked
reconstruction trains as in the lambda 0 run - and the embeddings lose every class structure
from the first segment at 28 px on:

| Segment end (step) | px | D acc real / fake | `train_l_rec` | `val_cycle_relative_radius` | `val_cycle_angle_error_deg` | `val_proto_acc` | `val_fewshot_acc` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | 14 | 0.52 / 0.50 | 0.0693 | 3.77 | 68.6 | 0.118 | 0.051 |
| 800 | 28 | 0.50 / 0.48 | 0.0391 | collapse (radius exactly 0) | 45.0 | 0.059 | 0.047 |
| 1300 | 28 | 0.46 / 0.47 | 0.0323 | 0.29 | 47.4 | 0.078 | 0.063 |
| 1600 | 56 | 0.48 / 0.47 | 0.0419 | 0.30 | 45.9 | 0.059 | 0.055 |
| 2100 | 56 | 0.53 / 0.51 | 0.0334 | 0.81 | 54.6 | 0.098 | 0.061 |
| 2400 | 112 | 0.61 / 0.59 | 0.0391 | 1.38 | 45.9 | 0.059 | 0.050 |
| 2900 | 112 | 0.58 / 0.59 | 0.0368 | 0.91 | 46.9 | 0.098 | 0.049 |
| 3200 | 224 | 0.70 / 0.68 | 0.0454 | 1.00 | 47.6 | 0.098 | 0.052 |
| 3700 | 224 | 0.61 / 0.60 | 0.0462 | 1.27 | 45.4 | 0.059 | **0.050** |

* Few-shot at every segment end: 0.047-0.063 against a chance of 0.059; `COMPLETE`:
  `"final_val_fewshot_acc": 0.0499`. The relative radius stays at 0.29-1.38 (1.95-5.6 without the
  cycle loss) and the angle error at 45-55 degrees (45 = the collapsed cycle). Train cycle terms:
  plane 0.01-0.15, radius 8.5-9.3 (9 = every radius at the floor), angle 6.5-9.4, closure
  0.3-1.6 - the cycle loss (15-18) sits at its degenerate minimum.
* Cause: the cycle loss is minimised by a point (about 14 against 18-27 for the real geometry of
  an untrained encoder, and nothing in it keeps clips apart: it is scale-invariant and constrains
  the nine frames only), and its gradient (norm 216-4400) is four orders of magnitude above the
  reconstruction and adversarial gradients of the encoder (0.01-0.2 in the lambda 0 run), so the
  encoder follows it alone. This is the degeneration the task names ("relative radius towards
  0"): by the criterion of stage 4 every lambda > 0 fails and lambda_cyc = 0 is the only admissible
  value - i.e. the GAN without its cycle constraint.
* Provenance: the run started on the code of `35e6d12`; its `COMPLETE` names `e042920` (the
  provenance fix `2c0188c` came after its start and reads the hash at setup). Whole-run wait share
  with `chain`: 20.9 %.

**Decision (08:41, under the user's standing instructions).** This is the "no progress" case the
user asked to act on (interrupt; add the auxiliary L1; possibly clip the non-MSE losses). The
pilot was stopped before `gan-pilot-mnv4-lam1` and `lam10` repeated the picture (an empty
`runs/gan-pilot-mnv4-lam1` stub of six seconds is left; the same wrapper command completes the
pilot later, completed runs are skipped). In their place three variants of the objective, as
separate run sets (background process `bgp_2639f32f0001ty40F8LpkToJ64`, console logs
`scratch/gan-cycle/console/pilot-l1.log` and `pilot-clip.log`), each 2 048 clips and 3 700 steps:

1. `gan-pilot-l1-mnv4-lam1`: lambda_cyc 1 + `gan.lambda_l1 = 1` - does the L1 keep the
   representation from collapsing?
2. `gan-pilot-l1-mnv4-lam0`: lambda_cyc 0 + `gan.lambda_l1 = 1` - does the L1 fix the weak 224 px
   reconstruction?
3. `gan-pilot-clip-mnv4-lam1`: lambda_cyc 1 + `gan.clip_non_mse = 0.3` - does the cap keep it?

*Variant 1, `gan-pilot-l1-mnv4-lam1` (lambda_cyc 1 + L1), records to step 2900: collapsed from
the first record on.* Validation radius exactly 0 at steps 500-1500, later a line through the
centre instead of a cycle (angle error pinned at 45.5 degrees, radius spread 0.0), few-shot
0.024-0.058 (chance 0.059), `val_proto_acc` 0.06-0.20, encoder gradient 25 000-63 000. The
masked reconstruction is not better than without the L1 (0.057 / 0.036 / 0.035 / 0.032 at steps
500 / 800 / 1000 / 1300 against 0.069 / 0.039 / 0.036 / 0.032 for lambda 0.1); `train_l1` falls
from 0.099 to 0.046. **The auxiliary L1 does not keep the encoder from collapsing**: it is a
reconstruction term and reaches the encoder only through the generator; the cycle gradient
(1e3-1e5) is untouched.

*Variant 1 complete (08:43-09:25): `final_val_fewshot_acc` 0.047 - collapsed from the first
record to the last (validation radius exactly 0 at the 224 px stabilisation); `val_l1` at 224 px
0.04-0.13. Auxiliary L1 + lambda_cyc 1 is not a remedy.*

*Variant 2, `gan-pilot-l1-mnv4-lam0` (lambda_cyc 0 + L1), records to step 2000: the encoder stays
healthy and the reconstruction improves moderately.*

| step | px | `train_l_rec` lambda 0 -> with L1 | `val_rec` lambda 0 -> with L1 | `val_fewshot_acc` lambda 0 -> with L1 | relative radius with L1 |
| --- | --- | --- | --- | --- | --- |
| 500 | 14 | 0.0855 -> 0.072 | 0.118 -> 0.075 | 0.251 -> 0.303 | 0.96 |
| 800 | 28 | 0.0442 -> 0.035 | 0.037 -> 0.033 | 0.144 -> 0.204 | 3.62 |
| 1300 | 28 | 0.0192 -> 0.024 | 0.018 -> 0.021 | 0.252 -> 0.264 | 3.20 |
| 1600 | 56 | 0.0378 -> 0.033 | 0.038 -> 0.031 | 0.183 -> 0.155 | 2.62 |
| 2000 | 56 | 0.0310 -> 0.024 | 0.025 -> 0.019 | - | 2.81 |

Discriminator balanced (0.43-0.72), encoder gradient 0.02-0.19.

*Variant 2 complete (09:25-10:09): at 224 px the L1 changes nothing.*

| step (224 px) | `train_l_rec` lambda 0 -> with L1 | `val_rec` lambda 0 -> with L1 | `val_fewshot_acc` lambda 0 -> with L1 |
| --- | --- | --- | --- |
| 3000 | 0.046 -> 0.045 | 0.046 -> 0.042 | - |
| 3200 | 0.046 -> 0.045 | 0.043 -> 0.044 | 0.165 -> 0.198 |
| 3500 | 0.045 -> 0.044 | 0.045 -> 0.045 | - |
| 3700 | 0.040 -> 0.044 | 0.043 -> 0.046 | 0.164 -> **0.106** |

`val_l1` at the end 0.057, `val_proto_acc` 0.431 (0.373 without L1), `final_val_fewshot_acc`
0.106. The samples (`gan-pilot-l1-mnv4-lam0/samples/seg09-224-stab.png`) show the same sparse
landmarks on black as without the L1; the prior samples are dark sectors with faint structure
instead of grey texture. **The auxiliary L1 does not repair the 224 px reconstruction within the
800 steps the pilot spends there**, and its gain at low resolutions does not reach the final
few-shot accuracy. The weakness at 224 px is a matter of steps: the full schedule spends 11 000
steps there against 800 in the pilot - to be read on the first full run, or addressed by a
different schedule (the coverage gate).

*Gradient bound (`1c29893`): `gan.balance_grads = kappa`* (`run_gan.ps1 -BalanceGrads <kappa>`) -
the form of "reconstruction dominant" that acts on the measured cause. In the encoder step the
adversarial and the cycle term are each scaled so that their gradient towards the embedding is at
most `kappa` times the reconstruction gradient's (masked MSE + auxiliary L1); the applied scales
are logged (`train_scale_adv_e`, `train_scale_cycle`). A reconstruction gradient of exactly zero
(a saturated generator output) leaves the terms unscaled instead of switching the encoder off.
Off by default. Not yet run; the plan is one pilot run `gan-pilot-bal-mnv4-lam1` (lambda_cyc 1,
`kappa = 1`) after the three variants.

*Variant 3 complete (10:09-10:57), `gan-pilot-clip-mnv4-lam1` (lambda_cyc 1 + cap 0.3): delayed,
not prevented.* The cap lowers the encoder gradient from 1e3-1e5 to 41-189 (the cycle term scaled
by about 1/60, as expected) and the first three records are still healthy (relative radius
2.4-3.8, few-shot 0.081-0.090); from step 1300 on the run is collapsed like lambda 0.1: relative
radius 0.21-2.3 with a radius spread of 0.02-0.2, angle error 45-52 degrees, few-shot
0.048-0.061, `val_proto_acc` 0.04-0.10, `final_val_fewshot_acc` 0.052. A reduced cycle gradient
of about 100 is still five hundred times the reconstruction gradient: the loss-value cap behaves
like lambda_cyc of about 0.02.

*Gradient-bound run `gan-pilot-bal-mnv4-lam1` (lambda_cyc 1, kappa = 1), records to step 2500:
the encoder stays healthy - and the cycle term is switched off by the bound.*

| step | px | `train_scale_cycle` | `train_scale_adv_e` | `train_cycle` (plane / radius / angle / close) | `val_rec` | `val_proto_acc` | relative radius | `val_fewshot_acc` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | 14 | 0.0001 | 0.96 | 24.4 (2.9 / 2.4 / 15.7 / 3.3) | 0.089 | 0.353 | 1.63 | 0.124 |
| 800 | 28 | 0.0000 | 0.30 | 23.8 (1.3 / 3.3 / 15.8 / 3.4) | 0.031 | 0.235 | 0.74 | 0.101 |
| 1300 | 28 | 0.0000 | 0.77 | 21.4 (1.0 / 3.1 / 14.1 / 3.2) | 0.032 | 0.451 | 3.04 | 0.160 |
| 2100 | 56 | 0.0000 | 0.90 | 18.7 (1.1 / 3.0 / 11.3 / 3.3) | 0.038 | 0.392 | 0.83 | 0.194 |
| 2400 | 112 | 0.0000 | 0.59 | 19.6 (1.0 / 3.0 / 12.5 / 3.1) | 0.020 | 0.451 | 0.96 | 0.220 |

* The bound keeps the class structure (few-shot 0.10-0.22, as the lambda 0 run; discriminator
  balanced 0.44-0.73; encoder gradient 0.04-0.42) and the reconstruction is as good as without
  the cycle loss.
* **`train_scale_cycle` is about 1e-4**: the cycle term's gradient towards the embedding is four
  to five orders of magnitude above the reconstruction gradient's, so bounding it at parity
  removes it. The cycle geometry changes as slowly as in the lambda 0 run (angle term 15.7 ->
  11-12, validation angle error 51-64 degrees): the bound at kappa = 1 is the GAN without an
  effective cycle loss. The adversarial term of the encoder is bounded mildly (scale 0.3-0.96).
* Complete (10:59-11:47): `final_val_fewshot_acc` 0.150 (lambda 0: 0.164); few-shot at the nine
  segment ends 0.124, 0.101, 0.160, 0.155, 0.194, 0.220, **0.326** (112 px), 0.168, 0.150;
  relative radius 0.96-2.4, angle error 48-64 degrees, `train_scale_cycle` 0.0 (at most 1e-5)
  throughout. **kappa = 1 is the GAN without an effective cycle loss**: as healthy as lambda 0,
  no cycle geometry learned.
* The kappa probe (11:53-13:40): a cycle gradient shrunk to 1e-4 of its size still erodes the
  class structure, and no configuration learns a cycle.

| run | kappa | `train_scale_cycle` | few-shot at the nine segment ends | final | relative radius | angle error |
| --- | --- | --- | --- | --- | --- | --- |
| `gan-pilot-bal-mnv4-lam1` | 1 | <= 1e-5 | 0.124, 0.101, 0.160, 0.155, 0.194, 0.220, 0.326, 0.168, 0.150 | **0.150** | 0.96-2.4 | 48-64 |
| `gan-pilot-bal10-mnv4-lam1` | 10 | <= 2e-4 | 0.075, 0.059, 0.147, 0.073, 0.086, 0.101, 0.085, 0.061, 0.048 | **0.048** | 1.8-4.3 | 55-75 |
| `gan-pilot-bal100-mnv4-lam1` | 100 | 0.02, then <= 1e-4 | 0.041, 0.069, 0.077, 0.060, 0.091, 0.145, 0.099, 0.085, 0.036 | **0.036** | 1.2-4.2 | 67-77 |

At kappa 10 and 100 the raw ratio of the cycle gradient to the reconstruction gradient grows to
1e5-1e6 during training, so the bound keeps the term at 1e-4-1e-5 of itself - and that residue
is already enough to wear the class structure down over 3 700 steps (kappa 10 ends at chance,
kappa 100 sits at chance throughout; `val_proto_acc` 0.18-0.37). The point collapse (radius 0,
angle error 45) does not occur, but neither does any cycle geometry: the train cycle loss stays
at 29-33 with kappa 100 and the validation angle error never falls below 55 degrees. The encoder
gradient under the bound (0.01-0.87) is of the size of the reconstruction gradient alone.

**Closing verdict of the remedy series.** Every configuration in which the cycle loss has a
gradient at the embedding loses the class structure - quickly through the point collapse
(unbounded, L1, loss-value cap) or slowly through erosion (gradient bound at kappa 10 and 100);
none learns a cycle within the pilot's 3 700 steps. The only healthy pilot runs are those
without an effective cycle loss: lambda_cyc 0 (final few-shot 0.164) and the gradient bound at
kappa 1 (0.150). By the criterion of stage 4 (few-shot at the end in the absence of
degeneration) the admissible choice is **lambda_cyc = 0** - the GAN without its cycle
constraint. The remedies asked for (auxiliary L1, cap on the non-MSE losses) and the gradient
bound are implemented and committed, all off by default; none of them makes the cycle loss
usable at this schedule. A cycle loss that can be trained would need a different construction
(its global minimum is the collapsed cycle: it is scale-invariant and nothing keeps clips
apart) - the author's decision.

**Pilot balance (all runs: 2 048 clips, 3 700 steps, chain, MobileNetV4-Conv-S).**

| run | lambda_cyc | remedy | encoder | final few-shot (chance 0.059) |
| --- | --- | --- | --- | --- |
| `gan-pilot-mnv4-lam0` | 0 | - | healthy | **0.164** |
| `gan-pilot-mnv4-lam0.1` | 0.1 | - | collapsed | 0.050 |
| `gan-pilot-l1-mnv4-lam1` | 1 | auxiliary L1 | collapsed | 0.047 |
| `gan-pilot-l1-mnv4-lam0` | 0 | auxiliary L1 | healthy, 224 px unchanged | 0.106 |
| `gan-pilot-clip-mnv4-lam1` | 1 | cap on the loss value (0.3) | collapsed from step 1300 | 0.052 |
| `gan-pilot-bal-mnv4-lam1` | 1 | gradient bound, kappa 1 (cycle off) | healthy | 0.150 |
| `gan-pilot-bal10-mnv4-lam1` | 1 | gradient bound, kappa 10 | eroded to chance | 0.048 |
| `gan-pilot-bal100-mnv4-lam1` | 1 | gradient bound, kappa 100 | at chance throughout | 0.036 |

Not run: the original pilot at lambda_cyc 1 and 10 without remedy (it collapsed at 0.1 and 1
with L1; `run_gan.ps1 -Stage Pilot` completes them if wanted - finished runs are skipped). Open
in every run: the weak 224 px reconstruction (masked MSE about 0.045, sparse landmarks on
black) after the 800 steps the pilot spends at 224 px; the full schedule spends 11 000 there.

The GPU is free since 13:40; nothing runs until the user decides (objective, sampling path,
schedule - sections 6.3 and 6.4).

What was expected from the arithmetic held: the loss-value cap scales the cycle term by about 1/60, which leaves its gradient far above the reconstruction's - variant 3 delayed the collapse instead of preventing it.

### 6.4a Full runs (stage 5)

First run alone, as the task asks ("make sure by the curves that training is going, then the
other three"): `gan-full-mnv4-lam1` started 2026-12-11 23:01:14 as background process
`bgp_266b1f1e2001j3Dn6B8taDhj53` (console log `scratch/gan-cycle/console/full-mnv4-lam1.log`):

```
uv run echocg train-gan --config configs/gan.yaml --name gan-full-mnv4-lam1 --device cuda
    --set gan.lambda_cycle=1 --set gan.balance_grads=1 --set replace_rate=0.075
```

`config.yaml`: cache 10 240, replace_rate 0.075, steps_fade 4 000, steps_stab 7 000, lambda_cycle
1.0, balance_grads 1.0, lambda_l1 0, clip_non_mse null, sampling chain. Setup lines as at stage 0
(111 460 train-side clips, 71 621 in the cycle pool, both frozen pools matched: sha-256
`6abffac7a623`, `b8b186ee8aaa`). A first launch at replace_rate 0.025 (22:59) was stopped during
its cache fill, before any step, when the user named 0.075. Forecast: cache fill until about
23:52, first record (step 500) shortly after, the end of the 14 px segment around 00:40 plus
about 30 min for the few-shot window cache (about 6 100 clips), end of the run around 06:45.

First records (00:05): `data ready in 3042 s: train cache 10240 clips (smart cache,
replace_rate 0.075), val 255 clips`; few-shot protocol 5 097 support and 1 236 query clips.

| step | px | `train_step_s` | wait share | wall s/step | D acc real / fake | `train_l_rec` | `val_rec` | `val_proto_acc` | relative radius |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 500 (23:56:56) | 14 | 0.393 | 50 % | 0.59 | 0.50 / 0.49 | 0.0957 | 0.088 | 0.353 | 0.45 |
| 1000 (00:01:49) | 14 | 0.380 | 54 % | 0.59 | 0.46 / 0.46 | 0.0965 | 0.070 | 0.412 | 1.72 |

`train_scale_cycle` 0.0001 (the bound, as in the pilot), `train_scale_adv_e` 0.91-0.95, encoder
gradient 0.11-0.25. At 14 px the run is bound by data, not by compute: 768 clips are swapped per
640-step epoch (230 s of reading against 81 s of steps), so a wall-clock step costs 0.59 s
against 0.13 s of computation - the `swap wait` column of section 6.3. On forecast: about 7.6 h.

**Check at 01:48 (2026-12-12): alive and on the course of the pilot; the 14 px segment closed
and the run is in the fade-in at 28 px (step 10 000 of 51 000).** Worker pid 4720 (41.5 GB), GPU
72 % at 4.7 GB and 52 degrees.

* 14 px segment closed at 01:19:52 (`seg01-14-stab.pt`): 7 000 steps in 3 495 s (0.50 s/step)
  plus 1 778 s for the first few-shot evaluation - `few-shot windows cached in 1750 s` (6 333
  clips, 0.28 s per clip), 28 s for the evaluation itself. The cache is kept in memory; the eight
  evaluations to come cost about 30 s each.
* 14 px, steps 500-7000: discriminator balanced at every record (0.45-0.50 / 0.46-0.49),
  `train_l_rec` 0.096 -> 0.026, `val_rec` 0.088 -> 0.025, `train_scale_cycle` 5.5e-5-7.8e-5 (the
  bound, as in the pilot), encoder gradient 0.09-0.25, finite losses throughout. No collapse:
  relative radius 0.32-1.94 without a trend, angle error 49-71 degrees; `val_proto_acc` 0.20-0.53
  on 51 clips.
* **First few-shot: 0.102 over 20 classes, 1 236 queries (chance 0.05).** Not the pilot's
  protocol (5 097 support clips against 37, chance 0.05 against 0.059), and the pilot's first
  value (0.124; lambda 0: 0.251) was taken after 500 steps only. The full run spends 7 000 steps
  at 14 px, where the reconstruction needs no class: 0.102 is at the level of the pilot's second
  evaluation (0.101 at 28 px), above chance and below the pilot's final 0.150. The pilot's values
  rose with the resolution (0.16 at 28 px, 0.19-0.20 at 56 px, 0.22-0.33 at 112 px); the next
  read is the end of the 28 px stabilisation (about 03:00).
* 28 px fade-in: the transient of every fade-in. D wins against the prior samples at first
  (step 7 500, alpha 0.125: 0.98 / 0.98, `L_D` 0.22, `L_G` 4.89); the generator catches up
  within 1 000 steps (0.77 / 0.81 at 8 000, then 0.43-0.47 / 0.44-0.47 to step 10 000, `L_D`
  1.8-2.0, `L_G` 0.85-0.91); no streak warning (its threshold is 2 000 consecutive steps).
  `train_grad_d` 33-53 from step 8 000 on (5.2 at 7 500) - the unclipped norm, the same in the
  pilot (41-58 at 28 px, 61-148 at 56 px, 185-271 at 112 px, 365-1 192 at 224 px); Adam is
  scale-invariant, so a diagnostic. `val_rec` 0.038, 0.015, 0.014, 0.015, 0.044 (one record),
  0.013; relative radius 0.51-1.75; `val_proto_acc` 0.20-0.65.
* Samples (`seg01-14-stab.png`): the prior samples at 14 px are a few bright pixels (a sector is
  4-6 px at this size); the reconstructions of the four monitoring clips are one generic outline
  (a flat-topped sector with bright corner dots) where the targets differ (fan, left blob,
  triangle, wide sector) - the picture of the pilot's 14 px sheet. Whether the frames are
  echo-like is to be read on the 56 px and 224 px sheets.
* Timing: a cache epoch of 640 steps costs 320-350 s of wall time at 14 and 28 px alike; the
  swap of 768 clips dominates there (`train_step_s` 0.10 s in a window without a swap, 0.36-0.42
  in one with), and the 28 px fade-in runs at 0.55-0.64 s/step.

| step (time) | px | `train_step_s` | wait share | wall s/step | D acc real / fake | `train_l_rec` | `val_rec` | `val_proto_acc` | relative radius |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7000 (01:19:47) | 14 | 0.098 | 64 % | 0.16 (0.50 over the segment) | 0.45 / 0.49 | 0.0262 | 0.025 | 0.353 | 0.83 |
| 7500 (01:25:03) | 28, alpha 0.125 | 0.423 | 41 % | 0.62 | 0.98 / 0.98 | 0.0243 | 0.038 | 0.255 | 1.62 |
| 8000 (01:30:25) | 28, alpha 0.250 | 0.419 | 49 % | 0.64 | 0.77 / 0.81 | 0.0206 | 0.015 | 0.549 | 0.51 |
| 8500 (01:35:36) | 28, alpha 0.375 | 0.401 | 50 % | 0.62 | 0.43 / 0.44 | 0.0127 | 0.014 | 0.647 | 1.00 |
| 9000 (01:39:55) | 28, alpha 0.500 | 0.322 | 50 % | 0.52 | 0.47 / 0.47 | 0.0122 | 0.015 | 0.510 | 0.61 |
| 9500 (01:42:43) | 28, alpha 0.625 | 0.209 | 50 % | 0.34 | 0.47 / 0.46 | 0.0134 | 0.044 | 0.196 | 1.75 |
| 10000 (01:48:02) | 28, alpha 0.750 | 0.416 | 49 % | 0.64 | 0.46 / 0.46 | 0.0117 | 0.013 | 0.647 | 1.75 |

Forecast of the segment ends, from step 10 000 at 01:48 (0.55 s/step up to 112 px, 0.8 s in the
224 px fade-in, 0.65 s in its stabilisation): 28 px fade 01:58, 28 px stabilisation 03:03, 56 px
fade 03:40, 56 px stabilisation 04:44, 112 px fade 05:23, 112 px stabilisation 06:27, 224 px
fade 07:20, **end of the run about 08:35-09:15** - not 06:45 as forecast above: the 768 clips
swapped per cache epoch cost about 230 s wherever the steps themselves take less. Next check
about 04:50.

**Check at 04:50-04:57 (2026-12-12): unstable at 56 px. The run was stopped at step 29 000, the
end of the fifth segment, as section 11.9 of the task demands ("at an instability of training -
stop and report to the author"); the other three are not launched: the gate of stage 5 ("make
sure by the curves that training is going") is not passed.** The process tree was terminated at
04:57:19, after the record of step 29 000 and its few-shot evaluation had been written
(04:55:35-36); the GPU has been free since. No `COMPLETE`, no `final.pt`: `metrics.jsonl` holds
58 records (steps 500-29 000), `checkpoints/` the five segment files and `last.pt` of step
29 000, `samples/` five sheets. The entry was completed at 12:40, after a pause of the session
from 04:58 to 11:52.

Few-shot at the five segment ends (20 classes, 1 236 queries, chance 0.05): **0.102, 0.294,
0.380, 0.037, 0.087**; the pilot `bal-mnv4-lam1` at the same points: 0.124, 0.101, 0.160, 0.155,
0.194. The class structure grew through 28 px to 2.4 times the pilot's value at the same point,
broke in the 56 px fade-in and did not come back.

* 28 px fade-in and stabilisation (steps 7 001-18 000): healthy at every record. Discriminator
  0.46-0.48 / 0.46-0.47, `L_D` 1.62-1.96, `train_l_rec` 0.024 -> 0.0054 (0.0054-0.0101 in the
  stabilisation), `val_rec` 0.010-0.016, `val_proto_acc` 0.35-0.80, relative radius 0.27-2.64,
  angle error 40-47 degrees, `train_scale_cycle` 4e-5-6e-5, `train_scale_adv_e` 0.93-1.00,
  encoder gradient 0.03-0.09, generator gradient 0.8-1.9. Segments closed at 01:58:46 and
  03:00:44. Sample sheet `seg03-28-stab.png`: the prior samples are echo-like sectors (apical,
  long-axis, subcostal); the reconstructions are dim grey ellipses with the corner dots - weak,
  as in the pilot.
* 56 px fade-in (steps 18 001-22 000): the discriminator wins and stays won. Accuracies 0.97 /
  0.97, 0.98 / 0.98, 0.95 / 0.96, 0.91 / 0.91 (alpha 0.125-0.50), then 0.82, 0.69, 0.69, 0.80
  (alpha 0.62-1.00); `L_D` 0.19-0.36 for the first 2 000 steps. The generator's gradient norm
  leaves the range of the 28 px segments for good: 9-32 from step 18 500 on, the
  discriminator's up to 198. The reconstruction still looks like the pilot's (`train_l_rec`
  0.047 -> 0.017; `val_rec` 0.025 against 0.022 in the pilot) and the cycle diagnostics do not
  collapse (relative radius 0.51-2.14, `val_proto_acc` 0.22-0.59) - but the few-shot falls to
  0.037. Segment closed at 03:42:35.
* 56 px stabilisation (steps 22 001-29 000): accuracies 0.81-1.00 on both sides at every record
  (`L_D` 0.003-0.91), `L_G` 3.5 -> 14.8 -> 6.4, generator gradient 31-184, encoder gradient
  0.04-0.58, `train_l_rec` 0.016 -> 0.106 -> 0.026 (not decreasing), `train_cycle` 15-25,
  `train_scale_adv_e` down to 0.007: the discriminator no longer takes the reconstructions for
  real either. Few-shot 0.087 at the end; `val_proto_acc` 0.22-0.71 on the 51 monitoring clips;
  relative radius 0.56-2.57, angle error 43-66 degrees. The 2 000-step warning did not fire: it
  needs both accuracies above 0.9 on every step of the streak, and the 500-step means of
  0.81-0.92 say that some were below. Segment closed at 04:55:36.
* Samples. `seg04-56-fade.png`: the prior samples and the four reconstructions are grey noise
  against clear echo sectors in the target rows. `seg05-56-stab.png`: near-black noise, one
  sector outline barely visible.
* Timing: 0.53 s/step over the 28 px stabilisation and 0.63 s/step over the 56 px segments; a
  window of 500 steps with a cache swap costs 0.61-0.76 s/step, one without 0.21-0.41 s.

| step (time) | px | `train_step_s` | wait share | wall s/step | D acc real / fake | `train_l_rec` | `val_rec` | `val_proto_acc` | relative radius | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10500 (01:53:17) | 28, alpha 0.875 | 0.407 | 50 % | 0.63 | 0.47 / 0.47 | 0.0104 | 0.009 | 0.725 | 0.87 |  |
| 11000 (01:58:44) | 28 | 0.409 | 49 % | 0.65 | 0.48 / 0.47 | 0.0101 | 0.010 | 0.804 | 0.39 | 0.294 |
| 11500 (02:00:31) | 28 | 0.127 | 50 % | 0.21 | 0.47 / 0.47 | 0.0087 | 0.015 | 0.353 | 1.52 |  |
| 12000 (02:05:41) | 28 | 0.400 | 51 % | 0.62 | 0.47 / 0.46 | 0.0080 | 0.011 | 0.765 | 0.69 |  |
| 12500 (02:10:47) | 28 | 0.394 | 52 % | 0.61 | 0.46 / 0.46 | 0.0077 | 0.014 | 0.608 | 2.64 |  |
| 13000 (02:15:56) | 28 | 0.392 | 53 % | 0.62 | 0.46 / 0.47 | 0.0073 | 0.016 | 0.647 | 1.35 |  |
| 13500 (02:20:59) | 28 | 0.391 | 50 % | 0.61 | 0.47 / 0.46 | 0.0073 | 0.011 | 0.725 | 2.03 |  |
| 14000 (02:22:46) | 28 | 0.129 | 50 % | 0.21 | 0.47 / 0.46 | 0.0065 | 0.010 | 0.784 | 2.22 |  |
| 14500 (02:28:01) | 28 | 0.407 | 51 % | 0.63 | 0.46 / 0.47 | 0.0071 | 0.010 | 0.549 | 0.94 |  |
| 15000 (02:33:04) | 28 | 0.387 | 52 % | 0.61 | 0.47 / 0.47 | 0.0065 | 0.010 | 0.745 | 1.76 |  |
| 15500 (02:38:17) | 28 | 0.403 | 51 % | 0.63 | 0.47 / 0.47 | 0.0063 | 0.010 | 0.745 | 0.35 |  |
| 16000 (02:40:01) | 28 | 0.126 | 49 % | 0.21 | 0.47 / 0.47 | 0.0059 | 0.014 | 0.745 | 1.39 |  |
| 16500 (02:45:10) | 28 | 0.391 | 53 % | 0.62 | 0.47 / 0.47 | 0.0057 | 0.010 | 0.745 | 1.64 |  |
| 17000 (02:50:17) | 28 | 0.401 | 48 % | 0.61 | 0.47 / 0.47 | 0.0058 | 0.010 | 0.431 | 0.86 |  |
| 17500 (02:55:24) | 28 | 0.400 | 50 % | 0.61 | 0.47 / 0.47 | 0.0056 | 0.010 | 0.804 | 1.25 |  |
| 18000 (03:00:43) | 28 | 0.398 | 48 % | 0.64 | 0.47 / 0.47 | 0.0054 | 0.015 | 0.745 | 0.27 | 0.380 |
| 18500 (03:03:30) | 56, alpha 0.125 | 0.228 | 28 % | 0.33 | 0.97 / 0.97 | 0.0465 | 0.068 | 0.216 | 1.46 |  |
| 19000 (03:09:29) | 56, alpha 0.250 | 0.480 | 42 % | 0.72 | 0.98 / 0.98 | 0.0282 | 0.034 | 0.333 | 0.51 |  |
| 19500 (03:15:36) | 56, alpha 0.375 | 0.484 | 45 % | 0.73 | 0.95 / 0.96 | 0.0302 | 0.023 | 0.333 | 2.14 |  |
| 20000 (03:21:35) | 56, alpha 0.500 | 0.483 | 41 % | 0.72 | 0.91 / 0.91 | 0.0281 | 0.026 | 0.431 | 1.21 |  |
| 20500 (03:25:34) | 56, alpha 0.625 | 0.314 | 35 % | 0.48 | 0.82 / 0.83 | 0.0235 | 0.023 | 0.549 | 0.57 |  |
| 21000 (03:30:15) | 56, alpha 0.750 | 0.376 | 39 % | 0.56 | 0.69 / 0.70 | 0.0232 | 0.048 | 0.392 | 1.13 |  |
| 21500 (03:36:12) | 56, alpha 0.875 | 0.484 | 39 % | 0.71 | 0.69 / 0.70 | 0.0173 | 0.085 | 0.588 | 0.98 |  |
| 22000 (03:42:34) | 56 | 0.485 | 45 % | 0.76 | 0.80 / 0.82 | 0.0168 | 0.025 | 0.588 | 1.04 | 0.037 |
| 22500 (03:48:22) | 56 | 0.450 | 45 % | 0.70 | 0.81 / 0.83 | 0.0193 | 0.041 | 0.706 | 1.51 |  |
| 23000 (03:50:58) | 56 | 0.204 | 31 % | 0.31 | 0.84 / 0.88 | 0.0218 | 0.035 | 0.373 | 1.16 |  |
| 23500 (03:56:54) | 56 | 0.459 | 47 % | 0.71 | 0.88 / 0.91 | 0.0210 | 0.021 | 0.667 | 1.47 |  |
| 24000 (04:02:54) | 56 | 0.465 | 46 % | 0.72 | 0.87 / 0.90 | 0.0158 | 0.021 | 0.706 | 1.32 |  |
| 24500 (04:08:40) | 56 | 0.449 | 45 % | 0.69 | 0.88 / 0.91 | 0.0161 | 0.034 | 0.706 | 1.37 |  |
| 25000 (04:13:49) | 56 | 0.400 | 39 % | 0.62 | 0.90 / 0.92 | 0.0167 | 0.027 | 0.667 | 0.76 |  |
| 25500 (04:17:12) | 56 | 0.262 | 38 % | 0.41 | 0.87 / 0.89 | 0.0172 | 0.021 | 0.353 | 2.57 |  |
| 26000 (04:23:12) | 56 | 0.473 | 44 % | 0.72 | 0.94 / 0.95 | 0.0499 | 0.032 | 0.314 | 1.20 |  |
| 26500 (04:29:05) | 56 | 0.456 | 46 % | 0.71 | 0.91 / 0.93 | 0.0228 | 0.029 | 0.569 | 0.56 |  |
| 27000 (04:35:09) | 56 | 0.471 | 46 % | 0.73 | 0.92 / 0.94 | 0.0274 | 0.023 | 0.647 | 1.22 |  |
| 27500 (04:37:45) | 56 | 0.204 | 31 % | 0.31 | 0.98 / 0.99 | 0.0580 | 0.032 | 0.608 | 0.69 |  |
| 28000 (04:43:35) | 56 | 0.463 | 42 % | 0.70 | 1.00 / 1.00 | 0.1064 | 0.028 | 0.275 | 2.35 |  |
| 28500 (04:49:26) | 56 | 0.456 | 45 % | 0.70 | 0.92 / 0.93 | 0.0465 | 0.023 | 0.216 | 1.12 |  |
| 29000 (04:55:35) | 56 | 0.458 | 46 % | 0.74 | 0.91 / 0.93 | 0.0259 | 0.033 | 0.510 | 1.55 | 0.087 |

Two probes of the saved checkpoints were run after the stop (`scratch/gan-cycle/work/`); the
pilot `bal-mnv4-lam1` stands next to them at the same segments.

*Generator probe* (`generator_probe.py`, no data): 256 prior samples `G(z)` with `z ~ N(0, I)`,
eval mode. `across` is the standard deviation of a pixel between the samples (how much the
output follows the input), `within` the standard deviation inside a frame (structure).

| checkpoint (step) | px | intensity | across | within | pilot, same segment: across / within |
| --- | --- | --- | --- | --- | --- |
| `seg02-28-fade` (11 000) | 28 | 0.044 | 0.034 | 0.083 | 0.020 / 0.043 |
| `seg03-28-stab` (18 000) | 28 | 0.050 | 0.050 | 0.108 | 0.026 / 0.054 |
| `seg04-56-fade` (22 000) | 56 | 0.061 | 0.022 | 0.043 | 0.030 / 0.067 |
| `seg05-56-stab` (29 000) | 56 | 0.029 | 0.003 | 0.013 | 0.038 / 0.091 |

*Reconstruction probe* (`reconstruction_probe.py`): the 255 monitoring clips, cycle frames
embedded by the encoder of each checkpoint, frames asked from the generator of the same
checkpoint at its resolution, eval mode; its masked error reproduces `val_rec` of the records.
`follows clip` is the standard deviation of the reconstruction between clips against the
targets' own; `correlation` the centred correlation between a clip's reconstruction and its
target. The best constant image has error 0.0201 at 28 px and 0.0230 at 56 px; the mean target
frame 0.0171 and 0.0200.

| checkpoint (step) | px | error | follows clip | correlation | pilot, same segment: error / follows clip / correlation |
| --- | --- | --- | --- | --- | --- |
| `seg03-28-stab` (18 000) | 28 | 0.0155 | 0.33 | 0.71 | 0.0324 / 0.69 / 0.42 |
| `seg04-56-fade` (22 000) | 56 | 0.0246 | 0.31 | 0.42 | 0.0220 / 0.39 / 0.25 |
| `seg05-56-stab` (29 000) | 56 | 0.0328 | 0.11 | 0.34 | 0.0382 / 0.73 / 0.39 |

In train mode (batch statistics) the reconstructions vary more between clips (0.86-0.92 before
the collapse) but track their targets no better at 56 px: correlation 0.14-0.16.

**Reading.** Three facts and one gap.

* The balance of the GAN broke at 56 px: accuracies of 0.81-1.00 on both sides for the last
  7 000 steps, the generator's gradient norm up from 0.8-1.9 to 31-184. By the end its prior
  samples hardly depend on `z` (0.003 against 0.038 in the pilot), its reconstruction follows the
  clip at 11 % of the target's variation (pilot 73 %), and its error ended above that of the
  best constant image.
* The class structure of the encoder broke earlier, in the fade-in itself (0.380 -> 0.037 by
  step 22 000), while its reconstruction was still as good as the pilot's (error 0.0246 against
  0.0220, correlation 0.42 against 0.25). The reconstruction error does not explain the fall.
  The candidate is the adversarial term of the encoder against a discriminator that was
  0.95-0.98 sure of itself for the first 2 000 steps of the fade-in (the pilot's reached 0.73 at
  most); not established - one run holds one configuration.
* Not a collapse to a point: relative radius 0.27-2.64, flatness 0.77-0.98, `val_proto_acc`
  0.22-0.71 on the 51 monitoring clips while the few-shot protocol sat at chance. Why the
  cycle-frame prototypes of the monitoring clips keep a class structure that the window
  embedding of the few-shot loses is the gap.
* The pilot showed none of it: fade-ins of 100 steps, 2 048 clips, its discriminator at
  0.45-0.55 through 56 and 112 px. The full run gives the discriminator 4 000 steps to sharpen
  at each fade-in while alpha is still small, and a wider real distribution (10 240 clips, 768
  swapped per epoch). At 28 px the generator caught up within 1 000 steps; at 56 px it did not.

**Open - the author's decision.** Section 11.9 of the task forbids the executor to change the
loss, the coupling of the encoder or the terms. The ways seen from here: (a) another schedule
through the wrapper - a shorter fade-in; the pilot's 100 steps kept the discriminator balanced
through 112 px, not verified on the full cache; (b) a change of the scheme - a regularised or
slower discriminator, spectral normalisation, an EMA of the generator; (c) the other three runs
as they stand, about 30 h for four runs that presumably break the same way; (d) resume the
stopped run (`--resume`, about 4 h) to read 112 and 224 px. Until the word nothing runs.

When the decision is made: the wrapper skips a run only when its `COMPLETE` exists, so
`run_gan.ps1 -Stage Full -LambdaCyc 1 -BalanceGrads 1 -ReplaceRate 0.075 -Sampling chain`
begins with `gan-full-mnv4-lam1` again - from step 29 000 with `-Resume`, from scratch without
(rename `runs/gan-full-mnv4-lam1` first to keep this record) - and then runs `gan-full-mnv4-lam0`,
`gan-full-mvit-lam1`, `gan-full-mvit-lam0`.

### 6.5 Second campaign (stage 5 again, from 2026-12-12 19:06)

What changed since section 6.4a, and why:

* **Review of the whole branch (2026-12-12).** 38 findings; all fixed except the three on
  patient-derived content, which the author keeps as they are (`e3e782b`, `376ab61`, `9f55c74`,
  `1ada137`, `a3ed514`, `6f942cb`, `6e7c9b2`; 296 tests). Of consequence for the runs: a run
  is never wiped without `--force`, and a finished run is skipped only when its configuration
  equals the request; `--resume` checks the checkpoint and its configuration before anything is
  built; the discriminator warning counts a window of 2 000 steps instead of a strict streak (the
  collapse of section 6.4a went unwarned for 7 000 steps) and D's accuracy on the
  reconstructions is recorded (`train_d_acc_fake_h`); every record carries `lr_g`, `lr_d` and
  `lr_e`.
* **`gan.sampling` defaults to `buffer`.** The run of section 6.4a waited 36-66 % of its steps
  with `chain`, above the 30 % gate of the plan; buffer costs 1 ms per batch against 79 ms.
* **The clip store** (`clip_store_dir`; `run_gan.ps1 -Store`). The run of section 6.4a spent
  about 5 h of its 9.6 h waiting for cache swaps and 80 min filling caches, all of it decoding
  that sixteen threads do not share (2.4 clips/s at best). The first run that meets a clip
  stores what the chain computes before its random part (about 4 MB) under `data/clip-store`;
  every later run reads it: a swap round of 48 clips took 1.7 s in the smoke against 230 s for
  768 decoded ones. The author chose not to prefill it: this run decodes as before and stores
  as it goes, runs 2-4 read the store. Up to about 300 GB on `I:` (445.8 GB free at the
  launch). `run_gan.ps1 -Stage Fill` would fill it ahead: one process per core whose file reads
  are serialised in path order (800 clips in 27 s; 145 s while sixteen readers sought the disk).
* **Learning-rate schedule** (`gan.lr_generator_peak`, `gan.lr_decay`; `-LrPeak`, `-LrDecay`,
  `-LrD`). The generator ran at one constant rate in all nine segments. The author's reading of
  the collapse - too low a rate in the later phases - fits the fade-in: a new block reaches the
  output scaled by alpha, so at alpha 0.125 its effective rate is an eighth of the nominal. Every
  level now starts at the peak, holds it through the fade-in and settles to `gan.lr_generator`
  over the stabilisation (cosine or linear); the first level decays over its whole segment. Off
  by default.
* **Step budget 6 000 / 12 000** (84 000 steps), chosen by the author (51 000 as before and
  106 000 were the alternatives).

Launch: the line the wrapper builds for the first run of
`run_gan.ps1 -Stage Full -LambdaCyc 1 -BalanceGrads 1 -ReplaceRate 0.075 -Store -StepsFade 6000 -StepsStab 12000 -LrPeak 0.001 -LrDecay cosine`:

```
uv run echocg train-gan --config configs/gan.yaml --name gan-full-mnv4-lam1 --device cuda --set backbone=mobilenetv4_conv_s --set gan.lambda_cycle=1 --set gan.sampling=buffer --set replace_rate=0.075 --set gan.steps_fade=6000 --set gan.steps_stab=12000 --set clip_store_dir=data/clip-store --set gan.lr_generator_peak=0.001 --set gan.lr_decay=cosine --set gan.balance_grads=1
```

Started 2026-12-12 19:06:18 as a persistent background process; console log
`scratch/gan-cycle/console/full-mnv4-lam1-v2.log`. Both pools matched (`6abffac7a623`,
`b8b186ee8aaa`). The other three follow through the wrapper above once this run is COMPLETE and
healthy through 224 px. A relaunch after a death repeats the line with `--resume`.

Steps of this run: 1-12 000 at 14 px; then per level 6 000 of fade-in and 12 000 of
stabilisation - 28 px 12 001-30 000, 56 px 30 001-48 000, 112 px 48 001-66 000, 224 px
66 001-84 000. About 16 h while this run still decodes from `G:`; about 7 h for a run that
reads the store.

First records (20:22): the train cache was ready in 2 467 s (41 min; 51 min in the attempt of
section 6.4a) and written to the store (10 495 clips, 45.5 GB); at 14 px the run takes 0.44 s per
step with a data wait of 12-13 % (0.59 s and 50-60 % before): about 222 s per 500 steps.
Discriminator balanced (0.46-0.47 / 0.48), `val_rec` 0.088 -> 0.052 by step 4 000, relative
radius 0.42-0.52. The store grows by the 768 clips of every swap (15 871 files, 64.0 GB at
20:22). `I:` had 671.8 GB free at that moment (445.8 GB at the launch: about 270 GB were freed
on the disk by someone else).

Checks by wakeup: 21:20 (14 px), 23:35 (end of the 28 px fade-in), 02:45 on 2026-12-13 (end of
the 56 px fade-in: the verdict). The attempt of section 6.4a is the comparison: few-shot 0.102
at 14 px, 0.294 and 0.380 at 28 px, then 0.037 at the end of the 56 px fade-in with the
discriminator at 0.97 / 0.97 from its first record there.

**Check at 21:20 (2026-12-12): alive and healthy through 14 px.** 23 records (steps 500-11 500)
plus the record of step 12 000; at 21:20 the run was building its few-shot window cache
(`8ecc498efe57b39a` in the store: 3 852 of 6 333 clips in 13 min, the worker on 26 cores' worth
of CPU), so the first few-shot value was not in yet and is read at the next check.

* Discriminator balanced at every record: 0.41-0.50 / 0.44-0.50, and on the reconstructions
  0.96-1.00 (D takes them for real throughout).
* `lr_g` follows the schedule in the first stabilisation: 9.97e-4 -> 2.03e-4 at step 11 500
  (cosine to 2e-4 at 12 000); `lr_d` 2e-4 and `lr_e` 1e-4 constant.
* Finite losses: `L_D` 1.40-1.39, `L_G` 1.23-1.33, `L_E` 0.52-0.61, `train_l_rec` 0.066 ->
  0.017-0.022, `val_rec` 0.088 -> 0.016-0.044 (noisy record to record). Encoder gradient
  0.08-0.56, generator 0.03-0.10, discriminator 0.11-0.68: the units of the healthy segments.
* The cycle term stays at its bound (`train_scale_cycle` 3e-5-7e-5, `train_scale_adv_e`
  0.92-0.98). No collapse: relative radius 0.33-2.07 without a trend, angle error 45-65 degrees,
  flatness 0.85-0.95; `val_proto_acc` 0.25-0.53 on the 51 clips. No warning.
* Same place as the attempt of section 6.4a at step 7 000: `val_rec` 0.023 (0.025 then),
  `train_l_rec` 0.028 (0.026), discriminator 0.50 / 0.48 (0.45 / 0.49).
* Timing: the 14 px stabilisation took 19:47:30-21:08 (84 min for 12 000 steps): 0.09-0.15 s
  per step without a swap, but 18 swaps of 768 clips still decoded from `G:` (about 230 s each)
  - the price of filling the store in this run. Store at 21:21: 25 087 clips of the cycle chain
  (101.3 GB) and the window chain growing; 626 GB free on `I:`, 54 GB of RAM.

| step | `lr_g` | D acc real / fake / on recon | `train_l_rec` | `val_rec` | `val_proto_acc` | relative radius | `train_step_s` | wait |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | 9.97e-4 | 0.45 / 0.44 / 0.96 | 0.066 | 0.088 | 0.431 | 1.42 | 0.53 | 20 % |
| 4000 | 8.00e-4 | 0.46 / 0.48 / 1.00 | 0.054 | 0.052 | 0.412 | 0.42 | 0.39 | 13 % |
| 8000 | 4.00e-4 | 0.49 / 0.49 / 1.00 | 0.026 | 0.027 | 0.353 | 2.07 | 0.38 | 9 % |
| 11500 | 2.03e-4 | 0.50 / 0.49 / 0.99 | 0.017 | 0.016 | 0.431 | 1.04 | 0.09 | 6 % |

Forecast from 21:30, at the swap-bound rates of this run: 28 px fade-in to 22:40, 28 px
stabilisation to 00:35, 56 px fade-in to 01:40 (few-shot there), 56 px stabilisation to 03:35.

**Check at 23:35 (2026-12-12): healthy and far ahead of the attempt of section 6.4a through
28 px; the 56 px fade-in began at 23:28 and is not decided yet.**

Few-shot at the segment ends: **0.172** at 14 px (step 12 000), **0.110** at the end of the 28 px
fade-in (18 000), **0.625** at the end of the 28 px stabilisation (30 000) - the attempt without
the schedule had 0.102, 0.294 and 0.380 at the same points. A fade-in costs the encoder
accuracy for a while (0.172 -> 0.110); the stabilisation that follows more than returns it.

* 14 px closed at 21:30:24: the few-shot window cache took 1 298 s (1 750 s in the attempt of
  section 6.4a), the evaluation 27 s.
* 28 px fade-in (12 001-18 000): the known transient - D at 0.97 / 0.97 and 0.93 / 0.94 at
  alpha 0.08-0.17, 0.69 / 0.73 at 0.25, in balance (0.46 / 0.46) from alpha 0.33 to the end.
  `lr_g` restarted at 1.00e-3. Closed at 22:12:26.
* 28 px stabilisation (18 001-30 000): discriminator 0.49-0.53 / 0.49-0.53 at every record, and
  on the reconstructions 1.00. `lr_g` 9.97e-4 -> 2.00e-4 by cosine. `L_D` 1.67 -> 1.48, `L_G`
  0.83 -> 0.84, `train_l_rec` 0.0083 -> 0.0032, `val_rec` 0.006-0.019, `val_proto_acc`
  0.57-0.92 on the 51 clips (0.35-0.80 in the attempt of section 6.4a). Generator gradient
  0.32-0.69, encoder 0.02-0.07, discriminator 59-76 (the unclipped norm, as in the attempt).
  `val_cycle_relative_radius` settled at 2.6-3.2 (one record at 35.9 at step 21 000) with
  angle error 39-41 degrees and flatness 0.80-0.83: no trend to 0. Closed at 23:28:06.
* Samples at 28 px (corrected on 2026-12-13; the first version of this bullet had the two
  sheets the wrong way round). `seg02-28-fade.png` (end of the fade-in): the four
  reconstructions are blurred but faithful to their targets - the apex, the chambers, the
  bright walls are in place - and the prior samples are textured blobs. `seg03-28-stab.png`
  (end of the stabilisation): the prior samples are echo-like - an apical four-chamber view
  with its blood pool and walls, round short-axis views, a fan - but all four reconstructions
  are the same unstructured grey sector. The second looks worse than the first and is not:
  the sheets show the generator in eval mode with one set of BatchNorm statistics for both of
  its paths, and after the stabilisation that set no longer fits the reconstruction path (the
  addendum of 2026-12-13 below: with statistics of its own path the generator of step 30 000
  reconstructs the four clips faithfully, the one of step 18 000 does not).
* Timing: 12 000 steps of fade-in in 42 min, 12 000 of stabilisation in 76 min; 0.12 s per
  step without a swap, 0.39-0.41 in a window with one. Store at 23:35: 47 854 clips of the cycle
  chain (193.2 GB) and 6 333 of the window chain (14.2 GB); 528 GB free on `I:`, 41 GB of RAM;
  the worker at 63.6 GB.

56 px fade-in (30 001-36 000), the first records:

| step (time) | alpha | D acc real / fake / on recon | `L_D` | `L_G` | `train_l_rec` | grad G | `val_rec` | `val_proto_acc` | relative radius |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30500 (23:32:53) | 0.083 | 0.97 / 0.97 / 0.30 | 0.197 | 16.8 | 0.129 | 12.6 | 0.029 | 0.255 | 0.66 |
| 31000 (23:37:32) | 0.167 | 0.99 / 0.99 / 0.31 | 0.255 | 18.4 | 0.034 | 27.6 | 0.024 | 0.510 | 3.50 |
| 31500 (23:42:13) | 0.250 | 0.98 / 0.98 / 0.58 | 0.370 | 22.0 | 0.043 | 53.8 | 0.041 | 0.235 | 1.69 |
| 32000 (23:44:26) | 0.333 | 0.99 / 0.99 / 0.16 | 0.219 | 22.8 | 0.054 | 60.7 | 0.027 | 0.314 | 2.18 |

D is saturated through alpha 0.33, where it was in balance (0.46 / 0.46) at 28 px; the new
window warning fired as designed at 23:44:13 ("saturated ... in 92 % of the last 2 000 steps, up
to step 31 950; accuracy on real 1.00, on generated 1.00, on reconstructions 0.00"). `L_G` rises
(16.8 -> 22.8: 6-8 at this point in the attempt) and the generator's gradient norm grows
(12.6 -> 60.7: 9-28 in the attempt's fade-in, 31-184 in its collapse). Not decided at 23:45:
the verdict is read at the end of the fade-in (few-shot at step 36 000, about 00:30: 0.56 s per
step in a window with a swap, 0.27 without) and early in the stabilisation - an extra wakeup at
01:00, then the one of 02:45.

**Check at 01:00 (2026-12-13): the 56 px transition held.** The discriminator came back into
balance by the end of the fade-in, the encoder kept its class structure, and few-shot at the end
of the fade-in is **0.312** - 0.037 in the attempt of section 6.4a. The generator, on the other
hand, has collapsed on its prior path since this fade-in: one image for every `z`.

| step (time) | alpha | D acc real / fake / on recon | `L_D` | `L_G` | `train_l_rec` | grad G | grad D | `val_rec` | `val_proto_acc` | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32000 (23:44:26) | 0.333 | 0.99 / 0.99 / 0.16 | 0.219 | 22.8 | 0.054 | 60.7 | 20 | 0.027 | 0.314 |  |
| 32500 (23:49:04) | 0.417 | 0.97 / 0.97 / 0.65 | 0.479 | 16.4 | 0.049 | 35.7 | 51 | 0.028 | 0.275 |  |
| 33000 (23:53:50) | 0.500 | 0.96 / 0.96 / 0.95 | 0.694 | 12.4 | 0.038 | 28.4 | 72 | 0.032 | 0.353 |  |
| 33500 (23:58:30) | 0.583 | 0.87 / 0.88 / 1.00 | 1.428 | 12.1 | 0.021 | 21.1 | 205 | 0.036 | 0.235 |  |
| 34000 (00:03:10) | 0.667 | 0.79 / 0.79 / 1.00 | 1.869 | 7.9 | 0.014 | 23.8 | 297 | 0.038 | 0.647 |  |
| 34500 (00:05:24) | 0.750 | 0.70 / 0.70 / 1.00 | 2.123 | 4.8 | 0.012 | 25.2 | 276 | 0.040 | 0.706 |  |
| 36000 (00:19:32) | 1.000 | 0.86 / 0.88 / 1.00 | 0.774 | 4.4 | 0.015 | 21.0 | 64 | 0.037 | 0.784 | 0.312 |
| 36500 (00:22:34) | stab | 0.89 / 0.91 / 1.00 | 0.568 | 4.4 | 0.0095 | 20.9 | 50 | 0.037 | 0.765 |  |
| 37000 (00:26:12) | stab | 0.90 / 0.92 / 1.00 | 0.583 | 5.1 | 0.0096 | 23.3 | 47 | 0.041 | 0.255 |  |
| 37500 (00:30:50) | stab | 0.76 / 0.76 / 1.00 | 1.413 | 4.6 | 0.0084 | 22.0 | 81 | 0.040 | 0.686 |  |
| 38000 (00:35:11) | stab | 0.57 / 0.57 / 1.00 | 1.935 | 1.9 | 0.0096 | 12.3 | 108 | 0.041 | 0.804 |  |
| 39000 (00:41:46) | stab | 0.59 / 0.58 / 1.00 | 1.682 | 1.7 | 0.0084 | 10.0 | 87 | 0.041 | 0.647 |  |
| 40000 (00:50:54) | stab | 0.64 / 0.64 / 1.00 | 1.472 | 1.8 | 0.0089 | 9.3 | 76 | 0.041 | 0.902 |  |
| 41000 (00:59:14) | stab | 0.68 / 0.70 / 1.00 | 1.304 | 2.0 | 0.0082 | 8.9 | 73 | 0.035 | 0.824 |  |

* **Fade-in (30 001-36 000).** D saturated to alpha 0.50, then its accuracy fell 0.87, 0.79,
  0.70 at alpha 0.75; the log reports it "back in balance" at 00:08:18 (step 34 650). `L_G`
  fell 22.8 -> 4.0 by alpha 0.83, the generator's gradient norm 60.7 -> 21-25; `train_l_rec`
  0.054 -> 0.012. Closed at 00:19:34.
* **Stabilisation so far (36 001-41 000).** D at 0.89-0.92 for the first 1 000 steps, then
  0.57-0.70 at every record since step 38 000 (0.81-1.00 in the attempt of section 6.4a) and it
  takes the reconstructions for real throughout. `L_G` 1.7-2.0 (3.5-14.8 in the attempt), the
  generator's gradient norm falling 23 -> 9 (31-184 in the attempt), `train_l_rec` 0.0076-0.0096
  (0.016-0.106). `lr_g` on its cosine (9.97e-4 -> 7.04e-4). `val_proto_acc` 0.75-0.90 in the
  last six records (0.22-0.71 in the attempt); relative radius 0.50-2.76, angle error 39-52
  degrees, flatness 0.81-0.89. `val_rec` 0.035-0.042: weak, the level of the attempt.
* **Samples** (`seg04-56-fade.png`): the targets are clear echo sectors (apical four-chamber,
  apical and parasternal long axis, subcostal); the prior samples and all four reconstructions
  are nearly black with a faint sector outline.
* **Generator probe** (prior samples, 256 draws: intensity / spread between inputs / spread
  inside a frame; eval mode, and with batch statistics in brackets). End of 28 px (step 30 000):
  0.047 / 0.049 / 0.111 [0.041 / 0.034 / 0.086] - echo-like and different for every `z`. End of
  the 56 px fade-in (36 000): 0.009 / 0.001 / 0.005 [0.036 / 0.003 / 0.093]. Step 41 500:
  0.040 / 0.007 / 0.037 [0.037 / 0.004 / 0.103]. The prior samples have stopped depending on
  `z`: one textured image in batch statistics, almost black in eval mode. The attempt of
  section 6.4a ended its 56 px stabilisation at 0.029 / 0.003 / 0.013 [0.019 / 0.002 / 0.083];
  the pilots kept 0.030-0.038 at 56 px (the table in section 6.4a). A mode collapse of the
  prior samples at 56 px belongs to the full-scale runs, both attempts; the pilots did not show
  it.
* **Reconstruction probe** (255 val clips: masked error / how much the reconstruction follows
  the clip / correlation with the target; eval mode, batch statistics in brackets). Step 30 000:
  0.0157 / 0.31 / 0.62 [0.0036 / 0.95 / 0.93]. Step 36 000: 0.0369 / 0.04 / 0.43 [0.047 / 0.29
  / 0.13]. Step 41 500: 0.0241 / 0.25 / 0.53 [0.024 / 0.67 / 0.30]; the best constant image has
  error 0.0230, the mean target frame 0.0200. So on unseen clips the generator at 56 px does not
  reconstruct better than a constant image in either mode, while it reconstructs training
  batches to 0.008-0.010 (`train_l_rec`): seen through batches of 16 clips, with batch
  statistics everywhere. At 28 px the two agreed (probe 0.0036 against 0.0032).

**Reading.** The higher rate of the generator carried it through the fade-in without the
discriminator locking in, and the encoder kept its class structure through the transition that
broke the attempt of section 6.4a. The generative half is not healthy: since the start of this
fade-in the prior samples are one image, and in eval mode the generator is nearly black. What
that means for the deliverable is read from the encoder: few-shot at the end of the 56 px
stabilisation (step 48 000, about 02:40) and at 112 and 224 px. If it holds or rises, the
encoder is trained by a reconstruction path that works on training batches; if it falls toward
chance, the run goes the way of section 6.4a and is stopped. For scale: the VAE baseline of the
same backbone reaches few-shot 0.718 (rule A, k = all, 20 classes; `vae_fewshot_prototype.csv` -
a close but not identical protocol) after 250 epochs; this run had 0.625 at step 30 000, a third
of its steps.

The run continues. Store at 01:00: 60 415 clips of the cycle chain (244.5 GB); 477 GB free on
`I:`, 43 GB of RAM. Forecast at the swap-bound rates of this run: end of the 56 px
stabilisation 02:40, of the 112 px fade-in 04:25, of the 112 px stabilisation 08:00, of the
224 px fade-in 10:15, end of the run about 14:00. Wakeups at 02:45, 03:35 and 06:30.

**Check at 02:45 (2026-12-13): collapsed after all, and stopped at step 52 500.** Few-shot at
the end of the 56 px stabilisation (step 48 000, 01:53:35) is **0.085** - the 0.087 of the
attempt of section 6.4a at the same point - after 0.312 at the end of the fade-in. The
discriminator drifted back to saturation over that stabilisation and the generator's prior
samples stayed one image. The run was stopped at 02:45:50, in the 112 px fade-in (last record
52 500, `checkpoints/last.pt` of that step); the directory `runs/gan-full-mnv4-lam1` is left as
it is (105 records, five segment checkpoints and sample sheets, no `COMPLETE`). Its best
encoder is `checkpoints/seg03-28-stab.pt` (step 30 000: few-shot 0.625).

Few-shot at the six segment ends reached: 0.172, 0.110, 0.625, 0.312, 0.085 - against 0.102,
0.294, 0.380, 0.037, 0.087 without the schedule.

| step (time) | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `train_l_rec` | grad G | `val_rec` | `val_proto_acc` | relative radius |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 41500 (01:07:03) | 6.52e-4 | 0.71 / 0.73 / 1.00 | 1.178 | 2.13 | 0.0068 | 10.6 | 0.036 | 0.882 | 0.46 |
| 42500 (01:14) | 5.48e-4 | 0.76 / 0.80 / 1.00 | 1.049 | 2.45 | 0.0067 | 11.5 | 0.037 | 0.843 | 2.77 |
| 43500 (01:23) | 4.47e-4 | 0.80 / 0.85 / 1.00 | 0.876 | 2.65 | 0.0070 | 12.9 | 0.031 | 0.804 | 0.33 |
| 44500 (01:32) | 3.57e-4 | 0.87 / 0.89 / 1.00 | 0.643 | 3.40 | 0.0066 | 14.5 | 0.042 | 0.784 | 0.23 |
| 46000 (01:45) | 2.54e-4 | 0.86 / 0.89 / 1.00 | 0.671 | 3.65 | 0.0066 | 15.4 | 0.040 | 0.627 | 0.47 |
| 47000 (01:51) | 2.14e-4 | 0.86 / 0.90 / 1.00 | 0.682 | 4.00 | 0.0080 | 16.2 | 0.041 | 0.784 | 1.74 |
| 48000 (01:53:35) | 2.00e-4 | 0.92 / 0.94 / 1.00 | 0.405 | 4.27 | 0.0066 | 21.6 | 0.034 | 0.804 | 2.04 |
| 49000 (02:03) | 1.00e-3 | 0.99 / 0.99 / 0.93 | 0.100 | 11.7 | 0.113 | 67.9 | 0.053 | 0.196 | 2.81 |
| 49500 (02:07) | 1.00e-3 | 0.99 / 0.99 / 0.47 | 0.296 | 20.3 | 0.073 | 81.1 | 0.044 | 0.196 | 2.61 |
| 52500 (02:42:08) | 1.00e-3 | 0.98 / 0.98 / 0.97 | 0.159 | 8.0 | 0.039 | 41.5 | 0.043 | 0.373 | 1.43 |

* **The second half of the 56 px stabilisation.** The discriminator's accuracy rose with every
  record as the generator's rate decayed: 0.72 at `lr_g` 6.5e-4, 0.80 at 5.5e-4, 0.86 at
  4.5e-4, 0.86-0.93 below 3.6e-4; the window warning fired again at 02:14:36 ("saturated ... up
  to step 49 700 ... on reconstructions 1.00"). `L_G` rose 2.1 -> 4.3, the generator's gradient
  norm 10.6 -> 21.6, relative radius fell to 0.19-0.47 at steps 44 000-46 500. `train_l_rec`
  stayed at 0.0066-0.0090 on training batches and `val_proto_acc` at 0.59-0.96 on the 51
  cycle-frame clips while the few-shot on windows fell to 0.085.
* **Samples** (`seg05-56-stab.png`): clear echo sectors as targets; the prior samples are dark
  noise; all four reconstructions are black frames with a bright border and no content.
* **Probes.** Generator (prior samples, eval / batch statistics): step 48 000
  0.033 / 0.0089 / 0.042 [0.036 / 0.0034 / 0.103]; step 52 500 at 112 px
  0.015 / 0.0015 / 0.052 [0.046 / 0.0029 / 0.102] - one image for every `z`. Reconstruction on
  the 255 val clips (error / follows the clip / correlation; batch statistics in brackets): step
  48 000 0.0339 / 0.12 / 0.30 [0.038 / 0.54 / 0.09]; the attempt of section 6.4a at its step
  29 000: 0.0328 / 0.11 / 0.34 [0.030 / 0.54 / 0.16] - the same end state, to two digits.
* **112 px fade-in (48 001-52 700, stopped).** Discriminator 0.92-0.99 on both sides,
  `L_G` 6.4-20.3, generator gradient 32-81, `val_rec` 0.032-0.078, `val_proto_acc` 0.20-0.67.

**Reading.** The schedule moved the collapse one transition later and bought a better encoder
on the way (0.625 against 0.380 at the end of 28 px, 0.312 against 0.037 at the end of the 56 px
fade-in), and it did not prevent it. What the curves add to section 6.4a:

* The balance between the two networks follows the generator's rate: at 56 px the
  discriminator stayed even with the generator only while `lr_g` was above about 6e-4 and won
  again as the cosine took it to 2e-4, with the discriminator constant at 2e-4. At 28 px the
  same decay did not tip the balance (0.49-0.53 throughout).
* The generator's prior samples collapsed to one image at the start of the 56 px fade-in, at
  the peak rate, in both full-scale attempts and in no pilot; from then on its reconstructions
  on unseen clips were no better than a constant image, while reconstruction on training
  batches went on (`train_l_rec` 0.007-0.010) and the encoder kept improving for a while.
* The encoder's few-shot on windows fell to chance while `val_proto_acc` on the cycle frames of
  the 51 monitoring clips stayed at 0.6-0.9: the gap noted in section 6.4a, now seen twice.

The author's decision (section 11.9 of the task; nothing is started on the executor's own):

1. **A 14-28 px schedule.** The encoder of step 30 000 (`seg03-28-stab.pt`) is complete and
   healthy (few-shot 0.625 against the VAE baseline's 0.718 of the same backbone, close but not
   identical protocol). A run over `gan.resolutions = [14, 28]` is 30 000 steps and, with the
   store filled, about 2.5 h. `--set` reads scalars only (`cli.parse_set` calls `_scalar`), so
   this needs a list-valued override or a wrapper switch: a small change, not made.
2. **Keep the generator fast for the whole level:** `gan.lr_decay = none` with a peak of 1e-3
   (or a higher floor than 2e-4), or the discriminator slowed to 1e-4 (`-LrD 1e-4`) so that the
   balance holds as the generator's rate decays. One run is about 7 h from the store.
3. **A regularised discriminator** (R1, spectral normalisation, a minibatch-standard-deviation
   layer) against the mode collapse: a change of the architecture or the loss, the author's to
   make.
4. **The three other runs of the campaign as configured** are not worth 21 h: the same
   generator and discriminator produce the same collapse at 56 px; `lambda_cycle = 0` and the
   mobilevit backbone do not touch it.

What is kept for the next attempt: the clip store holds the cycle chain of the whole train pool
plus the monitoring clips (71 876 clips, 290.9 GB) and the few-shot window chain (6 333 clips,
14.2 GB), keyed by the chain's fingerprint; a run with the same chain reads it and spends no
time on swaps or cache fills. The two run directories stay: `runs/gan-full-mnv4-lam1` (this
one; a new run of that name needs the directory renamed first: a fresh start into it is refused
as an interrupted run) and `runs/gan-full-mnv4-lam1-collapsed-56px`.

**Addendum, 2026-12-13 morning: the sheets and `val_rec` read the generator with the wrong
BatchNorm statistics.** Prompted by the author's observation that `seg02-28-fade.png` looks
better than `seg03-28-stab.png`.

The generator's BatchNorm layers collect one set of running statistics for both of its uses -
prior samples and reconstructions; in training it is called once on noise and twice on
embeddings per step - and the validation and the sample sheets read it in eval mode with that
set. Probes on the 255 monitoring clips (`scratch/gan-cycle/work/bn_probe.py`,
`reconstruction_probe.py`; masked error / how much the reconstruction follows the clip / its
correlation with the target):

| checkpoint (step) | as the sheets show it | with statistics of reconstruction batches | with batch statistics (what training sees) |
| --- | --- | --- | --- |
| `seg02-28-fade` (18 000) | 0.0111 / 0.55 / 0.77 | 0.0377 / 0.00 / 0.04 (black) | 0.021 / 0.62 / 0.32 |
| `seg03-28-stab` (30 000) | 0.0157 / 0.31 / 0.62 | **0.0034 / 0.95 / 0.93** | 0.0036 / 0.95 / 0.93 |
| `seg04-56-fade` (36 000) | 0.0369 / 0.04 / 0.43 | 0.0416 / 0.00 / -0.03 | 0.047 / 0.29 / 0.13 |
| `seg05-56-stab` (48 000) | 0.0339 / 0.12 / 0.30 | 0.0377 / 0.07 / 0.14 | 0.038 / 0.54 / 0.09 |

* **What the author saw.** At the end of the fade-in the two paths still have the same
  activation statistics (a reconstruction batch differs from the running variance by a ratio
  of 1.16, a prior batch by 1.14), so the mixed set renders faithful reconstructions: the
  sheet of step 18 000 is the better-looking one. After the stabilisation the paths have
  separated (reconstruction batch 0.50 of the running variance, down to 0.28 in one layer;
  prior batch 1.63): in eval mode the reconstructions are over-normalised into the grey
  sector of the step-30 000 sheet, while its prior row - the other path - looks fine.
* **What is true of the networks.** With the statistics of their own path, the generator of
  step 30 000 reconstructs the unseen monitoring clips with error 0.0034 and correlation
  0.93 - the same as in training mode - and the generator of step 18 000 does not (black in
  eval mode, correlation 0.32 in training mode). So the stabilisation made the generator
  better, not worse, and the sheets and `val_rec` said the opposite. The encoder agrees:
  few-shot 0.625 at step 30 000 against 0.110 at step 18 000.
* **What it does not change.** At 56 px (steps 36 000 and 48 000) no statistics rescue the
  reconstruction: black in every mode, correlation 0.09-0.14 in training mode, against
  0.007-0.010 on training batches (`train_l_rec`). At 28 px the training batches (0.0032)
  and the unseen clips (0.0036) agreed; at 56 px unseen clips reconstruct three to five times
  worse than the batches the run trains on. That gap - the generator reconstructing what the
  cache holds and not what it does not - appeared with the 56 px fade-in in this run, and it
  is the better description of what went wrong than the grey sheets, which the sheets of
  training-time statistics exaggerated.
* **Fixed** (`bb6f9e1`): `val_rec` and `val_l1` are measured with running statistics estimated
  on the reconstruction batches of the monitoring subset (`batchnorm_statistics_from`: a
  cumulative average over the validation batches in train mode, the statistics of training
  restored afterwards, no parameter, optimizer state or random generator touched); the error
  with the statistics of training stays in the records as `val_rec_mixed` and `val_l1_mixed`.
  The sample sheet (`render_gan_sheet`) draws its prior row with the statistics of prior
  batches and its reconstruction rows with those of the monitoring clips. The records of the
  runs before that commit hold the mixed values under `val_rec`; the sheets of the two
  finished runs were re-rendered next to the trainer's as
  `samples/<tag>-recalibrated.png` (`scratch/gan-cycle/work/rerender.py`): at step 30 000 the
  four clips reconstructed with their chambers and walls (bright blocks in the overlay corners
  where the new statistics overshoot), at step 48 000 still black frames with a border.
* **Decisions of the author on 2026-12-13.** `latent_dim` 256 for the GAN runs
  (`configs/gan.yaml`, `cec1d99`): the embedding of the encoder, the input of the generator and
  the space of the cycle loss; nothing in the code assumes a size, the few-shot notebooks
  check that the runs of a family share it, `configs/base.yaml` keeps 128 for the VAE, and the
  clip store is not affected (its fingerprint covers the preprocessing chain). The schedule
  of the next run (the four options above) is still to be chosen.

Noted at the launch: a `physionet download mimic-iv-echo --include files/p11/*` process (pid 3252) has been running since 2026-12-11 23:48. It is not the executor's. It adds files to the mirror; the index and the pools stay as frozen (no rebuild). (No longer alive at 11:55 on 2026-12-13; the pools were not rebuilt.)

### 6.5.1 Third attempt: the cycle loss off, a warm-up and a linear decay (stage 5 again, from 2026-12-13 11:58)

The author's decision of 2026-12-13 on the four options of section 6.5 (task section 11.9: the
loss is the author's to change). The wording of the request left two points open ("disable all
phase-related losses", "linear decay proportional to the level"); the executor asked and the
author chose:

1. **The whole cycle loss off:** `gan.lambda_cycle = 0`. `L_E` is the masked reconstruction plus
   the adversarial term; `L_plane`, `L_radius`, `L_angle` and `L_close` are still computed and
   recorded (`train_cycle_*`, `val_cycle_*`) and pull nothing. With this schedule the run is the
   λ = 0 arm of the task (`gan-full-mnv4-lam0`).
2. **A warm-up and a linear decay of the generator's rate at every level.** New in `1c66dbe`:
   `gan.lr_warmup` (`run_gan.ps1 -LrWarmup`) is the number of steps at the start of a level over
   which the rate rises linearly from `gan.lr_generator` to `gan.lr_generator_peak`; the decay
   (`gan.lr_decay`) covers what is left of the stabilisation; a level ends at
   `gan.lr_generator` and the next one starts there, so no level begins with a jump. Chosen:
   floor `gan.lr_generator = 6e-4` - the rate above which the discriminator stayed even with the
   generator at 56 px in the second run (0.57-0.70 above 6e-4, 0.86-0.93 below 3.6e-4) - peak
   1e-3, warm-up 6 000 steps (a fade-in), `linear`. The alternative put to the author was the
   same rise with a fall to 2e-4, the range in which the discriminator won at 56 px.
3. **The discriminator untouched:** `gan.lr_discriminator = 2e-4`, no regularisation.

Everything else as in the second run: 6 000 / 12 000 steps (84 000), `buffer`, cache 10 240,
`replace_rate` 0.075, `balance_grads` 1 (with the cycle weight at 0 it bounds the adversarial
term only; `train_scale_cycle` reads 1 from now on), the clip store. New through `cec1d99`:
`latent_dim` 256 (the generator has 13.5 M parameters; 7.1 M at 128, the difference being its
stem).

| segment | steps | `lr_g` |
| --- | --- | --- |
| 14 px, stab | 1-12 000 | 6.00e-4 rising to 1.00e-3 at 6 001, then linear back to 6.00e-4 |
| every fade-in (28, 56, 112, 224 px) | 6 000 | 6.00e-4 rising linearly to 9.999e-4 |
| every stabilisation | 12 000 | 1.00e-3 falling linearly to 6.00e-4 |

Launch (11:58:18, a persistent background process; console log
`scratch/gan-cycle/console/full-mnv4-lam0-warm.log`):

```
uv run echocg train-gan --config configs/gan.yaml --name gan-full-mnv4-lam0 --device cuda --set backbone=mobilenetv4_conv_s --set gan.lambda_cycle=0 --set gan.sampling=buffer --set replace_rate=0.075 --set gan.steps_fade=6000 --set gan.steps_stab=12000 --set clip_store_dir=data/clip-store --set gan.lr_generator=0.0006 --set gan.lr_generator_peak=0.001 --set gan.lr_decay=linear --set gan.lr_warmup=6000 --set gan.balance_grads=1
```

Both pools matched (`6abffac7a623`, `b8b186ee8aaa`); `env.txt` records `1c66dbe+dirty` (the
tree differed in the uncommitted plan note only). The train cache of 10 240 clips was ready in
25 s from the store (10 495 hits, 0 misses; 41 min in the second run); few-shot protocol 5 097
support and 1 236 query clips; `I:` had 430 GB free, 104 GB of RAM free before the launch.

First records at 14 px (12:02):

| step | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` | `val_proto_acc` | `train_step_s` | wait |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | 6.33e-4 | 0.46 / 0.45 / 0.99 | 1.396 | 1.248 | 0.527 | 0.0730 | 0.031 | 0.45 | 0.124 | 5 % |
| 1000 | 6.67e-4 | 0.47 / 0.44 / 1.00 | 1.397 | 1.190 | 0.489 | 0.0835 | 0.085 | 0.57 | 0.095 | 5 % |
| 1500 | 7.00e-4 | 0.48 / 0.46 / 1.00 | 1.394 | 1.195 | 0.492 | 0.0791 | 0.105 | 0.47 | 0.096 | 5 % |
| 2000 | 7.33e-4 | 0.46 / 0.48 / 1.00 | 1.392 | 1.186 | 0.490 | 0.0755 | 0.099 | 0.37 | 0.101 | 5 % |

The rate follows the warm-up; `lr_d` 2e-4 and `lr_e` 1e-4 constant; the discriminator balanced
from the first record. The cycle diagnostics are those of an embedding nobody shapes into a
cycle any more (first 2 000 steps: relative radius 1.18-2.41, flatness 0.73-0.83, angle error
52-59 degrees). For comparison, the
second run at the same steps: `train_l_rec` 0.066 at 500 and 0.054 at 4 000; `val_rec` 0.088
at 500 and 0.052 at 4 000 (mixed BatchNorm statistics).

Checks by wakeup: the end of 14 px (about 12:25), of 28 px, of the 56 px fade-in - where both
earlier attempts saturated the discriminator and lost the prior samples - and of the 56 px
stabilisation, where both fell to chance. Reference points of the second run: few-shot 0.172
(12 000), 0.110 (18 000), 0.625 (30 000), 0.312 (36 000), 0.085 (48 000). Step times at 112 and
224 px with this configuration are not measured yet; the duration of the run is forecast from
the levels that have records.

**Check at 12:39 (2026-12-13): alive; few-shot 0.008 at the end of 14 px, then 0.595 at the
end of the 28 px fade-in.**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2000 | 14, stab | 7.33e-4 | 0.46 / 0.48 / 1.00 | 1.392 | 1.186 | 0.490 | 0.0755 | 0.099 / 0.064 | 0.37 | |
| 4000 | 14 | 8.67e-4 | 0.49 / 0.49 / 1.00 | 1.388 | 1.264 | 0.568 | 0.0484 | 0.094 / 0.094 | 0.53 | |
| 6000 | 14 | 1.00e-3 | 0.48 / 0.49 / 0.99 | 1.388 | 1.289 | 0.590 | 0.0268 | 0.119 / 0.044 | 0.27 | |
| 8000 | 14 | 8.67e-4 | 0.47 / 0.48 / 0.99 | 1.388 | 1.308 | 0.594 | 0.0194 | 0.166 / 0.031 | 0.53 | |
| 10000 | 14 | 7.33e-4 | 0.49 / 0.49 / 1.00 | 1.387 | 1.294 | 0.572 | 0.0191 | 0.446 / 0.040 | 0.76 | |
| 12000 (12:21:04) | 14 | 6.00e-4 | 0.49 / 0.49 / 1.00 | 1.387 | 1.298 | 0.580 | 0.0166 | 0.270 / 0.023 | 0.51 | **0.008** |
| 12500 (12:22:29) | 28, 0.08 | 6.33e-4 | 0.98 / 0.97 / 0.98 | 0.189 | 5.286 | 0.051 | 0.0195 | 0.029 / | 0.78 | |
| 13500 (12:25:10) | 28, 0.25 | 7.00e-4 | 0.75 / 0.78 / 1.00 | 1.015 | 2.212 | 0.011 | 0.0105 | 0.094 / | 0.59 | |
| 14000 (12:26:29) | 28, 0.33 | 7.33e-4 | 0.50 / 0.50 / 1.00 | 1.584 | 0.862 | 0.010 | 0.0090 | 0.064 / 0.022 | 0.82 | |
| 16000 (12:31:50) | 28, 0.67 | 8.67e-4 | 0.49 / 0.49 / 1.00 | 1.612 | 0.784 | 0.006 | 0.0056 | 0.011 / 0.011 | 0.76 | |
| 18000 (12:38:11) | 28, 1.00 | 1.00e-3 | 0.50 / 0.50 / 1.00 | 1.682 | 0.812 | 0.004 | 0.0044 | 0.009 / 0.006 | 0.86 | **0.595** |

* **14 px (11:58:44-12:21:04).** 12 000 steps in 22 min 20 s (0.094 s per step, data wait
  5 %); the few-shot windows came from the store in 8 s, the evaluation took 28 s. Few-shot at
  the end: **0.008** - 10 of 1 236 queries over 20 classes, chance 0.05 - against 0.172 in the
  second run and 0.251 in the λ = 0 pilot after 500 steps on 2 048 clips; `val_proto_acc`
  0.22-0.78 at the same level without a trend. The discriminator balanced at every record
  (0.46-0.49 / 0.44-0.49, on reconstructions 0.96-1.00). `L_E` rose 0.49 -> 0.60 as its
  adversarial term grew 0.42 -> 0.61 while `train_l_rec` fell 0.073 -> 0.015-0.019; `L_D`
  1.396 -> 1.387, `L_G` 1.19-1.32; gradient norms E 0.045-0.196, G 0.015-0.152, D 0.10-0.58.
  `lr_g` on its triangle: 6.33e-4 at 500, 1.00e-3 at 6 000, 6.00e-4 at 12 000. The cycle
  diagnostics are those of an embedding nobody shapes into a cycle (relative radius 0.46-2.50,
  angle error 43-59 degrees, flatness 0.83-0.89).
* **`val_rec` at 14 px reads worse than the generator is.** With per-path statistics it rose
  along the level (0.03 -> 0.09-0.12 -> 0.20-0.45) while `val_rec_mixed` stayed at 0.02-0.09.
  The reconstruction probe on the 255 monitoring clips
  (`scratch/gan-cycle/work/reconstruction_probe.py`; masked error; the best constant image
  0.0159, the mean target frame 0.0127): this run's `seg01-14-stab` 0.0230 (follows the clip
  0.91, correlation 0.66) in eval mode with the statistics of training and 0.118 (2.68, 0.20)
  with batch statistics; the second run's `seg01-14-stab` 0.0149 (0.76, 0.74) and 0.411 (4.91,
  0.15). At 14 px unseen clips reconstruct moderately with the statistics of training and badly
  with batch statistics in both runs, and the per-path statistics - one set of moments pooled
  over the validation batches - fit worse than either. Not pursued: `val_rec` is compared
  within a level and read next to `val_rec_mixed`.
* **28 px fade-in (12:21:06-12:38:13, 17 min; 0.13-0.18 s per step, wait 4-7 %).** The known
  transient at its start: D at 0.98 / 0.97 (alpha 0.08) and 0.97 / 0.98 (0.17), 0.75 / 0.78 at
  0.25; in balance, 0.49-0.50 / 0.49-0.50, from alpha 0.33 to the end. The generator's rate
  restarted at 6.33e-4: the level began at the floor, without the jump to 1e-3 of the second
  run. `L_G` 5.3 -> 0.78, `train_l_rec` 0.0195 -> 0.0044 (0.0083 at the start of the second
  run's 28 px stabilisation), `L_E` 0.051 -> 0.0044 with the encoder's adversarial term
  0.10 -> 0.0000 (D takes the reconstructions for real throughout: 0.98-1.00): the encoder is
  driven by the reconstruction alone. Generator gradient norm 0.4-3.4, discriminator's 2.6 ->
  82 (the unclipped norm, as in the second run). `val_rec` 0.029 -> 0.009 (mixed 0.006): at
  this point unseen clips reconstruct nearly as well as the training batches.
  `val_proto_acc` 0.76-0.88 from alpha 0.33.
* **Few-shot at the end of the fade-in: 0.595** - 0.110 in the second run, 0.294 in the first
  attempt - after 0.008 at 14 px. The class structure of the embedding appears with the 28 px
  level in this run too (second run: 0.172 -> 0.110 -> 0.625); where the second run's best on
  the way was 0.625, at the end of its 28 px stabilisation, this run is at 0.595 one segment
  earlier.

The run continues. Forecast at the measured step times: end of the 28 px stabilisation about
13:13, of the 56 px fade-in 13:40-13:48, of the 56 px stabilisation 14:35-14:58. Wakeups at
13:20, 13:55 and 15:05.

**Check at 13:48 (2026-12-13): alive; few-shot 0.266 at the end of the 28 px stabilisation
and 0.017 at the end of the 56 px fade-in. The author's observation of 13:30 - the
stabilisation of segment 3 seems to work wrong, its sample sheet shows four black
reconstructions - is right about the sheet and wrong about the training: the cause is in
evaluation, see the diagnosis below. At 56 px the run is where the second run was.**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 18500 | 28, stab | 9.83e-4 | 0.50 / 0.50 / 1.00 | 1.630 | 0.786 | 0.0050 | 0.0045 | 0.036 / 0.005 | 0.78 | |
| 22000 | 28 | 8.67e-4 | 0.50 / 0.50 / 1.00 | 1.548 | 0.761 | 0.0034 | 0.0033 | 0.006 / 0.004 | 0.92 | |
| 26000 | 28 | 7.33e-4 | 0.50 / 0.50 / 1.00 | 1.528 | 0.759 | 0.0028 | 0.0026 | 0.007 / 0.003 | 0.94 | |
| 28000 | 28 | 6.67e-4 | 0.50 / 0.50 / 1.00 | 1.516 | 0.753 | 0.0024 | 0.0023 | 0.038 / 0.002 | 0.98 | |
| 30000 (13:09:11) | 28 | 6.00e-4 | 0.50 / 0.50 / 1.00 | 1.521 | 0.759 | 0.0024 | 0.0022 | 0.037 / 0.002 | 0.94 | **0.266** |
| 30500 (13:11:32) | 56, 0.08 | 6.33e-4 | 0.97 / 0.97 / 0.24 | 0.248 | 32.417 | 0.670 | 0.3174 | 0.026 / 0.026 | 0.37 | |
| 31000 (13:13:49) | 56, 0.17 | 6.67e-4 | 0.99 / 0.99 / 0.66 | 0.289 | 20.476 | 0.132 | 0.0850 | 0.039 / 0.039 | 0.25 | |
| 31500 (13:16:06) | 56, 0.25 | 7.00e-4 | 0.98 / 0.98 / 0.67 | 0.450 | 19.746 | 0.073 | 0.0606 | 0.024 / 0.023 | 0.24 | |
| 32000 (13:18:22) | 56, 0.33 | 7.33e-4 | 0.98 / 0.98 / 0.71 | 0.257 | 19.112 | 0.073 | 0.0555 | 0.040 / 0.038 | 0.31 | |
| 33000 (13:23:18) | 56, 0.50 | 8.00e-4 | 0.95 / 0.95 / 0.98 | 0.655 | 13.742 | 0.024 | 0.0223 | 0.038 / 0.041 | 0.35 | |
| 33500 (13:26:45) | 56, 0.58 | 8.33e-4 | 0.88 / 0.89 / 1.00 | 1.373 | 11.284 | 0.016 | 0.0157 | 0.041 / 0.041 | 0.61 | |
| 34500 (13:32:44) | 56, 0.75 | 9.00e-4 | 0.90 / 0.89 / 0.51 | 1.533 | 14.160 | 0.219 | 0.1942 | 0.055 / 0.031 | 0.16 | |
| 35000 | 56, 0.83 | 9.33e-4 | 0.63 / 0.62 / 0.96 | 2.515 | 4.202 | 0.112 | 0.1091 | 0.031 / 0.041 | 0.35 | |
| 36000 (13:41:39) | 56, 1.00 | 1.00e-3 | 0.85 / 0.86 / 1.00 | 0.873 | 4.797 | 0.075 | 0.0745 | 0.041 / 0.041 | 0.33 | **0.017** |
| 36500 (13:44:21) | 56, stab | 9.83e-4 | 0.89 / 0.91 / 1.00 | 0.590 | 4.246 | 0.027 | 0.0265 | 0.030 / 0.028 | 0.31 | |

* **28 px stabilisation (12:38:13-13:09:11, 31 min; 0.12 s per step, wait 4 %).** D at 0.50 /
  0.50 at every record and on the reconstructions 1.00; `lr_g` linear 9.83e-4 -> 6.00e-4;
  `L_D` 1.63 -> 1.52, `L_G` 0.79 -> 0.76, `train_l_rec` 0.0045 -> 0.0022 (0.0032 at the end of
  the second run's 28 px), the encoder's adversarial term 0.001 -> 0.0001, `L_E` 0.0050 ->
  0.0024: the encoder is driven by the reconstruction alone, with a gradient norm of
  0.008-0.018. Generator gradient norm 0.36 -> 0.12-0.15, discriminator's 64-75. `val_rec`
  alternates between 0.005-0.013 and 0.035-0.038 record to record while `val_rec_mixed` is
  smooth (0.0022-0.0094); `val_proto_acc` 0.33-0.98, `val_cycle_relative_radius` 0.38-4.90,
  flatness 0.78-0.87, angle error 38-54 degrees. Few-shot at the end: **0.266** (second run
  0.625) after 0.595 at the end of the fade-in. `samples/seg03-28-stab.png`: all four
  reconstructions black (pixel mean and spread 0.000 against 0.046-0.063 and 0.136-0.179 in
  `seg02-28-fade.png`); the prior row is echo-like texture (mean 0.038, spread 0.078, the
  nine samples differ: between-sample spread 0.0147).
* **56 px fade-in (13:09:12-13:41:41, 32 min; 0.22-0.31 s per step, wait 2-5 %).** D at
  0.97-0.99 on both sides from alpha 0.08 to 0.33 (the window warning at 13:18:08: "saturated
  ... in 91 % of the last 2 000 steps"), 0.95 at 0.50, 0.88 at 0.58, 0.90 at 0.75, 0.63 at
  0.83, 0.85 at 1.00; "back in balance up to step 36 000 (accuracy on real 0.19, on generated
  1.00)". `train_l_rec` 0.317 at alpha 0.08 (144 times the end of 28 px) -> 0.055 at 0.33 ->
  0.016 at 0.58 -> 0.194 at 0.75 -> 0.0745 at 1.00; the encoder's adversarial term 23.0 ->
  0.04, `L_E` 0.67 -> 0.075, encoder gradient norm 0.77-3.3, generator's 22-82. `val_rec`
  0.023-0.055 (mixed 0.023-0.041), `val_proto_acc` 0.16-0.61. Few-shot at the end of the
  fade-in: **0.017** (second run 0.312, first attempt 0.037). The generator's rate restarted
  at 6.33e-4: the level began at the floor. First record of the stabilisation (36 500): D
  0.89 / 0.91, `train_l_rec` 0.0265, `val_rec` 0.030.

**Diagnosis (2026-12-13 13:35-13:48; scratch probes under `scratch/gan-cycle/work/`:
`fewshot_probe.py`, `embedding_scale_probe.py`, `embedding_mode_probe.py`, `bn_layer_probe.py`,
`reconstruction_probe_clean.py`; read only, run next to the training run).**

1. **In eval mode the encoder blows a few clips up.** The 1 236 labelled val clips of the
   few-shot protocol, 48 frames each, embedded with the checkpoint's encoder in eval mode (as
   the run evaluates): the clip embedding's norm has quantiles 50 / 90 / 99 / 99.9 % and
   maximum of 18.1 / 21.8 / 64 446 / 337 556 / 394 359 at step 12 000, 54.0 / 65.3 / 76.1 /
   80.5 / 81.0 at 18 000, 61.8 / 70.6 / 3 623 / 722 271 / 1 590 158 at 30 000; the second
   run's step 30 000: 2.89 / 3.03 / 3.16 / 3.33 / 3.30. So at the end of both stabilisations
   so far 2-4 % of the clips (54 of 1 236 at 12 000, 22 at 30 000; 112 of the 5 097 support
   clips at 30 000) carry embeddings a thousand to 25 000 times the median, and at the end of
   the fade-in none. They are dark views: subcostal 11, psax_az 5, plax_far 3 of the 22
   (support: subcostal 40, psax_az 26, psax_pap 12, plax_far 10, suprasternal 9); for all 48
   frames of such a clip, not single frames; the big frames are darker and flatter than the
   rest (mean 0.017 against 0.042, spread 0.066 against 0.109).
2. **Train mode does not have it.** The same frames in train mode (batch statistics of
   batches of three clips): norms 57.3 / 72.7 / 88.1 / 96.3 / 99.0, no clip above ten times
   the median; the largest eval-mode clip (1 590 158) has 55.4 there.
3. **Where.** Forward hooks on the 46 `BatchNorm2d` layers of the encoder, the largest clip
   against one of median norm, in eval mode. Layer 39 holds channels of running variance
   5.6e-45 (zero) and the clip's own activation variance there is 1.6e11 times the running
   one (largest output 964 against 22.9 for the median clip); layer 42 again 5.6e-45 and
   8.5e13 times (3.4e4 against 19.9); the amplification then carries through layers 40, 41,
   43, 44, 45 (own variance over running variance up to 2.3e8) to 1.4e5 at the last layer
   against 3.6. Dead channels of the deepest BatchNorm layers - never active in the training
   batches, so of zero running variance - are switched on by these dark frames; eval mode
   divides by the square root of `eps` and the layers compound it, train mode by the
   batch's own variance.
4. **What it does to the sheet and `val_rec`.** Since `bb6f9e1` both read the generator with
   statistics estimated on the validation embeddings; a few giant ones dominate those
   statistics and every reconstruction comes out black. Reconstruction probe on the 255
   monitoring clips at step 30 000 (`reconstruction_probe_clean.py`; masked error; the best
   constant image 0.0201): with the statistics of training 0.0023 on every clip (correlation
   0.96) and 0.0021 on the 250 clips below ten times the median norm (0.96); with statistics
   estimated on every clip 0.0369 - black, intensity 0.005, correlation 0.02, the sheet - and
   0.0116 (correlation 0.85) on the 250 kept clips. So the black sheet and the 0.035-0.038
   of `val_rec` are the error of black on clips whose embeddings are normal; the generator of
   step 30 000 reconstructs unseen clips. The jumping `val_proto_acc` and cycle diagnostics
   of the level are the same outliers (a single giant clip sets the spread of the centres).
5. **What it does to few-shot.** The same eval-mode embeddings with the nearest-centre rule
   on the unit sphere (`fewshot_probe.py`; rule A unchanged apart from the normalisation):
   this run 0.008 Euclidean against **0.425** cosine at 12 000, 0.595 against 0.597 at 18 000,
   0.266 against **0.660** at 30 000; the second run 0.172 / 0.308 at 12 000, 0.110 / **0.593**
   at 18 000, 0.625 / 0.625 at 30 000, 0.312 / **0.585** at 36 000, 0.085 / **0.554** at
   48 000; the first attempt 0.380 / 0.559 at 18 000, 0.037 / 0.397 at 22 000, 0.087 / 0.216
   at 29 000. A class centre that contains one giant clip is drawn out of its class, and
   Euclidean distances between clips are their norm differences; the direction of the
   embedding keeps the class. (Few-shot with train-mode embeddings - 0.329 Euclidean, 0.396
   cosine at 30 000 - is not a clean comparison: the batch statistics of three clips make an
   embedding depend on its batch companions.)
6. **56 px is not that.** The same probe at the end of the 56 px fade-in: this run (36 000)
   0.0409 with the statistics of training, 0.0382 with batch statistics, 0.0411 per path, and
   0.0411 / 0.0361 / 0.0355 on the 249 kept clips - no better than black in any mode, with
   or without the outliers; the second run 0.0369-0.0482 at 36 000 and 0.0339-0.0553 at
   48 000. The failure of the reconstruction path on unseen clips at 56 px is the generator's,
   as read in section 6.5; what the Euclidean few-shot said about the encoder on the way
   (0.110, 0.312, 0.085) is partly this artefact.
7. **The blown-up clips against all the others, on the unit sphere** (`fewshot_probe.py`,
   14:09). This run: step 12 000 - 47 query clips above ten times the median norm, 0 of them
   right by direction, 0.434 on the other 1 189 (Euclidean 0.008, cosine 0.425); step 30 000 -
   22, 1 of 22, **0.671** on the others (0.266, 0.660); step 36 000 - 39, 0 of 39, **0.105**
   on the others (0.017, 0.119). The second run at 48 000 - 29, 0 of 29, 0.568 on the others
   (0.085, 0.554). So through 28 px the direction of the embedding keeps the class and only
   the scale is wrong; at the end of the 56 px fade-in of this run the direction is gone too
   (0.671 -> 0.105): in this run the collapse at 56 px took the encoder with it, where in the
   second run the encoder's direction survived the generator's failure (0.585 at 36 000, 0.568
   at 48 000).

**The author's decision (2026-12-13 13:53): the embedding on the unit sphere.** To the two
questions of 13:50 (monitoring, encoder and protocol) the author asked for a better
explanation and agreed with the L2-normalised embedding. Done in `eabbdf3` (302 tests; code
only, not pushed):

* `gan.l2_embed` (default `False`; `configs/gan.yaml` sets it `true` for the GAN runs):
  `Encoder(embed_l2=True)` returns `mu / |mu|` per frame in `forward` and `embed` alike,
  `logvar` untouched; `train_gan` builds its encoder with it, `export.load_encoder` restores
  it from the run's config, so the export reads the encoder as the run did (one line of
  `export.py`: a necessary departure from task section 11.5, flagged to the author). The VAE
  of regime (a) does not use it (its KL fixes the scale). The prior `z` stays `N(0, I)`
  (typical length 16 against 1 for an embedding). On `--resume` the field blocks like the
  schedule: it changes the model.
* What it removes: the scale of the embedding in training and in every reading of it - the
  per-path generator statistics, the Euclidean few-shot (which becomes a cosine rule: a
  nearest centre among unit vectors), the prototype accuracy, the cycle diagnostics, the
  sheets, and the export of stage 6. For the checkpoints measured the Euclidean few-shot of
  an L2 run reads as the cosine column above.
* What it does not remove: the eval-mode normalisation of the encoder. The frames that blow
  up keep a direction of the blown-up channels: at the checkpoints measured 0-1 of 22-47 of
  them are right by direction (2-4 % of the clips), the ceiling of the few-shot by the length
  of the others. Nor the failure at 56 px: it happens in train mode too, where no embedding
  blows up, and with or without the blown-up clips (item 6).
* The monitoring fix of 13:50 (robust per-path statistics, cosine few-shot in the records)
  is not made: for runs with `gan.l2_embed` the statistics cannot be dominated by scale any
  more, and the few-shot needs no second number.
* Next run with it, same schedule as this one otherwise: `gan-full-l2-mnv4-lam0` (tag `l2`:
  a variant of the model), to launch when this run is stopped; `runs/gan-full-mnv4-lam0`
  stays as the record of the attempt without it. The scratch probes under
  `scratch/gan-cycle/work/` build their encoder with `embed_l2=cfg.gan.l2_embed`.

**The dead channels (2026-12-13 14:10-14:30; the author asked what can be done about them).**

* *What they are.* BatchNorm channels whose input is the same on every training batch, so
  their running variance decays to zero (measured 5.6e-45, the smallest float32 normal, or
  1e-16 to 1e-38 on the way): the unit before them is a ReLU that outputs 0 for every training
  frame. They sit in the last stage of the backbone (`blocks.3.*.dw_mid.bn`, some
  `pw_exp.bn`). The ImageNet weights carry 6 of them; training makes more: this run 102 at
  step 12 000-36 000 (26 of 512 in `blocks.3.4.dw_mid`, 29 of 512 in `3.5.dw_mid`, 24 of 384
  in `3.3.dw_mid`: 5-6 %), the second run 245 at step 48 000 (66, 51, 62, 55: 10-16 %). In
  training they are constant output: unused capacity, nothing else. They matter in evaluation
  only, because there a frame is normalised by the stored statistics and a training batch by
  its own, which includes the rare frame's share.
* *Nothing applied after training works* (`dead_channel_probe.py`: the labelled clips embedded
  in eval mode; few-shot read as an L2 run reads it). This run's step 30 000 / the second
  run's step 48 000: as trained 22 / 29 query clips above ten times the median norm, few-shot
  0.668 / 0.578; the scale of the channels below a running variance of 1e-12, 1e-5 or 1e-4 set
  to 0 ("dead stays dead") 22, 20, 20 / 29, 29, 18 clips and 0.669, 0.671, 0.665 / 0.578,
  0.578, 0.581 - the largest norm falls (1.59e6 -> 1.47e5; 1.67e6 -> 5.7e4), the blown-up
  clips stay; running variance floor 1e-4: 20 / 24 clips, 0.675 / 0.580; floor 1e-2: 0 / 0
  clips, 0.600 / 0.539; BatchNorm `eps` 1e-1 at evaluation: 0 / 0, 0.151 / 0.177; the
  normalised activation clipped at 6 at evaluation: 0 / 0, 0.173 / 0.140. The blow-up is not
  a handful of dead channels: dark frames lie far outside the stored mean and variance of many
  channels of small variance, and ordinary frames live on heavy-tailed normalised activations
  (a clip at 6 turns every embedding into norm 496 against 62 and the few-shot into 0.17), so
  every bound that removes the blow-up removes class information with it.
* *What removes it by construction* (training time, so that training sees what evaluation
  sees): (1) the BatchNorm statistics of the backbone frozen during training, optionally set
  once to the echo domain before (a flag; `Encoder.train` keeps the BatchNorm layers in eval
  mode; the affine parameters stay trainable): no variance can decay, a rare frame is
  normalised the same way in both modes, and the loss on the dark clips of the cache corrects
  what it does; the VAE baseline trains its BatchNorm as before, so the two encoders differ
  in that too; (2) GroupNorm in place of BatchNorm: a frame is normalised by its own
  statistics, no stored statistics at all; a larger change to a pretrained backbone. Not
  made: the author's decision. To be tried on a run to 28 px (about 70 min from the store)
  before a full one, reading the embedding norms as above.

What follows for the runs: the few-shot on windows, `val_rec`, `val_proto_acc` and the cycle
diagnostics of the records are eval-mode readings of an encoder that misbehaves in eval mode
for a few dark clips, and cannot by themselves tell a collapsed encoder from a blown-up
normalisation. The stop rule of this run (few-shot near chance at the end of the 56 px
stabilisation with D saturated) stays, with `val_rec` and the sheets read next to
`val_rec_mixed` and with the cosine few-shot of the segment checkpoint. Not changed on the
executor's own: the encoder (its BatchNorm in eval mode), the evaluation protocol of the task
(rule A, Euclidean) and the loss are the author's.

Forecast: end of the 56 px stabilisation about 14:35-14:45; wakeup at 14:45.

**The third attempt interrupted (2026-12-13 14:28, the author's word: "interrupt the current
training and start the new with L2").** Last records of its 56 px stabilisation: D at
0.94-1.00 on both sides from step 42 500 to 44 500, `L_D` 0.002-0.36, `L_G` 6-10,
`train_l_rec` 0.0096-0.0885, `val_rec` 0.024-0.042 (the error of black), `val_proto_acc`
0.31-0.84; the window warning at 14:28:08 ("saturated ... in 90 % of the last 2 000 steps, up
to step 44 850"). Stopped with the background process at about step 44 800. The wakeup of
14:45 was cancelled. `runs/gan-full-mnv4-lam0` stays as it is - interrupted: `.lock`,
`last.pt`, checkpoints `seg01` to `seg04`, three sheets, 89 records - and is not to be
resumed: it is the record of the attempt without L2. Not measured at its end: few-shot at
48 000.

### 6.5.2 Fourth attempt: the embedding on the unit sphere (stage 5 again, from 2026-12-13 14:29)

The author's instruction of 14:28: start the run with the L2-normalised embedding alone; no
measurements for the BatchNorm yet (the frozen-statistics option of the dead-channel section
waits).

Everything as in the third attempt except `gan.l2_embed: true` (through `configs/gan.yaml`,
`eabbdf3`): the cycle loss off, the generator's rate rising from 6e-4 to 1e-3 over every
fade-in and falling linearly back to 6e-4 over every stabilisation, the discriminator at 2e-4,
6 000 / 12 000 steps (84 000), `buffer`, cache 10 240, `replace_rate` 0.075,
`balance_grads` 1, the clip store, `latent_dim` 256.

Launch (14:29:19, a persistent background process; console log
`scratch/gan-cycle/console/full-l2-mnv4-lam0.log`; `env.txt` records `eabbdf3+dirty`, the
difference being the uncommitted plan note):

```
uv run echocg train-gan --config configs/gan.yaml --name gan-full-l2-mnv4-lam0 --device cuda --set backbone=mobilenetv4_conv_s --set gan.lambda_cycle=0 --set gan.sampling=buffer --set replace_rate=0.075 --set gan.steps_fade=6000 --set gan.steps_stab=12000 --set clip_store_dir=data/clip-store --set gan.lr_generator=0.0006 --set gan.lr_generator_peak=0.001 --set gan.lr_decay=linear --set gan.lr_warmup=6000 --set gan.balance_grads=1
```

`config.yaml` of the run: `l2_embed: true`, `latent_dim: 256`, `lambda_cycle: 0.0`. Both pools
matched; the train cache was ready in 25 s from the store (10 495 hits, 0 misses); few-shot
protocol 5 097 support and 1 236 query clips; 106 GB of RAM free before the launch. First
record (step 500, 14:30:56): `lr_g` 6.33e-4 (the warm-up), `L_D` 1.396, `L_G` 1.232, `L_E`
0.512, `train_l_rec` 0.0751, D 0.48 / 0.43 (on reconstructions 0.99), `val_rec` 0.093
(mixed 0.084), 0.12 s per step - within noise of the third run's first record (1.396, 1.248,
0.527, 0.0730, 0.46 / 0.45).

What to read differently from now on. Every embedding is of unit length: no clip can blow up
by scale, so the few-shot is the cosine rule (the Euclidean few-shot of an L2 run equals it),
the per-path generator statistics cannot be dominated by a few clips, and `val_rec` should sit
next to `val_rec_mixed` whenever the generator's statistics fit. References at the segment
ends - the third attempt: few-shot 0.008 (12 000; 0.425 by direction), 0.595 (18 000), 0.266
(30 000; 0.660 by direction), 0.017 (36 000; 0.119 by direction); the second run: 0.172,
0.110, 0.625, 0.312, 0.085; the VAE baseline 0.718.

Checks by wakeup: 15:20 (the ends of 14 px and of the 28 px fade-in), 15:50 (the end of 28
px), 16:25 (the end of the 56 px fade-in), 17:25 (the end of the 56 px stabilisation - the
verdict; stop there if D is saturated in most records of the level and the few-shot is near
chance, as in the three attempts before).

**Check at 15:20 (2026-12-13): alive at step 22 500 of the 28 px stabilisation; few-shot
0.401 at the end of 14 px and 0.611 at the end of the 28 px fade-in.**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2000 | 14, stab | 7.33e-4 | 0.46 / 0.48 / 1.00 | 1.394 | 1.218 | 0.512 | 0.0863 | 0.091 / 0.066 | 0.39 | |
| 4000 | 14 | 8.67e-4 | 0.49 / 0.48 / 1.00 | 1.389 | 1.284 | 0.576 | 0.0500 | 0.067 / 0.054 | 0.57 | |
| 6000 | 14 | 1.00e-3 | 0.48 / 0.47 / 0.98 | 1.390 | 1.327 | 0.604 | 0.0299 | 0.048 / 0.062 | 0.65 | |
| 8000 | 14 | 8.67e-4 | 0.49 / 0.48 / 0.97 | 1.388 | 1.329 | 0.594 | 0.0232 | 0.028 / 0.051 | 0.67 | |
| 10000 | 14 | 7.33e-4 | 0.50 / 0.47 / 0.97 | 1.389 | 1.314 | 0.549 | 0.0232 | 0.019 / 0.047 | 0.63 | |
| 12000 (14:52:05) | 14 | 6.00e-4 | 0.49 / 0.48 / 0.96 | 1.388 | 1.316 | 0.566 | 0.0223 | 0.032 / 0.041 | 0.57 | **0.401** |
| 12500 (14:53:31) | 28, 0.08 | 6.33e-4 | 0.96 / 0.97 / | 0.247 | 3.976 | 0.055 | 0.0215 | | | |
| 13500 (14:56:13) | 28, 0.25 | 7.00e-4 | 0.72 / 0.77 / | 1.259 | 1.976 | 0.023 | 0.0200 | | | |
| 14000 | 28, 0.33 | 7.33e-4 | 0.45 / 0.45 / 1.00 | 1.977 | 0.893 | 0.016 | 0.0142 | 0.014 / 0.023 | 0.49 | |
| 16000 | 28, 0.67 | 8.67e-4 | 0.48 / 0.48 / 1.00 | 1.775 | 0.863 | 0.010 | 0.0092 | 0.010 / 0.019 | 0.73 | |
| 18000 (15:08:36) | 28, 1.00 | 1.00e-3 | 0.49 / 0.49 / 1.00 | 1.874 | 0.878 | 0.0078 | 0.0074 | 0.010 / 0.022 | 0.88 | **0.611** |
| 20000 | 28, stab | 9.33e-4 | 0.47 / 0.48 / 1.00 | 1.675 | 0.779 | 0.0062 | 0.0060 | 0.006 / 0.022 | 0.92 | |
| 22500 (15:20:09) | 28 | 8.50e-4 | 0.48 / 0.48 / 1.00 | 1.628 | 0.779 | 0.0055 | 0.0051 | 0.016 / 0.022 | 0.90 | |

* **14 px (14:29:44-14:52:05, 22 min 20 s; 0.094-0.099 s per step, wait 5 %).** D balanced
  at every record, 0.46-0.50 / 0.47-0.48 (on reconstructions 0.96-1.00); `lr_g` on its
  triangle; `train_l_rec` 0.086 -> 0.022 (the third attempt: 0.075 -> 0.017); the encoder's
  adversarial term 0.44-0.62; `L_D` 1.388-1.394, `L_G` 1.22-1.33. Few-shot at the end:
  **0.401** - the third attempt's Euclidean 0.008 and 0.425 by direction at the same point,
  the second run's 0.172. With unit embeddings the evaluation reads the direction and nothing
  else, as expected.
* **The readings that jumped in the third attempt are steady now.** `val_rec` falls along the
  level (0.091 -> 0.019-0.032) below `val_rec_mixed` (0.041-0.066): the per-path statistics
  are no longer dominated by a few clips. `val_proto_acc` 0.39, 0.57, 0.65, 0.67, 0.63, 0.57
  at the six records against 0.37-0.76 without a trend in the third attempt.
* **28 px fade-in (14:52:06-15:08:38, 16.5 min; 0.128-0.132 s per step, wait 4 %).** The
  transient at its start as before and shorter: D at 0.96 / 0.97 (alpha 0.08), 0.95 / 0.98
  (0.17), 0.72 / 0.77 (0.25), 0.45 / 0.45 at 0.33 and 0.48 / 0.48 to the end; `L_G` 3.98
  (the third attempt: 5.29) -> 0.88; `train_l_rec` 0.0215 -> 0.0074; the encoder's adversarial
  term 0.01 -> 0.000. Few-shot at the end: **0.611** (third attempt 0.595, second run 0.110).
* **28 px stabilisation to step 22 500.** D 0.47-0.48 on both sides; `train_l_rec` 0.0070 ->
  0.0051 (third attempt 0.0045 -> 0.0032 at 21 500); `val_rec` 0.005-0.016, mixed 0.018-0.035;
  `val_proto_acc` 0.86-0.92. `L_D` 1.63-1.78 (third attempt 1.52-1.63): the discriminator's
  loss sits higher with unit embeddings. Gradient norms: encoder 0.03-0.09 (third attempt
  0.008-0.018), generator 0.6-1.3 (0.12-0.36), discriminator 41-88. No warnings.

The run continues; the end of the 28 px stabilisation is expected about 15:34, the wakeups
stay (15:50, 16:25, 17:25).

**Check at 15:50 (2026-12-13): alive at step 32 000 of the 56 px fade-in; few-shot 0.651 at
the end of 28 px; the 56 px transition started as saturated as in the attempts before.**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 23000 (15:20:09) | 28, stab | 8.33e-4 | 0.49 / 0.49 / 1.00 | 1.622 | 0.776 | 0.0053 | 0.0050 | 0.005 / 0.022 | 0.92 | |
| 25000 | 28 | 7.67e-4 | 0.49 / 0.49 / 1.00 | 1.575 | 0.772 | 0.0048 | 0.0044 | 0.005 / 0.019 | 0.92 | |
| 27500 | 28 | 6.83e-4 | 0.49 / 0.50 / 1.00 | 1.539 | 0.774 | 0.0041 | 0.0039 | 0.004 / 0.022 | 0.92 | |
| 30000 (15:39:31) | 28 | 6.00e-4 | 0.50 / 0.50 / 1.00 | 1.532 | 0.754 | 0.0038 | 0.0036 | 0.004 / 0.038 | 0.84 | **0.651** |
| 30500 (15:41:54) | 56, 0.08 | 6.33e-4 | 0.97 / 0.97 / 0.45 | 0.284 | 12.819 | 0.140 | 0.0690 | 0.054 / 0.031 | 0.43 | |
| 31000 (15:44:10) | 56, 0.17 | 6.67e-4 | 0.99 / 0.99 / 0.03 | 0.196 | 20.927 | 0.106 | 0.0474 | 0.038 / 0.037 | 0.33 | |
| 31500 (15:46:27) | 56, 0.25 | 7.00e-4 | 0.99 / 0.99 / 0.02 | 0.238 | 26.031 | 0.082 | 0.0428 | 0.034 / 0.037 | 0.18 | |
| 32000 (15:48:43) | 56, 0.33 | 7.33e-4 | 0.99 / 0.99 / 0.01 | 0.188 | 23.234 | 0.108 | 0.0362 | 0.045 / 0.037 | 0.27 | |

* **28 px stabilisation (15:08:38-15:39:31, 31 min; 0.12-0.13 s per step, wait 4-5 %).** D
  at 0.49-0.50 on both sides in every record; `lr_g` linear 9.83e-4 -> 6.00e-4; `train_l_rec`
  0.0070 -> 0.0036 (the third attempt 0.0045 -> 0.0022, the second run -> 0.0032); `L_D`
  1.53-1.62, `L_G` 0.75-0.78; the encoder's adversarial term 0.000; gradient norms E
  0.011-0.064, G 0.27-0.51, D 61-68. `val_rec` 0.0034-0.0194, mostly 0.0035-0.0074, under
  `val_rec_mixed` 0.018-0.038; `val_proto_acc` 0.84-0.96. Few-shot at the end: **0.651** -
  the third attempt's 0.266 by the Euclidean rule and 0.660 by direction at the same point,
  the second run's 0.625.
* **The sheet shows reconstructions.** `samples/seg03-28-stab.png`, read pixel by pixel: on
  the area where the targets have content (sector and overlays) the reconstructions have mean
  0.096-0.148 against the targets' 0.121-0.167 and correlation 0.46 / 0.76 / 0.76 / 0.81 with
  them; 54-63 % of the reconstructions' intensity lies outside that area, in the margins the
  masked loss leaves free (40-52 % in `seg02-28-fade.png`). The prior row holds nine
  different samples (between-sample spread 0.0161). The third attempt's sheet at the same
  point was four black frames.
* **56 px fade-in from 15:39:33 (0.22-0.23 s per step).** D at 0.97 / 0.97 at alpha 0.08 and
  0.99 / 0.99 from 0.17; on the reconstructions 0.45 -> 0.01: the discriminator rejects them
  entirely, where in the third attempt it still took 0.71 of them for real at alpha 0.33. The
  encoder's adversarial term 3.9 -> 8.7 -> 11.5 -> 10.7 (third attempt 23.0 -> 3.1), `L_G`
  12.8 -> 20.9 -> 26.0 -> 23.2 (19.1 at alpha 0.33), `train_l_rec` 0.069 -> 0.036 (0.055),
  generator gradient norm 19-75, encoder's 0.02-0.09. `val_rec` 0.034-0.054 against 0.023
  for a constant image: unseen clips reconstruct worse than black. `val_proto_acc` 0.18-0.43.
  The window warning at 15:48:29: "discriminator saturated ... in 92 % of the last 2 000
  steps, up to step 31 950". The generator's rate restarted at 6.33e-4.

The run continues to the end of the 56 px stabilisation (about 17:00) for the verdict; the
wakeups stay (16:25, 17:25).

**Check at 16:25 (2026-12-13): alive at step 40 000 of the 56 px stabilisation; few-shot 0.070
at the end of the 56 px fade-in; the collapse of the earlier attempts reproduced with the
unit-sphere embedding.**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32500 | 56, 0.42 | 7.67e-4 | 0.97 / 0.97 / 0.02 | 0.551 | 25.228 | 0.142 | 0.0380 | 0.046 / 0.041 | 0.24 | |
| 33000 | 56, 0.50 | 8.00e-4 | 0.95 / 0.95 / 0.04 | 0.578 | 24.874 | 0.097 | 0.0425 | 0.032 / 0.029 | 0.24 | |
| 33500 | 56, 0.58 | 8.33e-4 | 0.89 / 0.88 / 0.09 | 1.347 | 22.102 | 0.093 | 0.0385 | 0.050 / 0.042 | 0.18 | |
| 34000 | 56, 0.67 | 8.67e-4 | 0.79 / 0.79 / 0.18 | 2.018 | 14.509 | 0.078 | 0.0411 | 0.031 / 0.026 | 0.24 | |
| 34500 | 56, 0.75 | 9.00e-4 | 0.69 / 0.69 / 0.26 | 2.214 | 9.010 | 0.066 | 0.0425 | 0.052 / 0.034 | 0.29 | |
| 35500 | 56, 0.92 | 9.67e-4 | 0.85 / 0.88 / 0.10 | 0.766 | 8.486 | 0.066 | 0.0450 | 0.042 / 0.032 | 0.20 | |
| 36000 (16:07:07) | 56, 1.00 | 1.00e-3 | 0.87 / 0.88 / 0.11 | 0.766 | 9.168 | 0.059 | 0.0398 | 0.043 / 0.031 | 0.25 | **0.070** |
| 37000 | 56, stab | 9.67e-4 | 0.87 / 0.90 / 0.11 | 0.683 | 12.707 | 0.053 | 0.0399 | 0.065 / 0.047 | 0.22 | |
| 38500 (16:17:51) | 56 | 9.17e-4 | 0.93 / 0.95 / 0.04 | 0.376 | 10.155 | 0.066 | 0.0399 | 0.031 / 0.027 | 0.18 | |
| 40000 (16:24:15) | 56 | 8.67e-4 | 0.94 / 0.95 / 0.04 | 0.344 | 10.666 | 0.067 | 0.0402 | 0.031 / 0.028 | 0.33 | |

* **56 px fade-in (15:39:33-16:07:09, 27.5 min; 0.222-0.226 s per step, wait 2 %).** D came
  off its saturation only to alpha 0.75 (0.97 at 0.42, 0.95 at 0.50, 0.89 at 0.58, 0.79 at
  0.67, 0.69 at 0.75) and went back (0.73 at 0.83, 0.85 at 0.92, 0.87 at 1.00); "back in
  balance up to step 34 650" at 16:00:47. On the reconstructions 0.02 -> 0.26 (alpha 0.75) ->
  0.11. `L_G` 25.2 -> 9.0 -> 9.2, `L_D` 0.55 -> 2.21 -> 0.77. **`train_l_rec` stayed flat at
  0.038-0.045 through the whole fade-in** - in the third attempt 0.0555 -> 0.0157 -> 0.194 ->
  0.0745: the generator reconstructs its own training batches no better than black. The
  encoder's adversarial term 12.0 -> 4.3, `L_E` 0.14 -> 0.059, encoder gradient norm
  0.01-0.02, generator's 38-75. `val_rec` 0.030-0.110 (mixed 0.026-0.083);
  `val_proto_acc` 0.18-0.39. Few-shot at the end: **0.070** (the third attempt 0.017, 0.119
  by direction; the second run 0.312, 0.585 by direction).
* **The sheet `samples/seg04-56-fade.png`: the signature of the collapse.** The nine prior
  samples are one image (the standard deviation of the panels' means 0.0007, their mean
  pairwise distance 0.0094, against 0.0161 and 0.0387 in `seg03-28-stab.png`). The
  reconstructions on the targets' content area have mean 0.130-0.163 against the targets'
  0.132-0.195 with correlation 0.02-0.26 with them: a bright texture that does not follow the
  clip (0.46-0.81 at 28 px). 9-33 % of their intensity lies outside the content area.
* **56 px stabilisation to step 40 000 (0.202-0.204 s per step).** D at 0.87-0.94 / 0.89-0.95,
  on the reconstructions 0.04-0.11; `L_D` 0.34-0.70, `L_G` 9.0-13.6; `train_l_rec` 0.040 flat;
  the encoder's adversarial term 4.3-6.5, `L_E` 0.053-0.071; `val_rec` 0.031-0.065 (mixed
  0.027-0.047); `val_proto_acc` 0.18-0.33; gradient norms E 0.007-0.015, G 25-51, D 26-54.

What this shows: the L2-normalised embedding did what it was made for - the readings through
28 px are clean (0.401, 0.611, 0.651 at the segment ends, steady `val_rec` and
`val_proto_acc`, a sheet with reconstructions) - and it did not change the collapse at 56 px,
as expected from the diagnosis (it happens in train mode, where no embedding blew up). The
verdict at the end of the 56 px stabilisation (about 16:48) by the rule: stop if D is
saturated in most records of the level and the few-shot is near chance. The wakeup moved to
17:00. No further run on the executor's own: what to change at 56 px is the author's decision.

**Check at 17:00 (2026-12-13): the end of the 56 px stabilisation; the fourth attempt
stopped.**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40500 | 56, stab | 8.50e-4 | 0.94 / 0.94 / 0.04 | 0.411 | 14.655 | 0.072 | 0.0426 | 0.042 / 0.036 | 0.24 | |
| 41500 | 56 | 8.17e-4 | 0.71 / 0.71 / 0.28 | 1.841 | 8.274 | 0.055 | 0.0401 | 0.045 / 0.035 | 0.31 | |
| 42000 | 56 | 8.00e-4 | 0.63 / 0.64 / 0.33 | 1.744 | 4.398 | 0.044 | 0.0399 | 0.045 / 0.036 | 0.22 | |
| 43000 | 56 | 7.67e-4 | 0.70 / 0.73 / 0.25 | 1.301 | 3.966 | 0.043 | 0.0402 | 0.030 / 0.029 | 0.22 | |
| 44000 | 56 | 7.33e-4 | 0.69 / 0.72 / 0.29 | 1.349 | 4.001 | 0.044 | 0.0401 | 0.036 / 0.033 | 0.22 | |
| 45000 | 56 | 7.00e-4 | 0.72 / 0.73 / 0.25 | 1.230 | 4.192 | 0.043 | 0.0391 | 0.035 / 0.030 | 0.29 | |
| 46000 | 56 | 6.67e-4 | 0.74 / 0.77 / 0.17 | 1.132 | 4.699 | 0.051 | 0.0406 | 0.046 / 0.045 | 0.22 | |
| 47000 | 56 | 6.33e-4 | 0.81 / 0.86 / 0.09 | 0.827 | 5.499 | 0.058 | 0.0402 | 0.057 / 0.054 | 0.22 | |
| 48000 (16:58:41) | 56 | 6.00e-4 | 0.81 / 0.86 / 0.13 | 0.831 | 5.323 | 0.059 | 0.0406 | 0.038 / 0.043 | 0.20 | **0.094** |

* **56 px stabilisation (16:07:09-16:58:43, 51.5 min; 0.201-0.205 s per step).**
  `train_l_rec` 0.0391-0.0426 at every record from the first to the last. D at 0.87-0.95 on
  both sides for the first 4 500 steps, then 0.63-0.87 with `L_D` 1.0-1.8, never in balance;
  on the reconstructions 0.04-0.33; `L_G` 3.8-14.7; the encoder's adversarial term 1.5-6.9,
  `L_E` 0.042-0.072; `val_rec` 0.030-0.057 (mixed 0.028-0.054); `val_proto_acc` 0.18-0.33;
  gradient norms E 0.008-0.027, G 21-42, D 30-89. Few-shot at the end: **0.094** (the second
  run 0.085 at the same point; the third attempt interrupted at about 44 800).
* **The sheet `samples/seg05-56-stab.png`:** the nine prior samples one image (standard
  deviation of the panels' means 0.0017, mean pairwise distance 0.0119, against 0.0161 and
  0.0387 in `seg03-28-stab.png`); the reconstructions on the targets' content area of mean
  0.147-0.191 against the targets' 0.132-0.195, with correlation 0.07-0.44 with them.
* **The reconstruction probe** (`reconstruction_probe.py`; 255 monitoring clips; the constant
  image 0.0201 at 28 px, 0.0230 at 56 px). `seg03-28-stab`: 0.0070 with batch statistics
  (follows the clip 1.02, correlation 0.84) and 0.0377 with the statistics of training - with
  unit embeddings the generator's running statistics, one set for prior samples of length 16
  and embeddings of length 1, fit neither path: hence `val_rec_mixed` 0.018-0.038 next to the
  per-path `val_rec` 0.0035 at that point. `seg04-56-fade`: 0.0307 / 0.0428 (correlation
  0.16 / 0.14). `seg05-56-stab`: 0.0431 / 0.0383 (0.21 / 0.21) - no better than black in
  either mode.
* **The stop (17:00:49).** By the rule of the run. D was above 0.9 on both sides in 10 of the
  24 records of the level (the first 4 500 steps) and at 0.63-0.87 afterwards - "saturated in
  most records" literally no - but the generator reconstructed its own training batches no
  better than black through the whole level, the prior samples were one image and the few-shot
  was 0.094: the signature the author stopped the third attempt for. The run was two minutes
  into the 112 px fade-in; no record beyond step 48 000. `runs/gan-full-l2-mnv4-lam0` stays
  as it is - interrupted: `.lock`, `last.pt`, checkpoints `seg01` to `seg05`, five sheets, 96
  records - resumable with its own configuration and not to be resumed on the executor's own.

**Verdict of the fourth attempt (2026-12-13 17:05).** Few-shot at the segment ends: 0.401
(12 000), 0.611 (18 000), 0.651 (30 000), 0.070 (36 000), 0.094 (48 000).

* *What the unit-sphere embedding did.* The readings through 28 px are clean for the first
  time: the few-shot at the segment ends 0.401 / 0.611 / 0.651, where the third attempt read
  0.008 / 0.595 / 0.266 by the same rule; `val_rec`, `val_proto_acc` and the cycle
  diagnostics steady; the sheet of the 28 px stabilisation shows reconstructions (0.46-0.81
  correlation with the targets on their content area) where the third attempt's was black. The
  best 28 px encoder of the campaign so far is `runs/gan-full-l2-mnv4-lam0/checkpoints/
  seg03-28-stab.pt` (step 30 000: 0.651, against 0.625 of the second run and 0.718 for the
  VAE baseline).
* *What it did not change: the collapse at 56 px, the fourth time in four attempts*, under
  every schedule tried - a constant 2e-4 (first attempt), a peak of 1e-3 with cosine decay to
  2e-4 (second), a warm-up from 6e-4 to 1e-3 with linear decay to 6e-4 (third and fourth) -
  with the cycle loss (first, second) and without it (third, fourth), with embeddings of
  typical length 2.9 (second), 18-70 (third) and 1 (fourth), at 128 and 256 dimensions. Always
  the same course: at the start of the 56 px fade-in D saturates (0.97-0.99) and `L_G` jumps
  to 12-32; the reconstruction of the generator's own batches is wrecked (ten to a hundred and
  forty times) and in the last two attempts never recovers; the prior samples collapse to one
  image; unseen clips reconstruct no better than black; the encoder's few-shot ends the level
  at 0.02-0.09. At 28 px all four were healthy (D 0.47-0.50, the reconstruction falling,
  few-shot 0.38-0.65 at the end of the level).
* *Ruled out as the cause, as far as four attempts go:* the learning-rate schedule, the cycle
  loss, the scale of the embedding, the latent dimension.
* *A hypothesis, not tested:* the transition itself. At alpha near 0 the generator's output is
  its 28 px image doubled by nearest interpolation, which the discriminator separates from the
  pooled real frames at once (0.97 within 500 steps); the saturated adversarial term drives
  every block of the generator, the old ones included, which cannot remove the 2x2 blocks -
  and what breaks is the reconstruction path (gradient norm of the generator 19-82 at the
  start of the fade-in against 0.3-1.3 in the stabilisation before it).
* *Options, none made (the author's):* (1) tame the transition - bilinear upsampling of the
  previous branch in the generator, the old blocks of the generator frozen for the first part
  of a fade-in, or the generator's gradient clipped as the encoder's is; (2) a bounded
  adversarial term (hinge or WGAN-GP loss instead of BCE) or a regularised discriminator (R1,
  spectral norm, minibatch stddev as in ProGAN); (3) a longer fade-in at 56 px; (4) before
  any full run, a short diagnostic from `seg03-28-stab.pt` of the L2 run: 2 000 steps of the
  28 -> 56 px fade-in under each variant, about 8 min each from the store, reading
  `train_l_rec`, D and the spread of the prior samples.

### 6.5.3 The resolution change: the author's decision and the transition lab (from 2026-12-13 19:30)

**The author's decision (2026-12-13 19:28) on the options of the verdict of 6.5.2:** tame the
transition - agreed; bound the adversarial term - agreed; a longer fade-in at 56 px - not.

**Done in `11f8877` (308 tests; code only, not pushed): four switches, all off by default.**

* `gan.gan_loss`: `bce` (default) or `hinge`. Under hinge ``L_D = relu(1 - D(x)) + relu(1 +
  D(G(z)))`` and the generator and the encoder pay ``-D(fake)``: the gradient towards the logit
  is one unit per frame under both losses, but with the hinge the discriminator has nothing to
  gain beyond one unit of margin, while under BCE it drives its logits (and with them the
  gradient it hands back) as far as it likes - 12-32 at the fade-ins of the four attempts. The
  accuracies keep being read off the sign of the logit.
* `gan.upsample_previous`: `nearest` (default) or `bilinear` doubling of the previous head's
  image in a fade-in (nearest makes 2x2 blocks that the discriminator separates from the pooled
  real frames at once).
* `gan.freeze_old_steps`: the generator's stem, blocks and heads of the previous levels stay
  frozen for the first that many steps of every fade-in
  (`Generator.previous_level_parameters`); the new block and its head train alone until then.
* `gan.grad_clip_g`: the norm the generator's gradient is clipped at (`train_grad_g` stays the
  norm before the clip).
* `scripts/run_gan.ps1`: `-GanLoss`, `-Upsample`, `-FreezeSteps`, `-ClipG`.

**The transition lab** (`scratch/gan-cycle/work/transition_lab.py`; reads the clip store,
writes under `scratch/gan-cycle/work/transition/`). A short diagnostic before any full run:

* *Base:* the L2 run's configuration (read from `runs/gan-full-l2-mnv4-lam0/config.yaml`)
  trained to the end of 28 px once - step 30 000, the state the transition starts from, with
  the optimisers' history, which matters at the spike (Adam's second moment is small after a
  quiet stabilisation). Launched 19:46:11 as a persistent background process; first record as
  the L2 run's (1.396, 1.235, 0.517, 0.0738, 0.47 / 0.44); expected to stop about 21:00.
* *Variants:* from that state, the first 3 000 steps (alpha to 0.5) of the 28 -> 56 px
  fade-in under `control`, `hinge`, `freeze` (the whole window), `bilinear`, `clip` (1.0),
  `all` (hinge, freeze 1 500, bilinear, clip 1.0); `hinge-freeze` and `hinge-bilinear` are
  defined as well. Every 500 steps: `train_l_rec`, the D accuracies, `L_D`, `val_rec`,
  `val_proto_acc` and the spread of the prior samples (the mean pairwise distance of 32
  samples of `G(z)`, in train mode and with statistics of prior batches); the few-shot at the
  end. About 12.5 min per variant from the store.
* *A caveat:* the training cache of a variant is the initial one, not the window the base held
  at step 30 000 (its composition is not restored); the control variant tells whether that
  matters - it should reproduce the collapse (in the L2 run: `train_l_rec` 0.069 -> 0.043 at
  alpha 0.25, D 0.97-0.99).
* What is read as healthy: the reconstruction of the training batches back towards its level
  of the end of 28 px (0.0036) instead of flat at 0.04; D off its saturation (below 0.9) and
  towards balance; the prior samples apart (mean pairwise distance of the order of the sheet's
  0.039, not 0.01); `val_rec` falling.

**The base stopped (2026-12-13 20:56:32) and the variants were launched (21:09).**

* Base: 19:46:11-20:56:32, 70 min. Few-shot at the segment ends 0.452 (12 000), 0.631
  (18 000), 0.632 (30 000) - the L2 run's course (0.401, 0.611, 0.651) within what two runs
  of one configuration differ. At step 30 000: `train_l_rec` 0.0032, D 0.499 / 0.497.
  `scratch/gan-cycle/work/transition/base/checkpoints/last.pt` (192 MB) holds step 30 000 with
  the three optimisers, every random generator and the monitor; the segment checkpoints and
  sheets of the three closed segments are beside it.
* Variants: one persistent background process from 21:09:27, `control`, `hinge`, `freeze`,
  `bilinear`, `clip`, `all` in turn, about 12.5 min each (data ready in 43 s from the store,
  then 0.24 s per step at 56 px); console log `scratch/gan-cycle/console/transition-variants.log`,
  per variant `scratch/gan-cycle/work/transition/lab-<name>/lab.jsonl` and `lab.json`.
* First record of the control (t 500, alpha 0.083): `train_l_rec` 0.0264, `L_D` 0.266,
  `L_G` 10.56, D 0.97 / 0.97 (on reconstructions 0.46), generator gradient norm 16.8, `val_rec`
  0.028 - the transient of the full runs at the same point (the L2 run: 0.069, 0.284, 12.8,
  0.97 / 0.97 / 0.45).
* Note on the spread of the prior samples as the lab prints it: the mean pairwise L1 distance
  summed over the 3 136 pixels of a 56 px frame (29.2 at that record, i.e. 0.0093 per pixel);
  the sheets' figures of section 6.5.2 (0.039 at 28 px, 0.012 collapsed) are per pixel.

**The six variants read (2026-12-13 22:38).** 3 000 steps each, the fade-in from alpha 0 to
0.5, about 14 min each. Reference: the base state at step 30 000 - `train_l_rec` 0.0032,
few-shot 0.632, D 0.499 / 0.497; read at 56 px before any step: `val_rec` 0.0051-0.0058,
`val_proto_acc` 0.98, prior spread 136-144.

| variant | `train_l_rec` at t 500 / 1 500 / 3 000 | D acc real / fake / on recon at 3 000 | prior spread: start -> t 500 -> 3 000 | `val_rec` at 3 000 | `val_proto_acc` at 3 000 | few-shot at the end |
| --- | --- | --- | --- | --- | --- | --- |
| control | 0.0264 / 0.0488 / 0.0418 | 0.92 / 0.92 / 0.06 | 144 -> 29 -> 13 | 0.032 | 0.24 | 0.104 |
| hinge | 0.2580 / 0.0669 / 0.0768 | 0.95 / 0.95 / 1.00 | 144 -> 26 -> 50 | 0.083 | 0.41 | 0.184 |
| **freeze** | 0.0057 / 0.0079 / 0.0077 | 0.99 / 0.99 / 0.99 | 144 -> 155 -> 192 | 0.008 | 0.92 | **0.612** |
| bilinear | 0.0391 / 0.0781 / 0.0395 | 0.95 / 0.95 / 0.05 | 144 -> 86 -> 11 | 0.045 | 0.22 | 0.139 |
| clip (1.0) | 0.0270 / 0.0607 / 0.0504 | 0.95 / 0.95 / 0.04 | 144 -> 49 -> 11 | 0.036 | 0.22 | 0.058 |
| all, released at t 1 500 | 0.0093 / 0.0122 / 0.0411 | 0.94 / 0.94 / 1.00 | 136 -> 144 -> 49 | 0.036 | 0.22 | 0.137 |

* **The control reproduces the collapse**: the prior samples are one image by step 500
  (spread 144 -> 29), `train_l_rec` flat at 0.04-0.056, D at 0.92-0.99, few-shot 0.104. The
  training cache of a variant being the initial one does not matter.
* **Freeze holds everything but D's balance.** `train_l_rec` 0.0057-0.0079 at every record
  (0.0032 at 28 px), `val_rec` 0.0055-0.0082, `val_proto_acc` 0.90-0.94, prior spread
  110-192, few-shot 0.612 against 0.632 before. D rejects every prior sample (0.98-1.00) and
  takes every reconstruction for real (0.97-1.00), `L_D` 0.06-0.30; the encoder's adversarial
  term 0.004-0.27: the encoder is driven by the reconstruction alone.
* **The hinge loss makes it worse.** `train_l_rec` 0.258 at t 500 and 0.064-0.091 afterwards.
  Its term ``-D(fake)`` ran to -62 for the generator and -76 for the encoder although D's
  hinge is flat beyond the margin: nothing holds D's logits on the samples the generator
  drifts into. Generator gradient norm 55-73 (the control's 17-93); D takes the
  reconstructions for real from alpha 0.17 on (0.83-1.00); few-shot 0.184.
* **Bilinear** softens the start (prior 86 and D on the reconstructions 0.75 at t 500, against
  29 and 0.46) and then goes as the control: 0.091 at t 2 000, prior 11, few-shot 0.139.
* **The clipped gradient** changes nothing (the norm before the clip 22-94): as the control,
  few-shot 0.058.
* **All four**: healthy while frozen (t 500-1 500: 0.0093, 0.0101, 0.0122; `val_rec`
  0.009-0.014; `val_proto_acc` 0.82-0.84; prior 144-163); released at t 1 500 with D at
  1.00 / 0.99: `train_l_rec` 0.0348, 0.0396, 0.0411; `val_rec` 0.036-0.037; `val_proto_acc`
  0.63, 0.22, 0.24; prior 125, 61, 49; the generator's gradient norm before the clip 227, 347,
  227, 166, 130; few-shot 0.137.

*Reading:* the old blocks of the generator are what breaks, and keeping them frozen is what
holds the reconstruction path; the hinge loss, the smooth doubling and the clipped gradient
do not prevent it, and the hinge loss enlarges the gradient. The other half of the matter is
the release: released while D is still saturated, the old blocks are wrecked within 500
steps. In the frozen window D stays saturated to alpha 0.5 (0.98-1.00): the new block alone
has not caught up by then.

*Done in `31df78f` (309 tests):* `gan.freeze_old_steps` counts from the start of the level,
so a value above `steps_fade` keeps the old blocks frozen into the stabilisation (before: a
fade-in only).

*Running from 22:42 (one persistent background process, console log
`scratch/gan-cycle/console/transition-freeze-release.log`):* two variants of 9 000 steps -
the whole fade-in and 3 000 steps of the stabilisation that follows, at the stabilisation's
learning rate - `freeze-fade` (6 000: released where the stabilisation begins) and
`freeze-level` (18 000: frozen through the level). About 39 min each. Read at about 00:10.

**The two long variants read (2026-12-14 00:10).** 9 000 steps each: the whole fade-in
(6 000) and 3 000 steps of the stabilisation at its learning rate; 22:43-23:21 and
23:22-23:59; identical records through the fade-in (one state, one seed). Reference: step
30 000 of the base - `train_l_rec` 0.0032, few-shot 0.632, D 0.499 / 0.497.

| t | phase, alpha | `train_l_rec` | D acc real / fake / on recon | `L_D` / `L_G` | `val_rec` | `val_proto_acc` | prior spread | g norm G |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | fade, 0.08 | 0.0065 | 0.98 / 0.98 / 0.95 | 0.23 / 16.9 | 0.0064 | 0.96 | 146 | 22 |
| 1 500 | fade, 0.25 | 0.0078 | 1.00 / 0.99 / 0.82 | 0.14 / 41.0 | 0.0065 | 0.90 | 171 | 82 |
| 3 000 | fade, 0.50 | 0.0094 | 0.98 / 0.99 / 0.71 | 0.22 / 37.9 | 0.0088 | 0.88 | 160 | 78 |
| 4 500 | fade, 0.75 | 0.0125 | 0.97 / 0.97 / 0.91 | 0.35 / 16.6 | 0.0138 | 0.75 | 202 | 59 |
| 6 000 | fade, 1.00 | 0.0093 | 0.87 / 0.87 / 0.95 | 0.87 / 6.1 | 0.0106 | 0.73 | 122 | 29 |
| | | | *freeze-fade: released at 6 000* | | | | | |
| 6 500 | stab | 0.0250 | 0.77 / 0.77 / 0.96 | 1.57 / 4.7 | 0.0269 | 0.73 | 112 | 19 |
| 7 500 | stab | 0.0239 | 0.62 / 0.63 / 1.00 | 2.05 / 2.7 | 0.0241 | 0.63 | 76 | 13 |
| 8 500 | stab | 0.0280 | 0.64 / 0.66 / 0.99 | 2.01 / 3.0 | 0.0228 | 0.47 | 56 | 13 |
| 9 000 | stab | 0.0287 | 0.65 / 0.68 / 1.00 | 1.88 / 3.0 | 0.0337 | 0.35 | 32 | 13 |
| | | | *freeze-level: frozen through the stabilisation* | | | | | |
| 6 500 | stab | 0.0085 | 0.87 / 0.88 / 0.97 | 0.76 / 4.5 | 0.0077 | 0.88 | 138 | 24 |
| 7 500 | stab | 0.0105 | 0.95 / 0.96 / 0.98 | 0.30 / 5.7 | 0.0140 | 0.90 | 93 | 26 |
| 8 500 | stab | 0.0091 | 0.87 / 0.88 / 0.99 | 0.69 / 4.5 | 0.0084 | 0.90 | 109 | 22 |
| 9 000 | stab | 0.0085 | 0.91 / 0.93 / 1.00 | 0.45 / 4.4 | 0.0067 | 0.86 | 137 | 18 |

Few-shot at the end: `freeze-fade` **0.224**, `freeze-level` **0.577** (0.632 before the
transition).

* **Through the fade-in (both)**: the new block alone carries it. `train_l_rec`
  0.0065-0.0125 at every record (0.0032 at 28 px); `val_rec` 0.0064-0.0163; `val_proto_acc`
  0.73-0.96; prior spread 122-202; D off its saturation slowly, 0.98-1.00 to alpha 0.75 and
  0.87 / 0.87 at alpha 1.00, with `L_G` 16.9-44.9 falling to 6.1; the generator's gradient
  norm 22-108 falling to 29. D takes the reconstructions for real (0.71-0.95).
* **Released where the stabilisation begins (`freeze-fade`): the reconstruction breaks
  again.** `train_l_rec` 0.0093 -> 0.0250 within 500 steps of the release and 0.024-0.029
  to the end; `val_rec` 0.0106 -> 0.023-0.034; prior spread 111 -> 32; `val_proto_acc`
  0.73 -> 0.35; few-shot 0.224. D reads as balanced (0.62-0.77) while it rejects every
  reconstruction (0.96-1.00 taken for real) and the generator degrades: balance of a poor
  pair, not health.
* **Frozen through the level (`freeze-level`): it holds.** `train_l_rec` 0.0085-0.0105;
  `val_rec` 0.0067-0.0143; `val_proto_acc` 0.80-0.90; prior spread 92-144; D 0.87-0.96;
  few-shot 0.577 - a little under the 0.632 before the level (the encoder's adversarial
  term is 0.01-0.35: it is trained by the reconstruction alone at this level).

*Reading:* the old blocks of the generator cannot be released while D is far from balance -
not at alpha 0.25 (0.012 -> 0.035 in 500 steps), not at alpha 1.00 (0.009 -> 0.025): they
carry the reconstruction path, and the adversarial term for the prior samples moves them as
soon as they are trainable. What holds is the generator growing greedily: at every level only
the new block and its head train, everything below stays as it was.

*What follows for a full run (the author's decision; nothing launched):*
`gan.freeze_old_steps = 18000` (= `steps_fade + steps_stab`: the whole level, at every level
above the first; at the next level `set_level` re-enables the blocks for an instant and the
freeze of that level binds them again, stem and head of 14 px included from 28 px on), with
the other three switches off - BCE, nearest, no clip - and otherwise the fourth attempt's
configuration (cycle loss off, unit-sphere embedding, warm-up from 6e-4 to 1e-3 and linear
decay to 6e-4, 6 000 / 12 000 steps, buffer, the clip store). Open points: (1) the freeze at
the 28 px level, where no full run needed it - running in the lab since 00:11 (`base-freeze`:
the base configuration with the freeze, stopped at step 21 000, read about 01:05; the
unfrozen base at the same points: `train_l_rec` 0.0061 at 18 000 and 0.0049 at 21 000, D
0.49 / 0.49, few-shot 0.631 at 18 000); if it costs there, a freeze from 56 px on needs one
more field; (2) the levels at 112 and 224 px are untested under it; (3) D stays near its
  saturation and the prior samples stay fake to it: the generator's adversarial training is
  weak in this regime and the encoder is carried by the reconstruction; (4) the cycle loss
  (lambda_cyc = 1) with the freeze is untested.

### 6.5.4 Fifth attempt: the generator's old blocks frozen through every level (stage 5 again, from 2026-12-14 00:16)

**The author's decision (2026-12-14 00:14) on the four open points of the lab:** the freeze at
all levels (including 28 px, where no full run needed it); 112 and 224 px not tested in the
lab (read as: no diagnostic of those levels; the run goes through them as every full run does
- said so to the author); the weak adversarial training accepted ("I assume it will be helpful
in the end"); the cycle loss at 0 and not tested. Asked what was being tested: the freeze at
28 px in the lab (`base-freeze`, launched 00:11) - by the decision no longer needed, stopped
at step 1 500 of its 14 px level.

Everything as in the fourth attempt except `gan.freeze_old_steps = 18000`: the cycle loss
off, the embedding on the unit sphere, the generator's rate rising from 6e-4 to 1e-3 over
every fade-in and falling linearly back to 6e-4 over every stabilisation, the discriminator
at 2e-4, BCE, nearest upsampling, no clipped gradient, 6 000 / 12 000 steps (84 000), `buffer`,
cache 10 240, `replace_rate` 0.075, `balance_grads` 1, the clip store, `latent_dim` 256.

*How 18 000 works with a 12 000-step level at 14 px:* the count restarts at every level and
the first level has nothing below it. The real logic applied to the real schedule
(`GanTrainer._freeze_generator_backbone` on the run's own configuration):

| level, px | steps | frozen in the generator, first to last step | trainable in the generator |
| --- | --- | --- | --- |
| 0, 14 | 1-12 000 | nothing below it (the unused blocks, as always) | stem, head 0 |
| 1, 28 | 12 001-30 000 | stem, head 0 | block 0, head 1 |
| 2, 56 | 30 001-48 000 | stem, block 0, heads 0-1 | block 1, head 2 |
| 3, 112 | 48 001-66 000 | stem, blocks 0-1, heads 0-2 | block 2, head 3 |
| 4, 224 | 66 001-84 000 | stem, blocks 0-2, heads 0-3 | block 3, head 4 |

A level above the first is 18 000 steps (6 000 + 12 000) and ``since < 18 000`` holds for
every one of them. The encoder and the discriminator train at every level as before; the
frozen blocks keep their BatchNorm normalisation by batch statistics in training (buffers are
not parameters).

Launch (00:16:15, a persistent background process; console log
`scratch/gan-cycle/console/full-freeze-mnv4-lam0.log`; `env.txt` records `31df78f+dirty`, the
difference being the uncommitted plan note):

```
uv run echocg train-gan --config configs/gan.yaml --name gan-full-freeze-mnv4-lam0 --device cuda --set backbone=mobilenetv4_conv_s --set gan.lambda_cycle=0 --set gan.sampling=buffer --set replace_rate=0.075 --set gan.steps_fade=6000 --set gan.steps_stab=12000 --set clip_store_dir=data/clip-store --set gan.lr_generator=0.0006 --set gan.lr_generator_peak=0.001 --set gan.lr_decay=linear --set gan.lr_warmup=6000 --set gan.balance_grads=1 --set gan.freeze_old_steps=18000
```

`config.yaml` of the run: `freeze_old_steps: 18000`, `gan_loss: bce`, `upsample_previous:
nearest`, `grad_clip_g: null`, `lambda_cycle: 0.0`, `l2_embed: true`, `latent_dim: 256`. Both
pools matched; the train cache was ready in 22 s from the store. First records: step 500
(00:17:48) `L_D` 1.396, `L_G` 1.231, `L_E` 0.515, `train_l_rec` 0.0726, D 0.48 / 0.43 - the
fourth attempt's start (1.396, 1.232, 0.512, 0.0751, 0.48 / 0.43); the 14 px level is the
same run as before.

What to read: the 28 px level is the first under the freeze (the unfrozen attempts: few-shot
0.61-0.65 at its end, `train_l_rec` 0.0032-0.0036); the 56 px level is the verdict (the lab,
frozen through the level: `train_l_rec` 0.0085-0.0105 and few-shot 0.577 after 3 000
stabilisation steps; every unfrozen attempt: 0.04 and 0.07-0.09). Stop only if the
reconstruction breaks as before (`train_l_rec` flat at the error of black) with the few-shot
near chance at the end of a level.

Checks by wakeup: 01:00 (the ends of 14 px and of the 28 px fade-in), 01:30 (the end of 28
px), 02:50 (the end of the 56 px level); 112 and 224 px from the step times measured then.

**Check at 01:00 (2026-12-14): alive at step 20 000 of the 28 px stabilisation; the freeze is
in force from the first step of the level; few-shot 0.396 at the end of 14 px and 0.486 at
the end of the 28 px fade-in - under the unfrozen attempts' 0.61-0.63 at that point.**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | g norm G | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2000 | 14, stab | 7.33e-4 | 0.48 / 0.48 / 1.00 | 1.396 | 1.177 | 0.474 | 0.0906 | 0.110 / 0.068 | 0.22 | 0.07 | |
| 6000 | 14 | 1.00e-3 | 0.49 / 0.48 / 0.99 | 1.389 | 1.306 | 0.587 | 0.0322 | 0.044 / 0.045 | 0.65 | 0.03 | |
| 12000 (00:39:00) | 14 | 6.00e-4 | 0.49 / 0.48 / 0.99 | 1.388 | 1.305 | 0.551 | 0.0243 | 0.019 / 0.055 | 0.61 | 0.03 | **0.396** |
| 12500 | 28, 0.08 | 6.33e-4 | 0.99 / 0.99 / 0.94 | 0.076 | 9.152 | 0.022 | 0.0107 | 0.008 / 0.051 | 0.49 | 0.10 | |
| 13500 | 28, 0.25 | 7.00e-4 | 1.00 / 1.00 / 1.00 | 0.000 | 15.216 | 0.008 | 0.0081 | 0.010 / 0.037 | 0.69 | 1.0 | |
| 15000 | 28, 0.50 | 8.00e-4 | 1.00 / 1.00 / 1.00 | 0.138 | 15.380 | 0.006 | 0.0063 | 0.007 / 0.021 | 0.75 | 3.6 | |
| 16000 | 28, 0.67 | 8.67e-4 | 0.99 / 0.99 / 1.00 | 0.077 | 16.303 | 0.006 | 0.0060 | 0.007 / 0.021 | 0.73 | 16.0 | |
| 16500 | 28, 0.75 | 9.00e-4 | 0.94 / 0.95 / 1.00 | 0.513 | 15.673 | 0.006 | 0.0064 | 0.014 / 0.022 | 0.39 | 22.4 | |
| 17500 | 28, 0.92 | 9.67e-4 | 0.85 / 0.82 / 1.00 | 0.879 | 5.260 | 0.008 | 0.0078 | 0.009 / 0.030 | 0.76 | 4.1 | |
| 18000 (00:54:55) | 28, 1.00 | 1.00e-3 | 0.68 / 0.68 / 0.99 | 1.461 | 2.222 | 0.012 | 0.0108 | 0.009 / 0.038 | 0.78 | 4.3 | **0.486** |
| 19000 | 28, stab | 9.67e-4 | 0.64 / 0.64 / 1.00 | 1.356 | 1.198 | 0.009 | 0.0077 | 0.007 / 0.038 | 0.75 | 2.6 | |
| 20000 (00:59:53) | 28 | 9.33e-4 | 0.65 / 0.63 / 1.00 | 1.340 | 1.132 | 0.008 | 0.0070 | 0.031 / 0.038 | 0.27 | 2.8 | |

* **14 px (00:16:37-00:39:01, 22 min 24 s; 0.095-0.100 s per step).** The level is not under
  the freeze and reads as in the fourth attempt: D 0.48-0.49 on both sides, `train_l_rec`
  0.091 -> 0.024, few-shot at the end **0.396** (0.401).
* **The freeze in force.** `00:39:01 generator blocks of the levels below 1 frozen for the
  first 18000 steps of the level` at the start of the fade-in, and again at the start of the
  stabilisation (00:54:57): only block 0 and head 1 train in the generator; its gradient norm
  is theirs (0.1-22 in the fade-in, 2.6-2.8 in the stabilisation against 0.3-1.3 of the whole
  generator before). The step time did not change (0.124-0.132 s).
* **28 px fade-in under the freeze (00:39:01-00:54:57, 16 min).** The same course as the
  56 px fade-in of the lab: D saturates at once (0.99-1.00; the warning at 00:43:53) and takes
  every reconstruction for real (0.94-1.00); `L_D` 0.000-0.14 while it wins outright, `L_G`
  9.2-16.3; `train_l_rec` 0.0107 -> 0.0060-0.0066 (alpha 0.42-0.67) -> 0.0077-0.0108 as D
  comes off (0.89 at 0.83, 0.85 / 0.82 at 0.92, 0.68 / 0.68 at 1.00); `val_rec` 0.006-0.021
  (mixed 0.021-0.051). Few-shot at the end: **0.486** - the unfrozen attempts 0.595-0.631 at
  the same point; `val_proto_acc` 0.20-0.78 from record to record.
* **28 px stabilisation to step 20 000 (0.119-0.122 s per step).** D at 0.62-0.65 on both
  sides, on the reconstructions 1.00; `L_D` 1.34-1.48, `L_G` 1.13-1.30; `train_l_rec` 0.0088
  -> 0.0070 (the unfrozen L2 run 0.0060 -> 0.0051 over the same steps); `val_rec`
  0.0072-0.0308; `val_proto_acc` 0.75-0.76 with 0.27 at step 20 000. Discriminator gradient
  norm 41-57.

*Reading so far:* the freeze holds the reconstruction path at 28 px as in the lab at 56 px,
and it costs the encoder there: 0.486 against 0.61-0.63 at the end of the fade-in, with a
reconstruction 40 % above the unfrozen runs'. What the stabilisation does with it is read at
its end (about 01:19).

The run continues; the wakeups stay (01:30, 02:50).

**Check at 01:30 (2026-12-14): alive at step 31 000 of the 56 px fade-in; the 28 px level
closed with few-shot 0.659 - the cost of its fade-in (0.486) recovered; the 56 px fade-in
started under the freeze with the reconstruction holding.**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | g norm G | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20500 | 28, stab | 9.17e-4 | 0.65 / 0.64 / 1.00 | 1.324 | 1.127 | 0.0069 | 0.0066 | 0.020 / 0.038 | 0.39 | 3.1 | |
| 21500 | 28 | 8.83e-4 | 0.64 / 0.63 / 1.00 | 1.338 | 1.113 | 0.0062 | 0.0060 | 0.006 / 0.038 | 0.86 | 2.9 | |
| 25000 | 28 | 7.67e-4 | 0.65 / 0.64 / 1.00 | 1.311 | 1.106 | 0.0047 | 0.0047 | 0.040 / 0.038 | 0.92 | 3.0 | |
| 28000 | 28 | 6.67e-4 | 0.67 / 0.66 / 1.00 | 1.265 | 1.108 | 0.0042 | 0.0042 | 0.043 / 0.038 | 0.88 | 2.8 | |
| 30000 (01:24:53) | 28 | 6.00e-4 | 0.68 / 0.66 / 1.00 | 1.243 | 1.115 | 0.0040 | 0.0039 | 0.007 / 0.038 | 0.90 | 2.9 | **0.659** |
| 30500 (01:26:59) | 56, 0.08 | 6.33e-4 | 0.99 / 0.99 / 1.00 | 0.079 | 11.260 | 0.0079 | 0.0075 | 0.009 / 0.042 | 0.92 | 13.1 | |
| 31000 (01:29:01) | 56, 0.17 | 6.67e-4 | 0.99 / 0.99 / 0.96 | 0.067 | 15.502 | 0.0093 | 0.0088 | 0.009 / 0.042 | 0.82 | 25.4 | |

* **28 px stabilisation under the freeze (00:54:57-01:24:54, 30 min; 0.119-0.123 s per
  step).** D at 0.64-0.68 on both sides at every record, on the reconstructions 1.00; `L_D`
  1.24-1.36, `L_G` 1.10-1.13; `train_l_rec` 0.0066 -> 0.0039 (the unfrozen L2 run 0.0036 at the
  same point); the encoder's adversarial term 0.000-0.001: the encoder is carried by the
  reconstruction. `val_rec` 0.0045-0.0517 from record to record (`val_rec_mixed` a constant
  0.0378), `val_proto_acc` 0.84-0.92 with 0.39 at steps 20 500-21 000. The generator's
  gradient norm 2.7-3.1 (block 0 and head 1), the discriminator's 33-41. Few-shot at the end:
  **0.659** - the unfrozen attempts 0.625-0.651. The 0.486 of the fade-in was recovered.
* **The sheet `samples/seg03-28-stab.png`:** nine different prior samples (standard deviation
  of the panels' means 0.0136, mean pairwise distance per pixel 0.0454 - the fourth attempt's
  0.0161 and 0.0387); the reconstructions on the targets' content area of mean 0.148-0.185
  against the targets' 0.121-0.167, with correlation 0.79-0.84 with them (the fourth attempt:
  0.46-0.81), 25-33 % of their intensity outside it (54-63 % there).
* **56 px fade-in from 01:24:54 (0.198-0.202 s per step), under the freeze:** `01:24:54
  generator blocks of the levels below 2 frozen for the first 18000 steps of the level`. D
  saturates as always (0.99 / 0.99) and takes the reconstructions for real (1.00, 0.96);
  `L_D` 0.07-0.08, `L_G` 11.3-15.5; **`train_l_rec` 0.0075 and 0.0088** - the unfrozen
  attempts at the same points: 0.069 and 0.047 (fourth), 0.055 and 0.085 (third); `val_rec`
  0.009, `val_proto_acc` 0.92 and 0.82; the generator's gradient norm 13-25 (block 1 and
  head 2). The course of the lab's frozen variants.

The run continues; the end of the 56 px level is expected about 02:25-02:35; the wakeup moved
to 02:35.

**Check at 02:35 (2026-12-14): the 56 px level closed at 02:36:27 with few-shot 0.612 - the
first run through that level; the run is in its 112 px fade-in. Unseen clips reconstruct
weakly there, and worse at the end of the stabilisation than at the end of the fade-in.**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | g norm G | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 31500 | 56, 0.25 | 7.00e-4 | 1.00 / 1.00 / 0.99 | 0.011 | 13.829 | 0.0097 | 0.0092 | 0.008 / 0.042 | 0.94 | 22.6 | |
| 33000 | 56, 0.50 | 8.00e-4 | 0.99 / 0.99 / 0.96 | 0.079 | 12.608 | 0.0099 | 0.0091 | 0.009 / 0.042 | 0.84 | 23.4 | |
| 34500 | 56, 0.75 | 9.00e-4 | 0.99 / 0.99 / 0.98 | 0.111 | 9.145 | 0.013 | 0.0117 | 0.016 / 0.042 | 0.88 | 15.9 | |
| 36000 (01:49:34) | 56, 1.00 | 1.00e-3 | 0.77 / 0.77 / 1.00 | 1.092 | 3.201 | 0.011 | 0.0105 | 0.012 / 0.042 | 0.84 | 9.1 | **0.576** |
| 37000 | 56, stab | 9.67e-4 | 0.73 / 0.73 / 1.00 | 1.156 | 1.865 | 0.0095 | 0.0092 | 0.020 / 0.042 | 0.82 | 7.3 | |
| 40000 | 56 | 8.67e-4 | 0.79 / 0.79 / 1.00 | 0.917 | 2.157 | 0.0080 | 0.0079 | 0.073 / 0.042 | 0.88 | 7.1 | |
| 43000 | 56 | 7.67e-4 | 0.84 / 0.84 / 1.00 | 0.718 | 2.487 | 0.0075 | 0.0075 | 0.035 / 0.042 | 0.86 | 7.4 | |
| 46000 | 56 | 6.67e-4 | 0.87 / 0.88 / 1.00 | 0.600 | 2.999 | 0.0072 | 0.0071 | 0.031 / 0.042 | 0.86 | 8.0 | |
| 48000 (02:36:26) | 56 | 6.00e-4 | 0.89 / 0.90 / 1.00 | 0.511 | 3.340 | 0.0069 | 0.0068 | 0.039 / 0.042 | 0.88 | 8.8 | **0.612** |

* **56 px fade-in under the freeze (01:24:54-01:49:36, 24.5 min; 0.195-0.199 s per step).**
  D saturated to alpha 0.83 (0.97-1.00; the warning at 01:32:28), 0.93 at 0.92, 0.77 / 0.77 at
  1.00, and takes every reconstruction for real (0.96-1.00); `L_D` 0.01-0.50, `L_G` 13.8 ->
  3.2; `train_l_rec` 0.0087-0.0136 at every record - the unfrozen attempts: 0.047-0.194;
  `val_rec` 0.008-0.016; `val_proto_acc` 0.69-0.94; the generator's gradient norm 9-28 (block
  1 and head 2). Few-shot at the end: **0.576** (0.659 before the level; the unfrozen attempts
  0.017, 0.070, 0.312).
* **56 px stabilisation under the freeze (01:49:36-02:36:27, 47 min; 0.186-0.190 s per
  step).** `train_l_rec` 0.0096 -> 0.0068, falling at almost every record - the unfrozen
  attempts: flat at 0.040. D off its saturation at first (0.69-0.76 to step 38 000) and back
  towards it (0.79-0.82, 0.84-0.86, 0.87-0.90 at the end), on the reconstructions 1.00
  throughout; `L_D` 1.31 -> 0.51, `L_G` 1.89 -> 3.34; the encoder's adversarial term 0.000:
  the encoder is trained by the reconstruction alone. `val_rec` 0.0074-0.0728, mostly
  0.02-0.038 - above the constant image's 0.023 - while `val_rec_mixed` is a constant 0.0416;
  `val_proto_acc` 0.78-0.92. Few-shot at the end: **0.612**.
* **The sheets.** `seg04-56-fade.png`: nine different prior samples (mean pairwise distance
  per pixel 0.0582), reconstructions of mean 0.088-0.121 against the targets' 0.132-0.195
  (darker than they should be) with correlation 0.64-0.71 with them. `seg05-56-stab.png`: the
  prior samples apart (0.0617, the widest so far), **the reconstructions black** - mean
  0.002-0.012, correlation -0.05-0.31.
* **The reconstruction probe on the monitoring clips** (`reconstruction_probe.py`; unseen
  clips; the constant image 0.0201 at 28 px, 0.0230 at 56 px). With batch statistics:
  `seg03-28-stab` (step 30 000) 0.0135, correlation 0.81; `seg04-56-fade` (36 000) 0.0132,
  correlation 0.72; `seg05-56-stab` (48 000) **0.0222**, correlation 0.56, intensity 0.028.
  With the statistics of training all three are black (0.0378, 0.0416, 0.0416): with unit
  embeddings the generator's running statistics fit neither path (`val_rec_mixed`), and that
  column says nothing. For comparison the fourth attempt's 28 px: 0.0070 with batch
  statistics, correlation 0.84.

*The verdict at 56 px.* The freeze carried a run through the level for the first time: the
training batches reconstruct (0.0068 against a flat 0.040 in four attempts), the few-shot is
0.612 against 0.07-0.09, the prior samples are apart. Two things are not as before 56 px:
(1) the reconstruction of unseen clips is weak at 56 px and got worse over the stabilisation
(0.0132 -> 0.0222 with batch statistics: no better than a constant image by the end, black
with the per-path statistics of the sheet), while that of the training batches improved: a
gap between cached and unseen clips; at 28 px the same probe read 0.0135 against the
unfrozen run's 0.0070; (2) D drifts back towards saturation with nothing opposing it: it
takes every reconstruction for real, so the encoder's adversarial term is zero and the
encoder is trained by the reconstruction alone - the regime the author accepted ("helpful
in the end").

By the rule of the run (the reconstruction holds, the few-shot far from chance) the run
continues into 112 px: the fade-in began at 02:36:27 with the freeze at level 3 in force
(`generator blocks of the levels below 3 frozen for the first 18000 steps of the level`).

**Check at 03:20 (2026-12-14): the 112 px fade-in closed at 03:20:02 with few-shot 0.578;
the run is in the 112 px stabilisation.**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | g norm G | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 48500 (02:40:15) | 112, 0.08 | 6.33e-4 | 0.99 / 1.00 / 0.92 | 0.051 | 13.552 | 0.0087 | 0.0084 | 0.026 / 0.039 | 0.84 | 60 | |
| 49500 | 112, 0.25 | 7.00e-4 | 1.00 / 1.00 / 0.97 | 0.007 | 11.800 | 0.010 | 0.0096 | 0.037 / 0.044 | 0.86 | 48 | |
| 51000 | 112, 0.50 | 8.00e-4 | 1.00 / 1.00 / 0.99 | 0.002 | 11.560 | 0.013 | 0.0119 | 0.013 / 0.044 | 0.71 | 59 | |
| 52500 | 112, 0.75 | 9.00e-4 | 0.98 / 0.98 / 0.97 | 0.316 | 9.002 | 0.016 | 0.0146 | 0.032 / 0.044 | 0.78 | 51 | |
| 54000 (03:19:59) | 112, 1.00 | 1.00e-3 | 0.98 / 0.98 / 0.94 | 0.195 | 8.960 | 0.014 | 0.0133 | 0.024 / 0.044 | 0.86 | 48 | **0.578** |

* **112 px fade-in under the freeze (02:36:27-03:20:02, 43.5 min; 0.348-0.371 s per step,
  wait 1-2 %).** D saturated at every record, 0.98-1.00 on both sides (the warning at
  02:49:14), and never off it; on the reconstructions 0.92-1.00. `L_D` 0.002-0.32, `L_G`
  7.9-15.9. `train_l_rec` 0.0084 -> 0.0133, rising slowly with alpha and bounded: the
  reconstruction of the training batches holds; `val_rec` 0.013-0.039, mostly 0.025-0.039
  (mixed 0.039-0.044); `val_proto_acc` 0.71-0.92; the generator's gradient norm 48-73 (block
  2 and head 3), the encoder's 0.008-0.017. Few-shot at the end: **0.578** (0.612 before the
  level).
* **The sheet `samples/seg06-112-fade.png`:** nine different prior samples (mean pairwise
  distance per pixel 0.0804, the widest of the campaign); the reconstructions darker than
  their targets (mean 0.024-0.146 against 0.140-0.218) with correlation 0.35-0.60 with them
  on the content area, 29-50 % of their intensity outside it.

The run continues; the 112 px stabilisation began at 03:20:02 (about 70 min); the wakeup of
04:35 stands.

**Check at 04:35-04:53 (2026-12-14): the 112 px level closed at 04:41:57 with few-shot 0.489;
the run is in its 224 px fade-in at 0.91 s per step. Few-shot at the ends of the levels so
far: 0.659 (28 px), 0.612 (56 px), 0.489 (112 px).**

| step (time) | level | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | g norm G | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 54500 | 112, stab | 9.83e-4 | 0.90 / 0.90 / 0.99 | 0.616 | 5.322 | 0.0102 | 0.0101 | 0.032 / 0.044 | 0.90 | 37 | |
| 56000 | 112 | 9.33e-4 | 0.96 / 0.96 / 1.00 | 0.222 | 5.647 | 0.0093 | 0.0093 | 0.034 / 0.044 | 0.88 | 37 | |
| 58000 | 112 | 8.67e-4 | 0.96 / 0.97 / 1.00 | 0.219 | 6.148 | 0.0086 | 0.0086 | 0.043 / 0.044 | 0.94 | 32 | |
| 60000 | 112 | 8.00e-4 | 0.98 / 0.98 / 1.00 | 0.130 | 7.239 | 0.0086 | 0.0085 | 0.042 / 0.044 | 0.84 | 27 | |
| 62500 | 112 | 7.17e-4 | 0.99 / 0.99 / 1.00 | 0.068 | 7.811 | 0.0082 | 0.0082 | 0.040 / 0.044 | 0.86 | 27 | |
| 66000 (04:41:56) | 112 | 6.00e-4 | 0.98 / 0.98 / 1.00 | 0.143 | 8.300 | 0.0080 | 0.0080 | 0.032 / 0.044 | 0.69 | 25 | **0.489** |
| 66500 (04:51:15) | 224, 0.08 | 6.33e-4 | 1.00 / 1.00 / 0.96 | 0.064 | 18.676 | 0.0089 | 0.0088 | 0.041 / | 0.88 | 188 | |

* **112 px stabilisation under the freeze (03:20:02-04:41:57, 82 min; 0.328-0.332 s per
  step).** `train_l_rec` 0.0101 -> 0.0080 at almost every record; D off its saturation only
  at the first record (0.90 / 0.90) and at 0.94-0.99 afterwards, on the reconstructions
  0.99-1.00; `L_D` 0.06-0.62, `L_G` 5.3 -> 8.9 (rising); the encoder's adversarial term
  0.000-0.02. `val_rec` 0.010-0.057, mostly 0.030-0.044 (`val_rec_mixed` a constant 0.0439);
  `val_proto_acc` 0.69-0.94; the generator's gradient norm 23-41, the encoder's 0.010-0.013.
  Few-shot at the end: **0.489** (0.578 at the end of the fade-in).
* **The sheet `samples/seg07-112-stab.png`:** nine different prior samples (mean pairwise
  distance per pixel 0.0570); the reconstructions very dark - mean 0.033-0.045 against the
  targets' 0.140-0.218, correlation 0.13-0.53 with them.
* **The reconstruction probe** on `seg07-112-stab` (255 monitoring clips; the constant image
  0.0248 at 112 px): 0.0151 with batch statistics (follows the clip 0.67, correlation 0.70,
  intensity 0.035); black with the statistics of training (0.0439). So with batch statistics
  the unseen clips reconstruct below the constant image at 112 px (0.0151 against 0.0248;
  56 px: 0.0222 against 0.0230; 28 px: 0.0135 against 0.0201), dark, and with the per-path
  statistics of the sheets nearly black.
* **224 px fade-in from 04:41:57 (0.906 s per step, wait 1 %):** the freeze at level 4 in
  force. First record (alpha 0.083): `train_l_rec` 0.0088, D 1.00 / 1.00 (on the
  reconstructions 0.96), `L_D` 0.064, `L_G` 18.7, `val_rec` 0.041, `val_proto_acc` 0.88, the
  generator's gradient norm 188 (block 3 and head 4). Expected: the fade-in to step 72 000
  about 06:12, the run to 84 000 about 09:12.

*Reading at 112 px.* The freeze holds the training path through a third level (0.0080 on the
training batches, the prior samples apart, nothing collapsed). The encoder's few-shot falls
from level to level - 0.659, 0.612, 0.489 - and the reconstruction of unseen clips stays weak
and dark: with the discriminator saturated and taking every reconstruction for real, the
encoder is trained by the reconstruction of the cached clips alone, and what it learns there
transfers less and less. The run continues to its end by the rule; the final few-shot is read
at 84 000.

**Check at 06:20 (2026-12-14): the 224 px fade-in closed at 06:10:00 with few-shot 0.572; the
run is in its last segment, the 224 px stabilisation (to 08:21).**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | g norm G | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 66500 (04:51:15) | 224, 0.08 | 6.33e-4 | 1.00 / 1.00 / 0.96 | 0.064 | 18.676 | 0.0089 | 0.0088 | 0.041 / 0.037 | 0.88 | 188 | |
| 67500 | 224, 0.25 | 7.00e-4 | 0.99 / 1.00 / 0.96 | 0.121 | 18.112 | 0.0122 | 0.0120 | 0.034 / 0.045 | 0.88 | 286 | |
| 69000 | 224, 0.50 | 8.00e-4 | 0.99 / 0.99 / 0.98 | 0.088 | 14.081 | 0.0106 | 0.0105 | 0.027 / 0.045 | 0.92 | 178 | |
| 70000 | 224, 0.67 | 8.67e-4 | 0.98 / 0.99 / 0.97 | 0.290 | 11.475 | 0.0134 | 0.0126 | 0.039 / 0.045 | 0.94 | 135 | |
| 71000 | 224, 0.83 | 9.33e-4 | 0.99 / 0.99 / 0.99 | 0.093 | 10.080 | 0.0126 | 0.0124 | 0.038 / 0.045 | 0.86 | 107 | |
| 72000 (06:09:57) | 224, 1.00 | 1.00e-3 | 0.99 / 0.99 / 1.00 | 0.066 | 9.788 | 0.0106 | 0.0105 | 0.037 / 0.045 | 0.88 | 99 | **0.572** |
| 72500 (06:16:44) | 224, stab | 9.83e-4 | 0.99 / 0.99 / 0.99 | 0.091 | 10.075 | 0.0108 | 0.0107 | 0.044 / 0.045 | 0.84 | 87 | |

* **224 px fade-in under the freeze (04:41:57-06:10:00, 88 min; 0.906 s per step in its first
  record, then 0.689-0.698; wait 1 %).** D saturated at every record, 0.98-1.00 on both
  sides, on the reconstructions 0.94-1.00; `L_D` 0.004-0.29, `L_G` 18.7-20.7 -> 9.8.
  `train_l_rec` 0.0088 -> 0.0120 -> 0.0105, bounded between 0.009 and 0.013: the
  reconstruction of the training batches holds at the full resolution; `val_rec`
  0.027-0.044 (mixed 0.037-0.045); `val_proto_acc` 0.86-0.94; the generator's gradient norm
  99-310 (block 3 and head 4), the encoder's 0.011-0.023. Few-shot at the end: **0.572**
  (0.489 at the end of 112 px).
* **The sheet `samples/seg08-224-fade.png`:** nine different prior samples (mean pairwise
  distance per pixel 0.0531); the reconstructions nearly black - mean 0.006-0.032 against
  the targets' 0.144-0.233, correlation 0.15-0.40 with them.
* **224 px stabilisation from 06:10:00 (0.653 s per step):** the freeze at level 4 in force
  again; first record `train_l_rec` 0.0107, D 0.99 / 0.99, `val_rec` 0.044. Expected to end
  about 08:21.

The run continues to its end; the last wakeup moved to 08:35.

**The run is complete (2026-12-14 08:51:59): 84 000 steps in 30 922 s (8 h 33 min), from
00:16:15; `COMPLETE` with `final_val_fewshot_acc` 0.4960. The first complete run of the
campaign.**

Few-shot and reconstruction at every segment end (the few-shot by rule A on unit embeddings,
reproduced by `fewshot_probe.py` for `final.pt` - 0.496 - and `seg03-28-stab` - 0.659):

| step | level, phase | `train_l_rec` | D acc real / fake / on recon | `val_rec` | `val_proto_acc` | few-shot |
| --- | --- | --- | --- | --- | --- | --- |
| 12 000 | 14, stab | 0.0243 | 0.49 / 0.48 / 0.99 | 0.019 | 0.61 | 0.396 |
| 18 000 | 28, fade | 0.0108 | 0.68 / 0.68 / 0.99 | 0.009 | 0.78 | 0.486 |
| 30 000 | 28, stab | 0.0039 | 0.68 / 0.66 / 1.00 | 0.007 | 0.90 | **0.659** |
| 36 000 | 56, fade | 0.0105 | 0.77 / 0.77 / 1.00 | 0.012 | 0.84 | 0.576 |
| 48 000 | 56, stab | 0.0068 | 0.89 / 0.90 / 1.00 | 0.039 | 0.88 | 0.612 |
| 54 000 | 112, fade | 0.0133 | 0.98 / 0.98 / 0.94 | 0.024 | 0.86 | 0.578 |
| 66 000 | 112, stab | 0.0080 | 0.98 / 0.98 / 1.00 | 0.032 | 0.69 | 0.489 |
| 72 000 | 224, fade | 0.0105 | 0.99 / 0.99 / 1.00 | 0.037 | 0.88 | 0.572 |
| 84 000 | 224, stab | 0.0100 | 1.00 / 1.00 / 0.99 | 0.042 | 0.67 | 0.496 |

* **What the run achieved.** Every level was crossed without a collapse: the training batches
  reconstruct at every level end (0.0039-0.0243; the four unfrozen attempts: flat at 0.040
  from 56 px on), the prior samples stayed apart at every fade-in, and the few-shot at the end
  of 56 px is 0.612 against 0.07-0.09 before. The best encoder of the run is that of step
  30 000, the end of 28 px (`checkpoints/seg03-28-stab.pt`: 0.659; the second attempt's best
  0.625 at the same point); the final encoder (`final.pt`, step 84 000) reads 0.496 - against
  0.718 for the VAE baseline of the same backbone. Within the two sets (`fewshot_probe.py` on
  `final.pt`): 0.506 on the support, 0.480 on the queries; no clip stands out by norm (the clip
  embeddings of length 0.96-0.998): the unit sphere did what it was made for.
* **What it did not achieve.** The reconstruction of unseen clips is weak from 56 px on
  (`reconstruction_probe.py`, batch statistics, the constant image in brackets): 0.0135 at the
  end of 28 px (0.0201), 0.0132 at the end of the 56 px fade-in and 0.0222 at the end of its
  stabilisation (0.0230), 0.0151 at the end of 112 px (0.0248), 0.0209 at the end of the 224
  px fade-in (0.0260), **0.0402 at the end of the run**: black, worse than a constant image,
  with intensity 0.005 and correlation 0.34. On the last sheets the reconstructions are black
  (`seg09-224-stab.png`: mean 0.001-0.018 against the targets' 0.144-0.233). The discriminator
  is balanced only at 14 px; from 56 px on it is saturated and takes every reconstruction for
  real, so the encoder's adversarial term is zero: the encoder is trained by the
  reconstruction of the 10 240 cached clips alone, and what it learns transfers less and less
  (0.659, 0.612, 0.489, 0.496 at the level ends).
* **The episode in the 224 px stabilisation (steps 77 000-80 500).** `train_l_rec` 0.0092 ->
  0.0168 (77 500) -> 0.0399 (78 000) -> 0.0234-0.0279 -> 0.0257 (80 500) -> 0.0100 by 83 500;
  the encoder's gradient norm 0.013 -> 0.131-0.317; its adversarial term 0.003 -> 0.326 and
  1.985 (78 500) - D rejected 14 % of the reconstructions there -; `L_G` 12.7 -> 20.6;
  `val_proto_acc` 0.82 -> 0.55 -> 0.37 (80 000) -> 0.67 at the end; `val_rec` 0.0453 through
  it. After it the prior samples are less apart (mean pairwise distance per pixel 0.0531 at
  the end of the fade-in, 0.0264 at the end of the run) and the unseen clips reconstruct black
  (0.0209 -> 0.0402).
* **Durations (step times).** 14 px 0.095-0.100 s; 28 px 0.12-0.13; 56 px 0.19-0.20; 112 px
  0.33-0.37; 224 px 0.65-0.90 - with the validation of the 255 monitoring clips at 224 px
  about 80 s per record. Levels: 14 px 00:16-00:39, 28 px 00:39-01:25, 56 px 01:25-02:36, 112
  px 02:36-04:42, 224 px 04:42-08:52.
* **Files.** `runs/gan-full-freeze-mnv4-lam0/`: `COMPLETE`, `config.yaml`, `env.txt`
  (`31df78f+dirty`: the uncommitted plan note), `metrics.jsonl` (168 records),
  `cache_hash.jsonl`, `train.log` (three window warnings of a saturated discriminator, at
  steps 13 850, 31 850 and 49 750; no error); `checkpoints/`: `seg01-14-stab` to
  `seg09-224-stab`, `final.pt`, `last.pt`; `samples/`: nine sheets.

*What stands at the end of stage 5.* The freeze made the progressive GAN trainable through
224 px, and the L2-normalised embedding made its readings clean; the encoder that comes out
is below the VAE baseline (0.496 at the end, 0.659 at its best, against 0.718), because from
56 px on nothing opposes the discriminator and the encoder learns from the reconstruction of
the cached clips alone while the generator loses the unseen ones. Not made, the author's:
stage 6 (the evaluation notebooks on this run: `vae_baseline_fewshot_tsne.ipynb`,
`vae_cameo_ood_fewshot_tsne.ipynb` and `gan_cycle_diagnostics.ipynb` in the `gan` family), a
decision on which encoder is the deliverable (`final.pt` or `seg03-28-stab.pt`), and what to
change against the saturation of the discriminator (R1, spectral norm or a minibatch stddev
layer were named in section 6.5.2 and not tried: the transition lab tested only the hinge
loss, which made the gradient larger). The power settings of section 5.4 are still in the
long-run mode; the commits `1c66dbe`, `eabbdf3`, `11f8877`, `31df78f` are not pushed.

### 6.5.5 Sixth attempt: more scenes per step, lower rates, longer levels (stage 5 again, from 2026-12-14 10:05)

**The author's reading of the fifth attempt (2026-12-14 09:43):** the learning rates are too
large and the levels have too few steps; and with the cycle loss gone there is no reason for
nine frames of one clip in a batch - fewer frames per clip make a batch more diverse. Three
questions of the executor (09:50) answered: 9 000 + 18 000 steps per level (1.5 times); two
frames from 72 clips; the full run launched directly with every change at once, no lab.

**Done in `9b93720` and `ee0da1b` (312 tests; code only, not pushed).**

* `gan.frames_per_clip` (9 by default): of a clip's nine cycle frames a training step takes
  that many, drawn at random per clip from a generator of its own (saved with the run's random
  state), and holds `gan.batch_clips` clips: 72 x 2 is 144 frames as before and 4.5 times the
  scenes. The cycle term is then ``None`` and its record null; the configuration allows fewer
  than nine frames only with `lambda_cycle = 0`. `gan.val_batch_clips` (16): the validation
  keeps sixteen clips of nine frames, so its readings are those of the earlier runs.
  `run_gan.ps1 -BatchClips` and `-Frames`.
* `replace_rate` 0.0167: the cache epoch is 142 steps instead of 640; the rate keeps the
  replacement at 1.2 clips per step (0.075 x 10 240 / 640 before).
* The monitoring line: its first version formatted the null cycle as a float and every step
  line of the first start (09:57) failed inside the logging handler - the run went on and the
  records were written, but `train.log` had no step lines. Stopped at about step 1 500,
  fixed (`ee0da1b`: the term is named "-"), relaunched with `--force` at 10:05:42.

**The run `gan-full-slow-mnv4-lam0`** (a persistent background process; console log
`scratch/gan-cycle/console/full-slow-mnv4-lam0.log`). Everything as in the fifth attempt
except:

| | fifth attempt | this run |
| --- | --- | --- |
| training step | 16 clips x 9 frames | **72 clips x 2 frames** |
| encoder rate | 1e-4 | **3e-5** |
| generator rate | 6e-4 -> 1e-3 -> 6e-4 | **3e-4 -> 5e-4 -> 3e-4** (warm-up 9 000) |
| discriminator rate | 2e-4 | **1e-4** |
| steps per level | 6 000 + 12 000 | **9 000 + 18 000** (126 000 in all; the first level 18 000) |
| `gan.freeze_old_steps` | 18 000 | **27 000** (still the whole level) |
| `replace_rate` | 0.075 | **0.0167** (1.2 clips per step) |

Unchanged: the cycle loss off, the embedding on the unit sphere, `latent_dim` 256, `buffer`,
cache 10 240, `balance_grads` 1, BCE, nearest upsampling, no clipped gradient, the clip store.

```
uv run echocg train-gan --config configs/gan.yaml --name gan-full-slow-mnv4-lam0 --device cuda --force --set backbone=mobilenetv4_conv_s --set gan.lambda_cycle=0 --set gan.sampling=buffer --set gan.batch_clips=72 --set gan.frames_per_clip=2 --set replace_rate=0.0167 --set gan.steps_fade=9000 --set gan.steps_stab=18000 --set clip_store_dir=data/clip-store --set lr=3e-5 --set gan.lr_generator=0.0003 --set gan.lr_generator_peak=0.0005 --set gan.lr_decay=linear --set gan.lr_warmup=9000 --set gan.lr_discriminator=1e-4 --set gan.balance_grads=1 --set gan.freeze_old_steps=27000
```

(`--force` for the interrupted first start of the same name.) `env.txt` records
`ee0da1b+dirty` (the uncommitted plan note). Both pools matched; the train cache ready in 29 s
from the store (10 495 hits, 0 misses); 126 000 steps in 9 segments.

First records at 14 px:

| step (time) | `lr_g` | `L_D` | `L_G` | `L_E` | `train_l_rec` | D acc real / fake / on recon | g norm E / G / D | `val_rec` | `val_proto_acc` | s per step | wait |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 500 (10:06:46) | 3.11e-4 | 1.389 | 1.294 | 0.579 | 0.0537 | 0.53 / 0.44 / 0.98 | 0.54 / 0.19 / 0.59 | 0.091 | 0.49 | 0.080 | 23 % |
| 1000 (10:07:32) | 3.22e-4 | 1.392 | 1.249 | 0.536 | 0.0540 | 0.47 / 0.46 / 1.00 | 0.43 / 0.11 / 0.50 | 0.149 | 0.65 | 0.061 | 29 % |
| 1500 (10:08:16) | 3.33e-4 | 1.392 | 1.254 | 0.550 | 0.0613 | 0.46 / 0.46 / 1.00 | 0.39 / 0.08 / 0.43 | 0.148 | 0.49 | 0.061 | 28 % |

`lr_d` 1e-4 and `lr_e` 3e-5 constant; `train_cycle` null, `train_scale_cycle` 1.0,
`train_scale_adv_e` 0.96-0.97. Against the fifth attempt's first records: the reconstruction
of the training batches 0.054 against 0.073-0.091 at the same steps; the encoder's gradient
norm 0.39-0.54 against 0.05-0.20 (the clip at 1.0 not reached); the step 0.061 s against
0.095-0.100 - not explained: the same 144 frames per step.

What to read: the same quantities as in section 6.5.4, against the fifth attempt's numbers at
the same points - few-shot at the segment ends 0.396, 0.486, 0.659, 0.576, 0.612, 0.578,
0.489, 0.572, 0.496; the training batches' reconstruction at the level ends 0.0243, 0.0039,
0.0068, 0.0080, 0.0100; the discriminator's accuracy there 0.49, 0.68, 0.89, 0.98, 1.00; the
reconstruction of unseen clips (the probe with batch statistics) 0.0135 (28 px), 0.0222 (56),
0.0151 (112), 0.0402 (224). Stop only if training is broken.

Forecast (the step times of the fifth attempt, to be corrected): 14 px to 10:30, 28 px to
11:25, 56 px to 12:55, 112 px to 15:25, 224 px to 21:15. Wakeups at 10:50, 11:35, 13:00,
15:30; the rest from the step times measured then.

**Check at 10:55 (2026-12-14): alive at step 27 200, in the 28 px stabilisation; few-shot
0.441 at the end of 14 px (the fifth attempt 0.396) and 0.592 at the end of the 28 px fade-in
(0.486).**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | g norm E / G / D | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3000 | 14, stab | 3.67e-4 | 0.47 / 0.47 / 1.00 | 1.391 | 1.234 | 0.527 | 0.0598 | 0.079 / 0.077 | 0.67 | 0.20 / 0.06 / 0.41 | |
| 9000 | 14 | 5.00e-4 | 0.46 / 0.48 / 1.00 | 1.388 | 1.287 | 0.590 | 0.0354 | 0.038 / 0.062 | 0.67 | 0.07 / 0.02 / 0.23 | |
| 15000 | 14 | 3.67e-4 | 0.48 / 0.49 / 1.00 | 1.387 | 1.340 | 0.631 | 0.0170 | 0.009 / 0.056 | 0.76 | 0.05 / 0.02 / 0.15 | |
| 18000 (10:33:04) | 14 | 3.00e-4 | 0.50 / 0.49 / 0.99 | 1.387 | 1.331 | 0.619 | 0.0152 | 0.018 / 0.053 | 0.73 | 0.04 / 0.02 / 0.13 | **0.441** |
| 18500 | 28, 0.06 | 3.11e-4 | 0.99 / 0.98 / 1.00 | 0.151 | 6.287 | 0.041 | 0.0141 | 0.006 / 0.066 | 0.55 | 0.07 / 0.3 / 0.19 | |
| 20000 | 28, 0.22 | 3.44e-4 | 1.00 / 1.00 / 1.00 | 0.059 | 15.550 | 0.009 | 0.0086 | 0.009 / 0.056 | 0.61 | 0.04 / 6.5 / 2.0 | |
| 22500 | 28, 0.50 | 4.00e-4 | 0.94 / 0.94 / 1.00 | 0.321 | 6.645 | 0.005 | 0.0049 | 0.005 / 0.023 | 0.63 | 0.02 / 13 / 104 | |
| 23500 | 28, 0.61 | 4.22e-4 | 0.75 / 0.75 / 1.00 | 1.113 | 3.175 | 0.006 | 0.0055 | 0.006 / 0.019 | 0.67 | 0.01 / 9 / 132 | |
| 27000 (10:54:32) | 28, 1.00 | 5.00e-4 | 0.71 / 0.70 / 1.00 | 1.156 | 1.424 | 0.006 | 0.0056 | 0.006 / 0.038 | 0.76 | 0.03 / 10 / 88 | **0.592** |

* **14 px (10:05:47-10:33:05, 27 min 18 s; 0.062-0.065 s per step, wait 25-28 %).** D at
  0.46-0.50 on both sides at every record, on the reconstructions 0.99-1.00; `lr_g` on its
  triangle from 3.11e-4 to 5.00e-4 at 9 000 and back to 3.00e-4; `train_l_rec` 0.060 -> 0.035
  -> 0.017 -> 0.0152 (the fifth attempt: 0.0243 at its end of 12 000); `val_rec` 0.018 at the
  end; the encoder's adversarial term 0.48-0.63, its gradient norm 0.04-0.20; the generator's
  gradient norm 0.016-0.06 at this rate. Few-shot at the end: **0.441** (0.396). The sheet
  `samples/seg01-14-stab.png`: nine different prior samples (mean pairwise distance per pixel
  0.0355); the reconstructions bright and noisy over the whole frame (mean 0.11-0.13, spread
  0.27-0.29 against the targets' 0.04-0.05 and 0.07-0.09; correlation 0.13-0.28) - the margins
  outside the sector, which the masked loss leaves free, are read in these figures.
* **28 px fade-in under the freeze (10:33:05-10:54:34, 21.5 min; 0.101-0.113 s per step,
  wait 15-17 %).** `10:33:05 generator blocks of the levels below 1 frozen for the first 27000
  steps of the level`. D saturates at once (0.99-1.00; the warning at 10:37:29) to alpha 0.5,
  then comes off: 0.94 at 0.50, 0.82 at 0.56, 0.75 at 0.61, 0.72-0.83 to 1.00 (the fifth
  attempt, D at 2e-4: 0.85 at 0.75 and 0.68 at 1.00); on the reconstructions 0.99-1.00.
  `L_D` 0.000-0.15 -> 1.16, `L_G` 15.6 -> 1.4. `train_l_rec` 0.0141 -> 0.0049-0.0086, 0.0056
  at the end (the fifth attempt: 0.0108); `val_rec` 0.0046-0.0094 (0.009); `val_proto_acc`
  0.55-0.76; the encoder's adversarial term 0.000-0.08; the generator's gradient norm 1.6-29,
  the discriminator's 0.00-211 (it climbs as D comes off its saturation). Few-shot at the end:
  **0.592** (0.486 in the fifth attempt, 0.611 in the unfrozen L2 run).

The run continues: the 28 px stabilisation began at 10:54:34; the wakeups stay (11:35, 13:00,
15:30).

**Check at 11:35 (2026-12-14): the 28 px level closed at 11:34:22 with few-shot 0.661 - the
fifth attempt's 0.659 at the same point - and the steadiest readings of the campaign; the 56
px fade-in runs from 11:34:22 under the freeze.**

| step (time) | level | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | g norm E / G / D | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 27500 | 28, stab | 4.95e-4 | 0.73 / 0.71 / 1.00 | 1.119 | 1.323 | 0.0052 | 0.0051 | 0.0047 / 0.038 | 0.78 | 0.02 / 9.5 / 72 | |
| 30000 | 28 | 4.67e-4 | 0.75 / 0.73 / 1.00 | 1.051 | 1.220 | 0.0043 | 0.0042 | 0.0044 / 0.038 | 0.88 | 0.02 / 7.4 / 45 | |
| 36000 | 28 | 4.00e-4 | 0.75 / 0.74 / 1.00 | 1.046 | 1.191 | 0.0037 | 0.0036 | 0.0040 / 0.038 | 0.94 | 0.02 / 6.4 / 37 | |
| 40500 | 28 | 3.50e-4 | 0.76 / 0.75 / 1.00 | 1.025 | 1.203 | 0.0032 | 0.0032 | 0.0059 / 0.038 | 0.94 | 0.02 / 7.0 / 36 | |
| 45000 (11:34:21) | 28 | 3.00e-4 | 0.77 / 0.76 / 1.00 | 1.001 | 1.234 | 0.0029 | 0.0029 | 0.0038 / 0.038 | 0.94 | 0.01 / 6.8 / 35 | **0.661** |

* **28 px stabilisation under the freeze (10:54:34-11:34:22, 40 min; 0.094-0.097 s per step,
  wait 16-19 %).** D at 0.73-0.78 on both sides at every record, on the reconstructions 1.00;
  `L_D` 1.00-1.12, `L_G` 1.19-1.32. `train_l_rec` 0.0051 -> 0.0029, falling at almost every
  record (the fifth attempt: 0.0039 at its end of 28 px); `val_rec` 0.0031-0.0084 and
  `val_proto_acc` 0.90-0.96 from step 31 000 on - steady, where the fifth attempt's jumped
  (0.0045-0.0517 and 0.27-0.96); the encoder's adversarial term 0.000; the encoder's gradient
  norm 0.014-0.025, the generator's 6.4-9.5, the discriminator's 34-72. Few-shot at the end:
  **0.661** (0.659 in the fifth attempt, 0.718 for the VAE baseline).
* **The sheet `samples/seg03-28-stab.png`:** nine different prior samples (mean pairwise
  distance per pixel 0.0339); the reconstructions on the targets' content area of mean
  0.099-0.138 against the targets' 0.121-0.167, with correlation 0.84-0.88 with them (the
  fifth attempt: 0.79-0.84), 22-33 % of their intensity outside it.
* **56 px fade-in from 11:34:22:** `generator blocks of the levels below 2 frozen for the first
  27000 steps of the level`. Expected: the fade-in to step 54 000 about 12:05, the level to 63
  000 about 13:02.

The run continues; the wakeups moved to 13:20 (the end of the 56 px level) and 16:05 (the end
of 112 px).

**Check at 13:20 (2026-12-14): the 56 px level closed at 13:13:35 with few-shot 0.596 (0.649
at the end of its fade-in), and for the first time the unseen clips reconstruct there:
`val_rec` 0.005-0.008 at every record of the stabilisation and the probe 0.0064 against 0.0230
for a constant image. The run is in its 112 px fade-in since 13:13:35.**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | g norm E / G / D | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 46000 | 56, 0.11 | 3.22e-4 | 0.99 / 0.99 / 0.99 | 0.117 | 13.884 | 0.0060 | 0.0060 | 0.0070 / 0.041 | 0.92 | 0.01 / 41 / 9 | |
| 48000 | 56, 0.33 | 3.67e-4 | 1.00 / 1.00 / 0.99 | 0.007 | 12.326 | 0.0096 | 0.0092 | 0.0102 / 0.041 | 0.86 | 0.01 / 43 / 3 | |
| 52000 | 56, 0.78 | 4.56e-4 | 0.99 / 0.99 / 0.99 | 0.177 | 6.575 | 0.0081 | 0.0075 | 0.0117 / 0.040 | 0.88 | 0.02 / 22 / 23 | |
| 54000 (12:08:37) | 56, 1.00 | 5.00e-4 | 0.79 / 0.80 / 1.00 | 0.906 | 2.599 | 0.0064 | 0.0063 | 0.0070 / 0.042 | 0.90 | 0.02 / 15 / 182 | **0.649** |
| 56000 | 56, stab | 4.78e-4 | 0.80 / 0.81 / 1.00 | 0.850 | 2.010 | 0.0058 | 0.0058 | 0.0069 / 0.042 | 0.90 | 0.02 / 13 / 87 | |
| 60000 | 56 | 4.33e-4 | 0.88 / 0.90 / 1.00 | 0.579 | 2.679 | 0.0057 | 0.0056 | 0.0078 / 0.042 | 0.90 | 0.02 / 14 / 38 | |
| 66000 | 56 | 3.67e-4 | 0.93 / 0.94 / 1.00 | 0.376 | 3.609 | 0.0054 | 0.0053 | 0.0068 / 0.042 | 0.90 | 0.02 / 15 / 24 | |
| 72000 (13:13:34) | 56 | 3.00e-4 | 0.95 / 0.96 / 1.00 | 0.268 | 4.113 | 0.0052 | 0.0051 | 0.0056 / 0.042 | 0.90 | 0.02 / 16 / 18 | **0.596** |

* **56 px fade-in under the freeze (11:34:22-12:08:38, 34 min; 0.171-0.173 s per step, wait
  9-10 %).** D saturated to alpha 0.78 (0.96 at 0.89) and 0.79 / 0.80 at 1.00, on the
  reconstructions 0.98-1.00; `L_D` 0.003-0.18 then 0.91, `L_G` 13.9 -> 2.6; `train_l_rec`
  0.0060-0.0105, 0.0063 at the end (the fifth attempt: 0.0105); `val_rec` 0.0070-0.0127 at
  every record; `val_proto_acc` 0.84-0.92; the generator's gradient norm 15-43. Few-shot at
  the end: **0.649** (the fifth attempt: 0.576).
* **56 px stabilisation under the freeze (12:08:38-13:13:35, 65 min; 0.162-0.164 s per
  step).** D from 0.78 / 0.79 towards its saturation again, 0.88 / 0.90 at step 60 000 and 0.95
  / 0.96 at the end, on the reconstructions 1.00; `L_D` 0.92 -> 0.27, `L_G` 1.9 -> 4.1;
  `train_l_rec` 0.0061 -> 0.0051 (the fifth attempt: 0.0096 -> 0.0068); **`val_rec`
  0.0050-0.0078 at every record** (the fifth attempt: 0.0074-0.0728, mostly 0.02-0.038, above
  the 0.023 of a constant image); `val_proto_acc` 0.88-0.92; the encoder's adversarial term
  0.000-0.001; the encoder's gradient norm 0.015-0.022, the generator's 13-15, the
  discriminator's 111 -> 18. Few-shot at the end: **0.596** (the fifth attempt: 0.612).
* **The sheets.** `seg04-56-fade.png`: nine different prior samples (mean pairwise distance
  per pixel 0.0402); the reconstructions on the targets' content area of mean 0.096-0.155
  against the targets' 0.132-0.195, with correlation 0.78-0.85 with them (the fifth attempt:
  0.64-0.71), 19-28 % of their intensity outside it. `seg05-56-stab.png`: prior 0.0387; the
  reconstructions of mean 0.106-0.153 with correlation 0.79-0.85 - the fifth attempt's sheet at
  this point was black.
* **The reconstruction probe** (255 monitoring clips, batch statistics; the constant image
  0.0201 at 28 px, 0.0230 at 56 px): `seg03-28-stab` (step 45 000) **0.0048**, follows the
  clip 0.89, correlation 0.91 (the fifth attempt's end of 28 px: 0.0135, 0.81);
  `seg05-56-stab` (step 72 000) **0.0064**, 0.83, 0.89 (the fifth attempt's end of 56 px:
  0.0222, 0.56). With the statistics of training both are black (0.0378, 0.0416), as with every
  run on unit embeddings.
* **112 px fade-in from 13:13:35:** `generator blocks of the levels below 3 frozen for the
  first 27000 steps of the level`; first record (step 72 500, alpha 0.06): `train_l_rec`
  0.0068, D 0.995 / 0.997; the window warning at 13:18:28. Expected: the fade-in to step 81 000
  about 14:00, the level to 99 000 about 15:30, 224 px from there.

*Reading at 56 px.* The three changes together did what they were made for where the fifth
attempt failed: the reconstruction path generalises (the unseen clips reconstruct with an
error 3.5 times lower than there), the validation readings are steady, and the few-shot at the
end of the level is the same (0.596 against 0.612) after a better fade-in (0.649 against
0.576). What did not change: the discriminator saturates at the start of the fade-in and
drifts back towards saturation through the stabilisation (0.95 / 0.96 at the end, against
0.89 / 0.90 in the fifth attempt), taking every reconstruction for real, and the encoder's
adversarial term stays at zero: the encoder is still trained by the reconstruction alone.
Which of the three changes did what, the run cannot say: they were launched together.

The run continues; the wakeup of 16:05 stands (the end of 112 px and the first records of
224 px).

**Check at 16:05-16:20 (2026-12-14): the 112 px level closed at 16:13:57 with few-shot 0.563
(0.555 at the end of its fade-in; the fifth attempt 0.489 and 0.578); the unseen clips kept
reconstructing there; the run is in its last level, 224 px, since 16:13:57.**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | g norm E / G / D | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 74000 | 112, 0.22 | 3.44e-4 | 0.99 / 0.99 / 0.98 | 0.168 | 10.470 | 0.0088 | 0.0084 | 0.0090 / 0.040 | 0.86 | 0.02 / 95 / 16 | |
| 78000 | 112, 0.67 | 4.33e-4 | 0.99 / 0.99 / 0.99 | 0.131 | 8.378 | 0.0132 | 0.0129 | 0.0128 / 0.043 | 0.86 | 0.04 / 70 / 24 | |
| 81000 (14:16:04) | 112, 1.00 | 5.00e-4 | 0.92 / 0.94 / 0.97 | 0.550 | 6.565 | 0.0150 | 0.0134 | 0.0108 / 0.044 | 0.88 | 0.06 / 46 / 76 | **0.555** |
| 84000 | 112, stab | 4.67e-4 | 0.93 / 0.94 / 1.00 | 0.395 | 4.827 | 0.0085 | 0.0084 | 0.0082 / 0.044 | 0.86 | 0.02 / 36 / 55 | |
| 90000 | 112 | 4.00e-4 | 0.98 / 0.99 / 1.00 | 0.125 | 6.031 | 0.0082 | 0.0082 | 0.0080 / 0.044 | 0.86 | 0.02 / 38 / 11 | |
| 96000 | 112 | 3.33e-4 | 0.98 / 0.98 / 1.00 | 0.163 | 6.694 | 0.0081 | 0.0080 | 0.0075 / 0.044 | 0.88 | 0.02 / 28 / 12 | |
| 99000 (16:13:55) | 112 | 3.00e-4 | 0.99 / 0.99 / 0.99 | 0.137 | 12.910 | 0.0089 | 0.0087 | 0.0157 / 0.044 | 0.90 | 0.03 / 54 / 6 | **0.563** |

* **112 px fade-in under the freeze (13:13:35-14:16:06, 62 min; 0.323-0.325 s per step, wait
  5-6 %).** D saturated to alpha 0.89 (0.99-1.00; the warning at 13:18:28) and 0.92 / 0.94 at
  1.00, on the reconstructions 0.97-1.00; `L_D` 0.003-0.17 then 0.55, `L_G` 10.5-15.0 -> 6.6;
  `train_l_rec` 0.0068 -> 0.0134 (the fifth attempt: 0.0133); `val_rec` 0.0090-0.0128 (the
  fifth attempt: 0.013-0.039); `val_proto_acc` 0.80-0.88; the generator's gradient norm 46-95.
  Few-shot at the end: **0.555** (the fifth attempt: 0.578).
* **112 px stabilisation under the freeze (14:16:06-16:13:57, 118 min; 0.302-0.304 s per
  step).** D 0.87 / 0.91 at first, then 0.93-1.00 from step 86 000 on, on the reconstructions
  1.00; `L_D` 0.58 -> 0.01-0.16, `L_G` 3.1 -> 6-9 -> 11-14 towards the end; `train_l_rec`
  0.0087 -> 0.0078-0.0090 (the fifth attempt: 0.0101 -> 0.0080); **`val_rec` 0.0075-0.0087 at
  every record to step 95 000** (the fifth attempt: 0.010-0.057, mostly 0.030-0.044),
  0.0157 at the last record; `val_proto_acc` 0.86-0.90; the encoder's adversarial term
  0.000-0.017. An episode at steps 96 500-98 500: `train_l_rec` 0.0089 -> 0.0172 (97 000) ->
  0.0122 -> 0.0090 -> 0.0088, `L_G` to 14.9, the generator's gradient norm to 63, the
  encoder's to 0.071 - over within 2 000 steps. Few-shot at the end: **0.563** (the fifth
  attempt: 0.489).
* **The sheets.** `seg06-112-fade.png`: nine different prior samples (mean pairwise distance
  per pixel 0.0407); the reconstructions on the targets' content area of mean 0.090-0.151
  against the targets' 0.140-0.218, correlation 0.66-0.73 with them (the fifth attempt:
  0.35-0.60). `seg07-112-stab.png`: prior 0.0525; the reconstructions of mean 0.142-0.147,
  correlation 0.42-0.66 - darker and less faithful than at 56 px (0.79-0.85), but
  reconstructions (the fifth attempt's: 0.13-0.53 with mean 0.03-0.045).
* **The reconstruction probe** on `seg07-112-stab` (the constant image 0.0248): 0.0148 with
  batch statistics, follows the clip 0.60, correlation 0.68 (the fifth attempt: 0.0151, 0.67,
  0.70) - the same as there at this level, where `val_rec` and the sheets differ so much.
* **224 px from 16:13:57:** `generator blocks of the levels below 4 frozen for the first 27000
  steps of the level`; no record by 16:21 (the first 500 steps took longer than 7.5 min).
  Expected: the fade-in to step 108 000 about 18:30, the run to 126 000 about 23:00.

Segment ends of this run so far, few-shot: 0.441 (14 px), 0.592, 0.661 (28 px), 0.649, 0.596
(56 px), 0.555, 0.563 (112 px); the fifth attempt: 0.396, 0.486, 0.659, 0.576, 0.612, 0.578,
0.489.

The run continues; wakeups at 18:45 (the end of the 224 px fade-in) and 23:20 (the end of the
run).

**Check at 18:45 (2026-12-14): the 224 px fade-in closed at 18:21:47 with few-shot 0.494 (the
fifth attempt 0.572; 0.563 at the end of 112 px here); the unseen clips reconstruct at 224 px;
the last segment, the 224 px stabilisation, runs from 18:21:47 to about 22:30.**

| step (time) | level, alpha | `lr_g` | D acc real / fake / on recon | `L_D` | `L_G` | `L_E` | `train_l_rec` | `val_rec` / mixed | `val_proto_acc` | g norm E / G / D | few-shot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100000 | 224, 0.11 | 3.22e-4 | 1.00 / 1.00 / 0.98 | 0.001 | 16.983 | 0.0111 | 0.0111 | 0.0121 / 0.040 | 0.84 | 0.03 / 254 / 1 | |
| 103000 | 224, 0.44 | 3.89e-4 | 1.00 / 1.00 / 1.00 | 0.019 | 9.790 | 0.0122 | 0.0121 | 0.0122 / 0.044 | 0.84 | 0.03 / 243 / 4 | |
| 105000 | 224, 0.67 | 4.33e-4 | 1.00 / 1.00 / 0.98 | 0.002 | 14.383 | 0.0156 | 0.0155 | 0.0125 / 0.045 | 0.78 | 0.03 / 250 / 1 | |
| 107000 | 224, 0.89 | 4.78e-4 | 0.99 / 0.99 / 0.99 | 0.223 | 10.160 | 0.0121 | 0.0119 | 0.0160 / 0.045 | 0.76 | 0.05 / 199 / 14 | |
| 108000 (18:21:43) | 224, 1.00 | 5.00e-4 | 1.00 / 1.00 / 1.00 | 0.011 | 9.183 | 0.0095 | 0.0094 | 0.0097 / 0.045 | 0.78 | 0.02 / 202 / 4 | **0.494** |
| 109000 (18:34:57) | 224, stab | 4.89e-4 | 1.00 / 1.00 / 0.98 | 0.003 | 11.753 | 0.0126 | 0.0125 | 0.0165 / 0.045 | 0.78 | 0.04 / 216 / 2 | |

* **224 px fade-in under the freeze (16:13:57-18:21:47, 128 min; 0.662-0.665 s per step, wait
  3 %).** D saturated at every record, 0.99-1.00 on both sides, on the reconstructions
  0.95-1.00; `L_D` 0.001-0.22, `L_G` 9.2-17.0; `train_l_rec` 0.0094-0.0155 (the fifth attempt:
  0.0105 at the end of its fade-in); `val_rec` 0.0097-0.0216, mostly 0.010-0.016 (the fifth
  attempt: 0.027-0.044); `val_proto_acc` 0.76-0.86; the generator's gradient norm 199-325
  (block 3 and head 4), the encoder's 0.023-0.050. Few-shot at the end: **0.494** (the fifth
  attempt: 0.572).
* **The sheet `samples/seg08-224-fade.png`:** nine different prior samples (mean pairwise
  distance per pixel 0.0457); the reconstructions on the targets' content area of mean
  0.097-0.158 against the targets' 0.144-0.233, with correlation 0.69-0.79 with them (the fifth
  attempt: nearly black, 0.15-0.40), 24-32 % of their intensity outside it.
* **224 px stabilisation from 18:21:47 (0.626-0.66 s per step):** first records
  `train_l_rec` 0.0125-0.0146, `val_rec` 0.0165, D 1.00 / 1.00. Expected to end about 22:30.

Few-shot at the segment ends so far: 0.441, 0.592, 0.661, 0.649, 0.596, 0.555, 0.563, 0.494 -
falling from the end of 28 px on, at every level a little (the fifth attempt: 0.396, 0.486,
0.659, 0.576, 0.612, 0.578, 0.489, 0.572).

The run continues to its end; the wakeup of 23:20 stands.

**The run is complete (2026-12-14 22:20:08): 126 000 steps in 44 062 s (12 h 14 min), from
10:05:42; `COMPLETE` with `final_val_fewshot_acc` 0.4733. The author saw it close (22:22); the
wakeup of 23:20 was cancelled.**

The sixth attempt beside the fifth at every segment end:

| level, phase | step (sixth / fifth) | few-shot sixth / fifth | `train_l_rec` sixth / fifth | D acc real / fake sixth / fifth | `val_rec` sixth / fifth |
| --- | --- | --- | --- | --- | --- |
| 14, stab | 18 000 / 12 000 | 0.441 / 0.396 | 0.0152 / 0.0243 | 0.50 / 0.49 ; 0.49 / 0.48 | 0.018 / 0.019 |
| 28, fade | 27 000 / 18 000 | 0.592 / 0.486 | 0.0056 / 0.0108 | 0.71 / 0.70 ; 0.68 / 0.68 | 0.006 / 0.009 |
| 28, stab | 45 000 / 30 000 | **0.661** / 0.659 | 0.0029 / 0.0039 | 0.77 / 0.76 ; 0.68 / 0.66 | 0.004 / 0.007 |
| 56, fade | 54 000 / 36 000 | 0.649 / 0.576 | 0.0063 / 0.0105 | 0.79 / 0.80 ; 0.77 / 0.77 | 0.007 / 0.012 |
| 56, stab | 72 000 / 48 000 | 0.596 / 0.612 | 0.0051 / 0.0068 | 0.95 / 0.96 ; 0.89 / 0.90 | 0.006 / 0.039 |
| 112, fade | 81 000 / 54 000 | 0.555 / 0.578 | 0.0134 / 0.0133 | 0.92 / 0.94 ; 0.98 / 0.98 | 0.011 / 0.024 |
| 112, stab | 99 000 / 66 000 | 0.563 / 0.489 | 0.0087 / 0.0080 | 0.99 / 0.99 ; 0.98 / 0.98 | 0.016 / 0.032 |
| 224, fade | 108 000 / 72 000 | 0.494 / 0.572 | 0.0094 / 0.0105 | 1.00 / 1.00 ; 0.99 / 0.99 | 0.010 / 0.037 |
| 224, stab | 126 000 / 84 000 | 0.473 / 0.496 | 0.0092 / 0.0100 | 1.00 / 1.00 ; 1.00 / 1.00 | 0.014 / 0.042 |

* **The 224 px stabilisation (18:21:47-22:20:08, 238 min; 0.626-0.66 s per step, wait 3 %).**
  D at 0.99-1.00 on both sides at every record, on the reconstructions 0.98-1.00; `L_D`
  0.000-0.13, `L_G` 9-18; `train_l_rec` 0.0087-0.0146, 0.0092 at the end; `val_rec`
  0.0090-0.0343, mostly 0.009-0.016, 0.0141 at the end; `val_proto_acc` 0.75-0.90; the
  encoder's adversarial term 0.001-0.24, its gradient norm 0.025-0.061, the generator's 69-216.
  No episode like the fifth attempt's (its reconstruction error went to 0.040 at steps 78
  000-80 500; the largest here is 0.0146). Few-shot at the end: **0.473** (the fifth attempt:
  0.496).
* **The reconstruction probe on the monitoring clips** (unseen; batch statistics; the
  constant image at each level in brackets): 28 px **0.0048** (0.0201; the fifth attempt:
  0.0135), 56 px **0.0064** (0.0230; 0.0222), 112 px 0.0148 (0.0248; 0.0151), the 224 px
  fade-in **0.0099** (0.0260; 0.0209), the end of the run **0.0123** (0.0260; 0.0402),
  correlation 0.81 and intensity 0.035 there against the fifth attempt's black 0.005.
* **The sheets:** the end-of-run sheet `seg09-224-stab.png` holds nine different prior samples
  (mean pairwise distance per pixel 0.0390) and reconstructions on the targets' content area
  of mean 0.091-0.123 against the targets' 0.144-0.233, correlation 0.60-0.71 with them (the
  fifth attempt: black).
* **The few-shot probe** (`fewshot_probe.py`): `final.pt` 0.473 (the run's 0.4733), 0.474 on
  the unit sphere, 0.490 standardised, within the support 0.483 and within the queries 0.477;
  `seg03-28-stab` 0.661, `seg05-56-stab` 0.596; no clip stands out by norm in any of them.
* **Durations.** 14 px 10:05-10:33 (28 min; 0.062-0.065 s per step), 28 px 10:33-11:34 (61
  min; 0.094-0.113), 56 px 11:34-13:14 (100 min; 0.162-0.173), 112 px 13:14-16:14 (180 min;
  0.302-0.325), 224 px 16:14-22:20 (366 min; 0.626-0.665). Step times a little below the fifth
  attempt's at every level for the same 144 frames per step.
* **Files.** `runs/gan-full-slow-mnv4-lam0/`: `COMPLETE`, `config.yaml`, `env.txt`
  (`ee0da1b+dirty`: the uncommitted plan note), `metrics.jsonl` (252 records),
  `cache_hash.jsonl`, `train.log` (three window warnings of a saturated discriminator, at the
  starts of the 28, 56 and 112 px fade-ins - steps 19 850, about 48 000 and 72 700 -; no error);
  `checkpoints/`: `seg01-14-stab` to
  `seg09-224-stab`, `final.pt`, `last.pt`; `samples/`: nine sheets.

*What stands at the end of the sixth attempt.* The three changes together did what they were
made for in the generator: the reconstruction path generalises at every level (the unseen
clips reconstruct below a constant image everywhere, 0.0123 against 0.0260 at the end), the
validation readings are steady, and no episode disturbed the last level. The encoder: equal or
better few-shot at the level ends up to 112 px (0.441, 0.661, 0.596, 0.563 against 0.396,
0.659, 0.612, 0.489) and lower at 224 px (0.494 and 0.473 against 0.572 and 0.496); its best is
again the end of 28 px (`checkpoints/seg03-28-stab.pt`, 0.661; the fifth attempt's 0.659), the
final encoder 0.473 against 0.718 for the VAE baseline of the same backbone. The few-shot
falls from level to level in both runs (0.661 -> 0.473 here). Unchanged in both: the
discriminator saturates at every fade-in and stays near saturation through the stabilisations
from 56 px on, taking every reconstruction for real, so the encoder's adversarial term is
zero and the encoder is trained by the reconstruction of the cached clips alone. Which of the
three changes did what, the run cannot say: they were launched together, by the author's
choice.

*Open, the author's:* stage 6 (the evaluation notebooks on the complete runs:
`vae_baseline_fewshot_tsne.ipynb`, `vae_cameo_ood_fewshot_tsne.ipynb`,
`gan_cycle_diagnostics.ipynb` in the `gan` family), which encoder is the deliverable
(`final.pt` of which run, or an earlier checkpoint), and what to do about the discriminator's
saturation and the few-shot falling over the levels. The power settings of section 5.4 are
still in the long-run mode; the commits `1c66dbe` to `ee0da1b` are not pushed; both notes are
uncommitted.

### 6.6 Evaluation notebooks

#### 6.6.1 Few-shot prototypes and t-SNE: the sixth attempt at two checkpoints (2026-12-14 22:35-23:20)

**The author's word (22:31): "Prepare the evaluation notebook for the last run (28 px and
final.pt)."** Done with the existing protocol - `notebooks/vae_baseline_fewshot_tsne.ipynb`,
`RUN_FAMILY = "gan"` - on `gan-full-slow-mnv4-lam0` at `seg03-28-stab.pt` (step 45 000, the end
of 28 px) and `final.pt` (step 126 000), with the VAE run of the same backbone as the reference
row.

*What changed in the notebook (code and text; no evaluation code):*

* `RUNS` maps an encoder row to its run **and its checkpoint**: `mobilenetv4_conv_s-slow-28px`
  -> (`gan-full-slow-mnv4-lam0`, `seg03-28-stab.pt`), `mobilenetv4_conv_s-slow-final` -> (the
  same run, `final.pt`); the VAE family's run set is expressed the same way (`best.pt`).
  `EXPECTED_STEP` / `EXPECTED_RESOLUTION` declare what a checkpoint must hold (45 000 at 28 px
  for the first row); a row left out is checked against the last step of its run's schedule.
* The figures take any number of encoder rows (a 2 x 2 grid for four, as before); the markdown
  of sections 1, 2, 4, 5 and 9 names the set; the Results of section 9 are filled.
* Regression of the VAE family (`scratch/gan-cycle/tools/vae_regression.py`: `RUN_FAMILY =
  "vae"`, outputs to scratch, on the cached export): `[skip]`, the four tables byte-identical
  to the committed `vae_*` tables, the VAE-only sections run to their end.
* Scripts under `scratch/gan-cycle/tools/` (gitignored): `parameterise_last_run.py` (28 edits
  from the committed four-run version), `finalise_last_run.py` (results text, room for the
  titles of a single row of t-SNE panels), `fix_cell29.py` (the prior-samples cell of the VAE
  family read its run from the pair), `vae_regression.py`.
* Two mistakes on the way, both mine: the first execution failed at the confusion matrices (a
  slice written as an index in my panel loop; the export of 16.5 min stood, kept by the
  manifest), and the first regression failed in the prior-samples cell of the VAE family.
  Executions of the GAN set after the export: four, the last from the final notebook.

*The run of the notebook.* Export: 10 805 clips (5 109 labelled calibration clips, 21 classes;
5 696 validation clips) x 16 windows x 3 frames, 16.5 min at 0.09 s per clip with 8 decoding
processes, under `runs/gan-baseline-fewshot-tsne/embeddings/` (gitignored: patient ids); the
export order check passed; few-shot 1 804 evaluations in 37 s; patient bootstrap 90 patients, 2
000 resamples; t-SNE fitted on the 5 109 calibration points (perplexity 30), KL divergence
2.184 (28 px) and 1.913 (final), 13-15 s per row. No warning of the notebook's own.

*Outputs (new, uncommitted):* `artifacts/paper/tables/gan_fewshot_{prototype,accuracy,
macro_f1,per_class}.csv`; `artifacts/paper/figures/gan_fewshot_metrics_vs_k.png`,
`gan_fewshot_confusion_matrices.png`, `gan_latent_tsne.png`; the executed notebook
`runs/gan-baseline-fewshot-tsne/vae_baseline_fewshot_tsne.ipynb` (gitignored).

*Numbers.* Rule A, accuracy against k; at `k = all` the 95% patient-bootstrap interval:

| k | 28 px (step 45 000) | final (step 126 000) | VAE reference (`full-d3-mobilenetv4_conv_s`) |
| --- | --- | --- | --- |
| 1 | 0.247 | 0.215 | 0.246 |
| 2 | 0.320 | 0.260 | 0.329 |
| 5 | 0.455 | 0.349 | 0.469 |
| 10 | 0.541 | 0.410 | 0.564 |
| 20 | 0.598 | 0.445 | 0.635 |
| all | **0.661** [0.629, 0.694] | **0.475** [0.441, 0.507] | 0.718 [0.692, 0.744] |

Macro-F1 at `k = all`: 0.538 [0.509, 0.588], 0.420 [0.393, 0.458], 0.600 [0.573, 0.650]. Rule B
at `k = all`: 0.612, 0.439, 0.631 (below A for every row at every k). The run's own
`val_fewshot_acc` at the same checkpoints: 0.661 and 0.473 (its support holds only the labelled
training clips that hold one cardiac cycle; the notebook's every labelled training clip).

Per class, rule A at `k = all`, recall and precision (28 px -> final; validation clips):

| class | recall | precision | F1 28 px / final / VAE |
| --- | --- | --- | --- |
| subcostal (226) | 0.70 -> 0.24 | 0.90 -> 0.90 | 0.79 / 0.38 / 0.83 |
| psax_az (140) | 0.64 -> 0.14 | 0.75 -> 0.56 | 0.69 / 0.22 / 0.66 |
| psax_pap (162) | 0.68 -> 0.65 | 0.84 -> 0.49 | 0.75 / 0.56 / 0.80 |
| suprasternal (45) | 0.56 -> 0.71 | 0.50 -> 0.21 | 0.53 / 0.32 / 0.65 |
| plax_far (46) | 0.87 -> 0.65 | 0.44 -> 0.51 | 0.59 / 0.57 / 0.83 |
| a3c (53) | 0.66 -> 0.68 | 0.85 -> 0.65 | 0.74 / 0.67 / 0.73 |
| a4c (130) | 0.71 -> 0.65 | 0.91 -> 0.82 | 0.80 / 0.73 / 0.81 |
| plax_plax (57) | 0.67 -> 0.72 | 0.79 -> 0.77 | 0.72 / 0.75 / 0.80 |

Where the clips go (rule A at `k = all`): at the end 55 of the 226 subcostal clips to subcostal,
52 to psax_pap and 41 to suprasternal (at 28 px: 158, 14 to plax_far, 11 to suprasternal); the
psax_az clips to suprasternal (24), plax_lac (19) and psax_pap (19). So suprasternal gains recall
and loses precision, psax_pap the other way round.

*Reading.* Up to k = 10 the 28 px checkpoint is within 0.023 of the VAE of the same backbone and
ends 0.057 behind it at `k = all` (intervals overlapping, narrowly); the final checkpoint is
behind at every k and 0.186 behind the 28 px one at `k = all`, with no overlap of intervals. The
loss sits in two frequent classes - subcostal and psax_az, 366 of the 1 236 queries - whose
clips the final encoder no longer assigns to their own class, precision of subcostal unchanged.
Both are dark, low-contrast views: the ones that stood out in the evaluation mode of the earlier
encoders (section 6.5.1); whether the two observations share a cause is not decided. The 28 px
checkpoint was picked as the best of the run's segment ends by its validation few-shot: its row
is a selection on validation data.

*Not done of stage 6 (the author's word):* the CAMEO OOD notebook (`vae_cameo_ood_fewshot_tsne.ipynb`
in the `gan` family: `gan_cameo_*`), the cycle diagnostics (`gan_cycle_diagnostics.ipynb`: with
the cycle loss at 0 it reads embeddings nobody shaped into a cycle), the checkpoints of the fifth
attempt, the four runs of the task.

### 6.7 Smoke of the diagnostics notebook (2026-12-11)

`notebooks/gan_cycle_diagnostics.ipynb` executed end to end on the toy run (13 steps, five
segments, 32 px): tables `gan_diagnostics_segments.csv` and `gan_diagnostics_pilot.csv`, figures
`gan_diagnostics_{losses,cycle_parts,discriminator,validation,proto_accuracy}.png` under
`scratch/gan-cycle/work/smoke/`; the run without any run reports "no run to draw" in every cell.
Driver: `scratch/gan-cycle/work/smoke_diagnostics.py`.

## 7. Not verified, limitations

* The smoke of the diagnostics notebook used a toy run at 32 px with five segments: the nine
  segment layout at 224 px is first exercised by stage 2.
* `val_fewshot_acc` of a GAN run and the `k = all`, rule A accuracy of the in-distribution
  notebook are close by construction (same clip embedding, same queries) but not identical: the
  support of the run's evaluation holds the labelled training clips that hold one cycle.
* `val_proto_acc` compares a clip-level accuracy on cycle frames (GAN) with a window-level one
  (VAE runs): the dashed references of the diagnostics notebook are rough.
* `collate_cycle_clips` (the `buffer` path) relies on MONAI's `copy_cache=False` handing out the
  cached arrays themselves; a MONAI upgrade that copies on access gives the same values, slower.
* The SVD fallback (`top_plane_basis(method="eigh")`) is tested against NumPy but was never
  triggered on the GPU.
* Not done: the other three full runs and stage 6 on real runs; no run is COMPLETE and no
  `final.pt` exists.
* The two probes of section 6.4a are scratch scripts. In eval mode the generator uses its
  BatchNorm running statistics, which lag behind its weights; the train-mode numbers differ.
* After the data-path commits (`376ab61`, `a3ed514`, `6f942cb`) the byte-identical VAE
  regression of stage 2b (the notebook under `RUN_FAMILY == "vae"`, two hours) was not
  repeated. What was checked instead: the chain at HEAD against the code of `1c29893` on 150
  real pool clips (cached clip and mask identical); the VAE train path and the export path of
  `6f942cb` equal to the previous ones on the toy corpus and on 64 real clips; the two few-shot
  notebooks export identical embeddings through the new path (their smoke on the GAN runs).
  Repeat the stage 2b regression before embeddings of old runs are compared with new exports.
* The padding fix of `376ab61` changes the preprocessing of about 1 % of the clips (Doppler and
  spectral clips without a B-mode region, padded to a strip before by a meaningless aspect):
  every run before that commit saw them squashed.
* The learning-rate schedule is one attempt at one configuration; it moved the collapse of
  section 6.4a one transition later (few-shot 0.312 against 0.037 at the end of the 56 px
  fade-in; 0.625 against 0.380 at the end of 28 px) and did not prevent it: 0.085 at the end of
  the 56 px stabilisation, the discriminator saturating again as the generator's rate decayed
  below about 5e-4 (section 6.5). The mechanism is still not established: the generator's prior
  samples collapsed to one image at the start of that fade-in in both full-scale attempts and in
  neither pilot; the encoder's few-shot on windows fell to chance while its prototype accuracy
  on cycle frames stayed at 0.6-0.9, twice.
* Two full-scale runs of `gan-full-mnv4-lam1` are kept, both without `COMPLETE`: the first as
  `runs/gan-full-mnv4-lam1-collapsed-56px` (to step 29 000), the second as
  `runs/gan-full-mnv4-lam1` (to step 52 500, with the encoder of step 30 000 as its best:
  `seg03-28-stab.pt`). Whether a segment checkpoint can feed the evaluation notebooks is not
  tried. The three other runs of the campaign were not started.
* The sample sheets and `val_rec` of the runs before `bb6f9e1` show the generator in eval mode
  with one set of BatchNorm statistics for prior samples and reconstructions alike: after a
  fade-in they understate the reconstruction (the addendum of 2026-12-13 in section 6.5:
  0.0157 on the sheet against 0.0034 with the statistics of the reconstruction path at step
  30 000). Since `bb6f9e1` `val_rec` and the sheets use the statistics of each path and the
  mixed values are recorded as `val_rec_mixed` / `val_l1_mixed`; the two finished runs have
  re-rendered sheets as `samples/<tag>-recalibrated.png`.
* Why the generator stopped reconstructing unseen clips at 56 px while it went on
  reconstructing training batches (0.007-0.010 against 0.024-0.041; no such gap at 28 px) is
  not established. Candidates not examined: the embeddings of clips outside the cache lying
  off the distribution the generator was trained on; the prior samples' mode collapse at the
  start of that fade-in; the discriminator's batch statistics.
* A clip store is keyed by a fingerprint of the chain's transform classes and their parameters,
  not of their code: `clipstore.PREPROCESS_VERSION` has to be bumped by hand whenever decoding
  or preprocessing changes what a stored clip holds.
* The review's three findings on patient-derived content (the tracked figures with real frames,
  the stored output of `vae_fast_training_eda.ipynb`, the identifiers of the corrupt clips in
  this note) stay as they are by the author's decision.
