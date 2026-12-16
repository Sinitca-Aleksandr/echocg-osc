# Handover: run the five-test evaluation of the L2 embeddings (`notebooks/vae_l2_fewshot_openset.ipynb`)

## 1. Goal

Run `notebooks/vae_l2_fewshot_openset.ipynb` top to bottom on the main computer after the
three-stage pipeline has trained on real data (`scripts/run_pipeline.ps1 -Name <n>`: stage 1
autoencoder, stage 2 latent projection, stage 3 joint). The notebook exports the L2 embeddings of the two stage
runs once (manifest-guarded, restartable) and produces the five few-shot / open-set test
tables and figures of the evaluation plan under `artifacts/paper/` (`vae_l2_*` prefix):

| Test | Queries | Calibration | Classes / protocol |
| --- | --- | --- | --- |
| 1 | labelled MIMIC val | labelled MIMIC train | ECHOVIEW keys, closed set |
| 2 | CAMEO test | the calibration of test 1 (same support draws) | keys scored at view level, closed |
| 3 | CAMEO test, all nine views | test 1 restricted to the keys of a2c/a3c/a4c/plax | open set |
| 4 | CAMEO test | CAMEO train, all nine views | open set, false-reject control |
| 5 | CAMEO test | CAMEO train of the four known views | open set |

The evaluation code is the unit-tested `echocg_osc.fewshot` (`tests/test_fewshot.py`); the
notebook only orchestrates. Constants: `k` ∈ {1, 2, 5, 10, 20, all}, 100 seeded support draws
per `k`, patient bootstrap 2,000 at `k = all`, clip embedding = normalised mean over 16
windows x 3 frames of the per-frame L2 embeddings, radii = 95 % quantile of the leave-one-out
support distances.

## 2. State (2026-12-15, implementation machine = main machine)

* The pipeline code exists and passes `uv run pytest` (234 tests; the baseline before this
  change was 192): persistent clip cache (`transform.PREPROCESSING_VERSION = "1"`),
  `LrChain`, `Encoder.embed`, `train_embed.py` (stages 2–3), `fewshot.py`,
  `echocg train-embed`, `scripts/run_pipeline.ps1`.
* `runs/vae-l2-fewshot-openset/embeddings/` does **not** exist yet: no stage run has trained
  on real data. `runs/full-d3-*` are the OLD 128-dim VAE runs — they are NOT inputs of this
  notebook (they were evaluated in the two older notebooks, now deleted with the VAE-era
  migration).
* The notebook exists with all code cells compiled (`compile()` checked); it has NOT been
  executed — it needs the stage runs first.

## 3. Hard rules

* Never relaunch training under an existing name without `--force` understanding: a name
  whose run finished with another configuration is an ERROR, and `RunPaths.create` wipes an
  interrupted run's checkpoints. Never train under the `full-d3-*` names.
* No commit unless the user asks.
* A code-cell change in an EXECUTED notebook requires a full re-execution. This notebook
  falls under that rule from its first real run on. The two older few-shot notebooks were
  re-executed on 2026-12-15 after their one-line `cache_rate=0.0 -> cache_dir=None` change
  (baseline: one `[skip]` line, 2.7 min; CAMEO: 0.8 min; both `summarize_nb.py` → `SUMMARY OK`).
* The stage runs must share one configuration: the notebook's section 2 refuses runs that
  disagree on `k`, `spatial_size`, `prob_threshold` or `label_space`.
* The export cache lives under `runs/vae-l2-fewshot-openset/embeddings/` (gitignored, like
  everything under `runs/`). Deleting it costs a full export pass (~2 x 10 805 clips x 2
  encoders); the manifests make a restart cheap — never delete single `{part}_emb.npy` files
  under a live manifest.

## 4. Step 1 — train the pipeline (once, before the notebook)

```powershell
.\scripts\run_pipeline.ps1 -Name full-d4 -Backbone resnet18
```

This runs `echocg index`, stage 1 (`runs/full-d4`), stage 2 (`runs/full-d4-latent`), stage 3
(`runs/full-d4-joint`) and one export. The persistent clip cache is filled by stage 1's first
epoch (~230 GB at the full split on the `cache_dir` drive — the trainer refuses a smaller
drive; the smoke of 2026-12-15 measured the fill at about 2.5 clips/s on the RTX 5090).
Stage 2/3 read the SAME cache files, so their epochs cost no decodes.

A shorter real-data check of the whole chain (this exact sequence was executed on
2026-12-15, see section 7): `--set max_train_clips=2000 --set max_val_clips=256` plus the
`-Smoke` switches of `run_pipeline.ps1`.

## 5. Step 2 — notebook pre-flight (5 minutes)

Set `STAGE1_RUN` in the notebook's section 2 to the pipeline's stage-1 name (default
`full-d4`) and check `ENCODERS` resolves to `runs/<n>-latent` and `runs/<n>-joint`. Then run
cells 1–3 only (setup, configuration, data guards): they must print the environment, the two
run configurations and the labelled-part counts (test 1 calibration ≈ 5,109 clips at the
default `prob_threshold=0.9`, `psax_apical` printed as dropped).

## 6. Step 3 — full run

```powershell
uv run --with nbclient --with ipykernel python <tools>\run_notebook.py notebooks\vae_l2_fewshot_openset.ipynb <repo>\notebooks <work>\l2_run1.log
```

Run it as a background process (`run_notebook.py` calls `SetThreadExecutionState`). The first
run pays the export: four parts x two encoders — 5,109 labelled calibration clips, 1,236
labelled val clips, 720 CAMEO training and 180 CAMEO test clips, each decoded once per part
and encoded twice (head, joint). At the old notebook's rate (~0.6 s/clip decode + encode)
expect roughly 80–110 min of export plus a few minutes of analysis. Later runs must show four
`[skip]` lines per encoder and finish in minutes.

Pass criteria (the log ends with `failed=None`):
* `unit-norm check passed` for both encoders (the exported per-frame vectors are L2);
* `order check` silent (the fresh encoder pass reproduces the stored first/last clips exactly);
* the three CSVs and three PNGs exist under `artifacts/paper/{tables,figures}` with the
  `vae_l2_` prefix;
* `summarize_nb.py` prints `SUMMARY OK` (no identifiers: eight-digit subject ids or `M…` study
  ids must not appear in any output).

Then append the conclusions cell (`insert_conclusions.py`): headline numbers per test and
encoder (`closed_accuracy` at `k = all` and `k = 5`; `known_accept` / `unknown_accept` /
`os_accuracy` / AUROC at `k = all` for tests 3–5), the export timing, the restart behaviour
and the head-vs-joint difference.

## 7. What was done on 2026-12-15 (implementation machine = main machine)

* The whole pipeline change implemented and validated: `uv run ruff check src tests` and
  `uv run ruff format --check src tests` pass, `uv run pytest` → **234 passed** (baseline 192).
* Real-data smoke of the WHOLE chain on this machine (runs kept: `runs/smoke-chain*`, the
  persistent cache under `data/persistent-cache`, ~2,250 clips):
  * stage 1 (`train --name smoke-chain`, 2,000 train / 256 val clips): the first epoch paid
    the decodes (942 s, `train_data_wait_frac` 97 %) and filled the cache; `mask_source_train`
    (`{'dicom': 1501, 'image': 483}`) landed in `env.txt`, `COMPLETE` carried the step record
    and `final_lr` (the `lr_steps=1` + `max_step_epochs=1` smoke chain ended after epoch 1 as
    designed).
  * stage 2 (`train-embed --stage latent`, 80 labelled clips, `a3c` correctly excluded for
    having one clip): first run exposed a real bug — two padded P-K chunks whose only distinct
    clip is one can meet in one batch, leaving the batch-hard mining without positives and the
    mean loss NaN. Fixed twice over: `_chunks` now pads a short chunk with DISTINCT clips of
    the class when it has them, and the epoch loop skips a batch without minable triplets (and
    asserts the loss is finite). Rerun (`runs/smoke-chain-head2`): `triplet 0.187`,
    `active 1.00`, `val_proto_acc 0.96`, checkpoint `stage="latent"` + parent sha256.
  * stage 3 (`--stage joint`, parent = the head run): OneCycleLR peak 1e-5, `final_lr 9.9e-7`.
  * `export-embeddings runs/smoke-chain-joint val --processes 8`: 91,136 windows x 3 frames x
    256 dims, unit-norm (mean 1.0), `export.json` records `"embedding": "z"`. NOTE: `split`
    is a POSITIONAL argument (`... export-embeddings <run> val`), not `--split`.
* The two older few-shot notebooks: one-line `cache_dir=None` change + full re-execution
  (baseline 2.7 min with one `[skip]`; CAMEO 0.8 min; both `failed=None`, `SUMMARY OK`).
* The new notebook built; not executed (no stage runs exist yet — that is this note's step 1).

## 8. Facts you may need when something looks odd

* Stage 1 wraps its train dataset in a MONAI `SmartCacheDataset` RAM pool over the persistent
  disk cache (defaults `cache_num=8192`, `replace_rate=0.25` in `configs/base.yaml`; the four
  pool knobs are execution fields, so `--resume` with a different pool is fine): an epoch is
  `cache_num` samples, not the whole split, and the window slides `cache_num * replace_rate`
  positions per epoch (a full pass of ~141k clips takes ~69 pool-epochs; logged at startup).
  `cache_num=0` restores the plain persistent dataset exactly. Stages 2-3 keep the plain
  persistent dataset (the PK sampler needs stable class-conditional indices).
* `evaluate` (in `fewshot.py`) counts a closed-set class's queries THROUGH the
  `pred_to_query_space` mapping, so test 2's eligibility is decided in the view space while
  prototypes stay keys — do not "fix" it back to raw counts.
* The MIMIC label space of tests 1–3 is `echoview` (23 keys, the reserved four never carry a
  trusted label): `mimic_keys` resolves `entry["label"]` against `ECHOVIEW_KEYS`. CAMEO labels
  index `VIEW9` (the folder names). `fewshot.view_of_key("other")` is `None` — such a class
  cannot score a view-level prediction right.
* `k = None` rows are printed as their numeric `len(y_calib)` and bootstrapped ONLY when
  `subject_ids` are passed (all five tests pass them).
* `run_pipeline.ps1 -Smoke` shrinks the schedule (2 epochs, 1 step, tiny embed stages) — its
  runs are smoke runs, never parents of a real stage 2 (they complete, so a real stage 2 with
  the same `--vae-run` name would be refused as a different configuration: use fresh names).
* The old notebooks' helper scripts (`run_notebook.py`, `make_smoke.py`, `insert_conclusions.py`,
  `summarize_nb.py`) live outside the repo, last at
  `C:\Users\<user>\AppData\Local\Temp\vae-fewshot-tsne\tools`.
