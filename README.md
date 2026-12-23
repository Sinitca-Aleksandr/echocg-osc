# echocg-osc

Code for the article *Few-Shot Open-Set Echocardiographic View Classification*. The study
formulates view recognition as a reliability-aware routing problem on public data only:
instead of forcing every input into one of the trained classes, an encoder embedding is
matched against few-shot class prototypes and queries that fall outside a class's acceptance
radius are rejected as unknown. All training and validation data come from MIMIC-IV-ECHO
with trusted labels taken from the ECHOVIEW annotations; all open-set evaluation uses the
external CAMEO corpus.

The encoder is trained in three stages:

1. **Stage 1 — label-free reconstruction.** A deterministic autoencoder (ImageNet backbone +
   L2-normalised 256-d latent head + convolutional decoder) is trained on three-frame windows
   with a masked `l1 + eta * ssim` objective; the decoder is discarded afterwards.
2. **Stage 2 — metric shaping.** The latent projection is trained with a batch-hard triplet
   loss (plus an optional ArcFace term) on labelled clips while the backbone stays frozen.
3. **Stage 3 — joint fine-tuning.** The whole encoder is unfrozen and trained with the same
   loss under a fixed-length OneCycleLR.

Views are recognised by nearest-prototype classification over few-shot calibration clips, and
out-of-distribution views are rejected by per-class acceptance radii (the 95 % quantile of the
leave-one-out support distances). Four compact ImageNet initialisations are compared —
ResNet-18 (11.7M parameters), MobileNetV4-Conv-S (3.8M), EfficientNet-B0 (5.3M) and
MobileViT-S (5.6M) — sized for on-device point-of-care use at ~25 fps and ≤ 50 ms latency per
frame. With full calibration support, in-domain few-shot classification over 15 ECHOVIEW keys
reaches up to 82.7 % window-level accuracy; the best configuration retains 61.7 % under the
cross-corpus domain shift, and calibrated open-set rejection reaches 90.3 % balanced accuracy
in domain and 77.3 % under the domain shift.

## Datasets

| Corpus                                                                                                        | Role                                      | Access                                               |
| ------------------------------------------------------------------------------------------------------------- | ----------------------------------------- | ---------------------------------------------------- |
| [MIMIC-IV-ECHO](https://physionet.org/content/mimic-iv-echo/1.0.1/) (PhysioNet, credentialed)                 | training + validation cines               | DICOM mirror under a local path                      |
| [ECHOVIEW](https://physionet.org/content/echoview/0.1/) (PhysioNet)                                           | viewing-class annotations for those cines | `MIMIC_ECHO_View_Classifications.csv`                |
| [CAMEO](https://ieee-dataport.org/documents/descriptor-cardiac-multi-view-echo-dataset-cameo) (IEEE DataPort) | open-set / domain-shift test corpus       | 100 subjects x 9 views, official subject-level split |

Labels: a MIMIC-IV-ECHO clip is trusted when its ECHOVIEW maximum class probability exceeds
0.9 and the key is neither reserved (`a5c`, `rvinf`, `suprasternal`, `other`) nor merged noise
(`subcostal`, `suprasternal`); 15 keys enter training and evaluation. Subjects are split once
at the patient level (80/20, fixed seed) into training and validation; every test query comes
from CAMEO, whose four known views (A2C, A3C, A4C, PLAX) carry MIMIC calibration classes and
whose remaining five views form the unknown stratum of the open-set tests.

## Installation

```powershell
uv sync --python 3.11
```

Python 3.11–3.13; on Linux/Windows the CUDA 12.8 torch build is selected automatically.
Copy `.env.template` to `.env` and fill in the two/three dataset paths:

| Variable                     | Content                                                                                                             |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `DATASET_MIMIC_IV_ECHO_PATH` | MIMIC-IV-ECHO root (`files/pNN/...` + `echo-study-list.csv`; put `SHA256SUMS.txt` here to enable file verification) |
| `DATASET_ECHO_VIEW_PATH`     | ECHOVIEW root with `MIMIC_ECHO_View_Classifications.csv`                                                            |
| `DATASET_CAMEO_PATH`         | CAMEO root (read through the committed `configs/cameo/split.csv` + `manifest.csv`)                                  |

Derived artefacts (split manifests, the DICOM index, the persistent clip cache, training
runs) live under the gitignored `data/` and `runs/` directories.

## Pipeline

```powershell
uv run echocg split                                              # patient-level 80/20 manifests
uv run echocg index                                              # DICOM index of the local mirror (one-time SHA-256 pass)
uv run echocg inspect-masks --split val --n 50                   # visual QA of the sector masks (optional)
uv run echocg train --backbone resnet18 --name full-d4           # stage 1: the autoencoder
uv run echocg train-embed --run full-d4 --stage latent           # stage 2: the latent projection
uv run echocg train-embed --run full-d4 --stage joint            # stage 3: the whole encoder
uv run echocg export-embeddings runs/full-d4-joint val --processes 8   # unit-sphere embeddings
.\scripts\run_pipeline.ps1 -Name full-d4                         # all of the above in order
```

Every command reads `configs/base.yaml` (plus `--set key=value` overrides); a smoke run of
the whole chain is `.\scripts\run_pipeline.ps1 -Name smoke -SkipIndex -Smoke`. Each run
directory holds `config.yaml`, `metrics.jsonl`, `checkpoints/best.pt`, `env.txt` and
`train.log` (plus `recon/` and `tensorboard/` for stage 1); a finished run of the same name
and configuration is skipped, one of a different configuration is refused. The preprocessing
cache holds one file per clip under `data/persistent-cache/<corpus>/<split>-<fingerprint>/`,
written on first use and shared by all three stages, so nothing is decoded twice; stages 2-3
reuse stage 1's cache files directly. CAMEO artifacts are regenerated after a fresh download
with `cameo.write_cameo_artifacts(...)` (deterministic: byte-identical for an unchanged tree).

## Reproducing the paper's evaluation

The five tests of the article (Section *Quality evaluation*) share one protocol — `k` in
{1, 2, 5, 10, 20, all} support clips per class, 100 seeded support draws per `k`, patient
bootstrap 2,000 at `k = all`, per-class acceptance radii — and differ only in calibration
corpus, query corpus and scoring space:

| Test | Queries                                        | Calibration                                                           | Classes                   | Protocol                                        |
| ---- | ---------------------------------------------- | --------------------------------------------------------------------- | ------------------------- | ----------------------------------------------- |
| 1    | labelled MIMIC validation clips (window level) | labelled MIMIC training clips                                         | 15 ECHOVIEW keys          | closed set                                      |
| 2    | CAMEO test clips (window level)                | calibration of test 1                                                 | keys scored at view level | open set: S4C and PSAX-Apical are true unknowns |
| 3    | CAMEO test clips                               | calibration of test 1, restricted to the keys of the four known views | A2C, A3C, A4C, PLAX       | open set                                        |
| 4    | CAMEO test clips                               | CAMEO training subjects, all nine views                               | nine known                | open set (false-reject control)                 |
| 5    | CAMEO test clips                               | CAMEO training subjects of the four known views                       | as test 3, at view level  | open set                                        |

Notebooks (executed; outputs committed):

- `notebooks/vae_l2_fewshot_openset.ipynb` — exports the L2 embeddings of all 8 encoder runs
  (4 backbones x {latent, joint}) once, then runs the five tests over clip embeddings
  (`l2_*` tables and figures);
- `notebooks/l2_fewshot_openset_window.ipynb` — the article's main protocol: per-window
  queries and window-statistics figures (`l2w_*` tables and figures, including the per-`k`
  pivot tables `l2w_pivot_t*.tex` quoted in the article);
- `notebooks/echoview_view_classifications_eda.ipynb` — the ECHOVIEW annotation table
  analysis behind the dataset section;
- `notebooks/ae_training_results.ipynb` — training-curve summary of the 12 runs
  (4 backbones x 3 stages).

The committed results live under `artifacts/paper/tables/` and `artifacts/paper/figures/`
(no patient identifiers; `captions.md` holds working caption candidates). The evaluation
logic itself is library code: `echocg_osc.fewshot` (support draws, prototypes, acceptance
radii, open-set and pivot metrics) and `echocg_osc.export` (embedding export, deterministic
inference).

## Citation

If you use this code, please cite the paper:

```bibtex

```

## License

Apache-2.0 (see `LICENSE`).
