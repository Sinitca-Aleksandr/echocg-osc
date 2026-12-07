# Full-dataset VAE training: decoder upgrade and backbone sweep — summary

Date: 2026-12-07 · Machine: RTX 5090 (32 GB), 128 GB RAM, dataset on network share `X:`

## What was done

### Engineering (all committed on `init-repo`)

| Commit | Change |
|---|---|
| `494d743` | SHA256 verification at initialization: `SHA256SUMS.txt` at the data root → every indexed DICOM is verified; mismatches and unreadable files (network-share hiccups) drop as `skipped_corrupt` with one stderr warning; verdicts cached per `(size, mtime_ns)` so only new/changed files hash again |
| `0f2a5e4` | JPEG Baseline cines decode via Pillow straight to BT.601 luma (~10× faster clip loading; epoch-1 cache fill 33 min → ~5 min); ±3/255 vs the pydicom RGB path, exact fallback everywhere else |
| `4bd0af5` | DICOM-derived ROI preferred: sector built from the region box (apex top-centre) when `ReferencePixel` tags are missing or junk; colour-flow regions accepted — mask source is now ~82 % `dicom` at corpus scale; threshold fallback despeckled with a 5×5 median |
| `9d4429d` | Per-epoch validation capped (`max_val_clips`) + `final_full_eval=true`: one full-split evaluation after the last epoch → `final_eval.json` + `final_full_val_elbo` in `COMPLETE` |

### Dataset state

- Local copy is a partial download: **59,560 of 524,137 files indexed**; 33 corrupt files
  (interrupted-download pairs) are excluded by the checksum verification; 0 unverified.
- Split: 23,377 train / 5,697 val annotated clips (370/92 subjects); full datalist
  53,864 train / 5,696 val clips (annotated + label-free).

## Experiment: decoder D3 + full data, 4 backbones

Setup: full 53,864-clip train pool, SmartCacheDataset with **10,240 cached clips and 2.5 %
rotation** (~256 clips swapped per epoch, 160 steps of batch 64), **250 epochs**, bf16 AMP,
cosine LR, D3 decoder (3.39M params vs D2's 1.06M), per-epoch validation on 256 clips
(1,024 windows), **final evaluation on the full val split** (5,696 clips = 68,352 windows).

| Backbone | Best epoch | Val ELBO (256-clip) | **Full-val ELBO** | Active dims | proto_acc | ~s/epoch |
|---|---|---|---|---|---|---|
| **mobilenetv4_conv_s** | 241 | 0.5623 | **0.5630** | 127/128 | 0.816 | 97 |
| efficientnet_b0 | 247 | 0.5692 | 0.5705 | 119/128 | **0.825** | 98–128 |
| resnet18 | 243 | 0.5978 | 0.6003 | 123/128 | 0.767 | 80 |
| mobilevit_s | 247 | 0.5968 | 0.5988 | **67/128** | 0.782 | 140 |

Reference point: the fast EDA run (resnet18, D2, 512 clips, 50 epochs) had val ELBO 0.7876 —
D3 + full data improved it to 0.6003 (−0.19).

## Findings

- **mobilenetv4_conv_s is the best backbone** on ELBO with a fully active latent; efficientnet_b0
  clusters views best (proto_acc 0.825) at a small ELBO cost. The two are close; both beat
  resnet18 clearly.
- **mobilevit_s partially collapsed** (67/128 active dims) at the same beta — consistent with its
  identity ImageNet normalisation (unnormalised encoder input). If pursued: free-bits KL or a
  per-backbone beta.
- The capped 256-clip validation tracks the full-split ELBO within ~0.003 — it is a reliable
  cheap proxy during training.
- D3 decoder was the lever the EDA pointed at; no run showed reconstruction artifacts typical of
  an under-capacity decoder.

## Artifacts

- Runs: `runs/full-d3-{resnet18,mobilenetv4_conv_s,efficientnet_b0,mobilevit_s}/` —
  `COMPLETE` (with `final_full_val_elbo`), `final_eval.json`, `metrics.jsonl`, `best.pt`/`last.pt`,
  reconstruction grids; all config snapshots in `config.yaml`.
- Fast EDA reference runs: `runs/fast-eda-512/` (resnet18) and `runs/fast-eda-512-mvit/` (mobilevit_s).
- Notebook: `notebooks/vae_fast_training_eda.ipynb` (executed for both fast runs).

## Next steps (candidates)

1. Take mobilenetv4_conv_s + efficientnet_b0 forward (view classification / export).
2. mobilevit_s: retry with free-bits KL or normalised encoder input before dropping it.
3. Download the remaining ~90 % of the dataset (the index/verification caches make re-scans
   incremental; `refresh_index=true`), then repeat the sweep at full corpus scale.
