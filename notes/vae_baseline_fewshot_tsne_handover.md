# Handover: finish the VAE latent-space experiment (`notebooks/vae_baseline_fewshot_tsne.ipynb`)

**Status 2026-12-08: done on the main computer.** The notebook was executed on the full data twice, its
section 9 is written and the analysis proved reproducible; section 11 lists what was done. The text
below is kept as the runbook for a re-execution. Nothing is committed: the notebook, `artifacts/paper/`
and this note are ready to commit on request. Do not commit unless the user asks for it.

## 1. Goal

Execute the notebook `notebooks/vae_baseline_fewshot_tsne.ipynb` on the full data (the "main computer"
has the corpus and the GPU the four runs were trained on), write its conclusions section from the real
numbers, prove that the analysis is reproducible, and report. Before the first execution the notebook
received the two changes of the approved plan
`.kilo/plans/1796665957239-vae-fewshot-tsne-calibration-single-export.md`: the labelled clips of the
train split are the **calibration part** (identifiers `calib_*`, prose and printed lines say
calibration; the validation part keeps `val_*`), and the embeddings are exported in **one pass** for
all clips and all four encoders. The notebook is not to be redesigned further, and no code cell may
change without a full re-execution (outputs must belong to the code next to them).

Background documents, when present on this machine:

* `docs/tasks/vae_baseline_fewshot_tsne.md` — the task statement (class counts, protocol, file names);
* `.kilo/plans/1796651650171-vae-baseline-fewshot-tsne.md` — the approved implementation plan of the
  laptop (absent on the main computer; gitignored; optional, everything needed is repeated here);
* `.kilo/plans/1796665957239-vae-fewshot-tsne-calibration-single-export.md` — the approved plan of the
  calibration vocabulary and the single export pass (followed on 2026-12-07).

## 2. State

| Item | State (2026-12-08) |
| --- | --- |
| `notebooks/vae_baseline_fewshot_tsne.ipynb` | executed build, 31 cells (9 markdown, 22 code): the laptop build committed in `f9519af` (31 cells, eight export passes) became a 30-cell build (calibration vocabulary; one cell `export` instead of `export-train` + `export-val`) before the first execution, and the `conclusions` cell is appended last. Outputs = the second full run; execution counts 1..22; sections 1–9 complete |
| `pyproject.toml`, `uv.lock` | unchanged (`opentsne>=1.0.4` was added on the laptop) |
| `src/`, `tests/` | untouched: `uv run ruff check src tests` clean, `uv run pytest` 168 passed |
| `runs/vae-baseline-fewshot-tsne/embeddings/` | the single export pass: `manifest.json` and, per encoder, `clips_mu.npy`, `clips_logvar.npy` (`[172 880, 3, 128]` float32), `clips_index.parquet` — 2.1 GB, gitignored (patient ids). Keep it: it makes every re-execution skip the pass |
| `artifacts/paper/` | `tables/vae_fewshot_{prototype,accuracy,macro_f1,per_class}.csv` and the six figures of section 6 — untracked, ready to commit |

What was verified, on the laptop before and on the main computer after the changes:

* the notebook is valid nbformat 4.5; its code is lint-clean (`ruff check --select E,F,B,I`; the ruff of
  the main computer reports no finding at all, the laptop reported the bare `class_sizes` cell result);
* every cell executed end to end on a small real subset (150 calibration / 236 validation clips) in a
  Jupyter kernel, then on the full data twice (2026-12-07 / 08); the four CSVs of the two full runs
  are byte-identical; no cell output contains a subject or clip identifier;
* a fresh execution of the whole notebook takes 2.4 minutes when the export cache matches.

Known harmless findings you will meet:

* `uv run ruff format --check src tests` reports `src/echocg_osc/splits.py` with ruff 0.17.6. That drift
  predates this work (file untouched since commit `4adbaa6`); leave it alone.
* The dataset prints `warning: 1 'val' entries skipped (1 missing)`: one annotated `plax_plax`
  validation clip is absent from the corpus. The counts of the task statement (5 696 validation clips,
  1 236 labelled) already include this absence, and the training runs saw the same 5 696 clips.
* On the main computer all four `full-d3-*` runs carry their `COMPLETE` marker (250 epochs, best epochs
  243 / 241 / 247 / 247), so the notebook's `no COMPLETE marker` warning does not appear there; on the
  laptop `full-d3-mobilevit_s` had none.
* `tqdm ... IProgress not found` in the first cell: harmless (no ipywidgets in the environment).

## 3. Hard rules

1. **Do not relaunch training under the name `full-d3-mobilevit_s`** (or any `full-d3-*` name):
   `RunPaths.create` deletes `checkpoints/` of a run that has no `COMPLETE` marker (the laptop copy of
   `full-d3-mobilevit_s` had none; the main computer's copy has it). The notebook only warns and uses
   `best.pt`.
2. **Do not edit `src/` or `tests/`.** The export pass of the notebook mirrors
   `echocg_osc.export.export_embeddings` (same chain, flags and index columns) with a notebook-local
   loop over the four encoders; the library itself stays untouched.
3. **Do not print or save `subject_id` / `clip_id` values** anywhere (PhysioNet DUA). The exported
   indices under `runs/` carry patient identifiers; that directory is gitignored for that reason.
   Figure titles use class names only.
4. **Do not edit the notebook while it is executing**, and do not change any code cell after the full
   run without executing the whole notebook again (outputs must belong to the code next to them).
5. `num_workers=0` is mandatory (Windows). Do not "speed up" the export with DataLoader workers.
6. Keep Jupyter tooling out of `pyproject.toml`: `nbclient`, `ipykernel` and `nbformat` are used through
   `uv run --with ...` (an ephemeral overlay of the project environment).

## 4. Step 1 — transfer and environment (5 minutes)

The user moves three files to this machine (commit + push + pull, or copy): the notebook,
`pyproject.toml`, `uv.lock`. Then:

```powershell
uv sync
uv run python -c "import openTSNE; print(openTSNE.__version__)"   # 1.0.4
Select-String -LiteralPath uv.lock -Pattern 'name = "opentsne"'    # one hit
uv run ruff check src tests                                        # All checks passed!
uv run pytest                                                      # 168 passed on the laptop
```

The build committed in `f9519af` was the un-executed 31-cell laptop build; it was edited into the
30-cell as-built build (31 with the conclusions cell) before anything was executed. A re-execution
takes the notebook as it is.

The corpus and the split manifests are read from `.env` (`DATASET_MIMIC_IV_ECHO_PATH`,
`DATASET_ECHO_VIEW_PATH`) and `data/splits/mimic-echoview/`. The notebook regenerates the manifests
like `echocg split` does when they are missing.

Put the helper scripts of section 9 into a scratch directory outside the repository (referred to
as `<tools>` below); create `<work>` for logs and scratch outputs.

## 5. Step 2 — smoke test on a small subset (about 5–10 minutes, GPU + data needed)

Purpose: exercise every code path of the real notebook on real data before paying for the long run.
`make_smoke.py` writes a copy of the notebook in which the three output paths point to `<work>`, the
repeat counts are reduced and the clip lists are subsampled (150 calibration clips; the `a2c` and part
of the `a4c` validation clips plus 170 random validation clips — 386 clips in all). Everything else is
byte-identical.

```powershell
python <tools>\make_smoke.py notebooks\vae_baseline_fewshot_tsne.ipynb <work>\smoke\smoke.ipynb
uv run --with nbclient --with ipykernel python <tools>\run_notebook.py <work>\smoke\smoke.ipynb <repo>\notebooks <work>\smoke\run1.log
```

Pass criteria: the log ends with `failed=None`; the tail contains `export order check passed`,
`calibration and validation clips share neither a clip nor a patient`, `self-checks passed`, `t-SNE
reproducibility check passed` (150 points on the subset), four `saved ...tables\vae_fewshot_*.csv` lines
and six `saved ...figures\vae_*.png` lines. Measured on the main computer: 4.5 min (export 3.9 min).

Run the same command a second time (`run2.log`): the single line `[skip]   embeddings already exported:
386 clips x 4 encoders` proves that the manifest mechanism works and the analysis is fast without the
pass (0.6 min measured).

On the small subset a warning `the total support size is not monotonic in k` is expected (k = 20 keeps
only two classes there); on the full data it must not appear.

Open `<work>\smoke\smoke.ipynb` (or the saved PNGs) and look at the figures once: echo-looking
reconstructions and prior samples mean that checkpoints, chain and decoders are wired correctly. On
2026-12-07 this check was made through image statistics (the executing model could not view images):
high contrast, non-uniform encoder bands, different outputs of the four decoders and of the eight
prior draws.

## 6. Step 3 — full run (about 2 hours, almost all of it decoding)

```powershell
uv run --with nbclient --with ipykernel python <tools>\run_notebook.py notebooks\vae_baseline_fewshot_tsne.ipynb <repo>\notebooks <work>\full_run1.log
```

Run it as a background process and disable sleep (`run_notebook.py` already calls
`SetThreadExecutionState`). The notebook makes **one** export pass over the labelled calibration clips
followed by every validation clip — 10 805 clips, each decoded once and encoded by all four encoders —
and then analyses. Measured on the main computer (RTX 5090) on 2026-12-07: 0.59–0.62 s per clip, the
pass 107.1 min, the analysis 2 min 8 s, 109.4 min in total (the eight passes of the laptop build would
have cost about 5.4 h here).

Progress indicators:

* the log: `[export] 10805 clips x 16 windows x 4 encoders ...`, then a line every 200 clips
  (`    200/10805 clips, 2.0 min, 0.61 s/clip`), then `[done]   export in 107.1 min`;
* `runs/vae-baseline-fewshot-tsne/embeddings/manifest.json` appears when the pass completes (written
  last and atomically).

If the run is interrupted, start the same command again: an interrupted pass leaves no manifest and is
repeated from its start (no partial resume); a completed one prints `[skip]` and is not repeated. The
pass halves `EXPORT_BATCH_SIZE` by itself on a CUDA out-of-memory error.

Pass criteria: log ends with `failed=None`; no `error` output in the notebook; after the export the log
shows exactly these analysis lines (among others):

```
export order check passed: exported and freshly encoded posteriors agree
calibration and validation clips share neither a clip nor a patient
the calibration / validation partition follows the split manifests
validation: 1236 labelled in 20 classes, 2197 `other`, 2263 low-confidence / unannotated
k =   1: 20 classes,   20 support clips, 1236 queries; dropped: psax_apex (no validation clips), a2c_lvocc_s (no validation clips)
k =   2: 19 classes,   38 support clips, 1234 queries; dropped: psax_apex (no validation clips), a2c_lvocc_s (no validation clips), a3c_lvocc_s (1 calibration clip < k)
k = all: 20 classes, 5108 support clips, 1236 queries; dropped: psax_apex (no validation clips), a2c_lvocc_s (no validation clips)
reference set: 5109 labelled calibration clips, 21 classes, perplexity 30
```

and the files exist: `artifacts/paper/tables/vae_fewshot_prototype.csv`, `vae_fewshot_accuracy.csv`,
`vae_fewshot_macro_f1.csv`, `vae_fewshot_per_class.csv`; `artifacts/paper/figures/`
`vae_fewshot_metrics_vs_k.png`, `vae_fewshot_confusion_matrices.png`, `vae_latent_tsne.png`,
`vae_latent_interpolation.png`, `vae_reconstructions.png`, `vae_prior_samples.png`.

Expected warnings in the outputs: `1 'val' entries skipped (1 missing)`, `IProgress not found`, and two
`INTERP_CLIPS[...] is empty -> using the most confident ... validation clip` warnings (the user has not
chosen the interpolation pair yet; the fallback is the intended behaviour). On the full data neither
`no COMPLETE marker` (all four runs are complete on the main computer) nor `not monotonic in k` may
appear.

## 7. Step 4 — reproducibility (about 3 minutes with the cached export)

```powershell
New-Item -ItemType Directory -Force <work>\run1_tables | Out-Null
Copy-Item artifacts\paper\tables\*.csv <work>\run1_tables\
Get-FileHash artifacts\paper\tables\*.csv | Export-Csv <work>\hashes_run1.csv -NoTypeInformation
uv run --with nbclient --with ipykernel python <tools>\run_notebook.py notebooks\vae_baseline_fewshot_tsne.ipynb <repo>\notebooks <work>\full_run2.log
Get-FileHash artifacts\paper\tables\*.csv | Export-Csv <work>\hashes_run2.csv -NoTypeInformation
Compare-Object (Import-Csv <work>\hashes_run1.csv) (Import-Csv <work>\hashes_run2.csv) -Property Hash, Path   # empty
```

The second run executes everything in a fresh kernel, skips the export pass through its manifest (one
`[skip]` line; 2.4 min measured on 2026-12-08) and must produce byte-identical CSVs — it did: all four
files. The t-SNE and few-shot self-checks are assertions inside the notebook (`self-checks passed`,
`t-SNE reproducibility check passed`); they must pass again.

Finally run `summarize_nb.py` on the notebook: `FAILED` means an `error` output, a broken execution
count sequence, or an identifier pattern (eight-digit subject ids, `M…` study ids) in some output.

## 8. Step 5 — section 9, then report

Done on 2026-12-08: the cell `conclusions` is the last cell of the notebook. It follows the six points
below and adds the limitation that the calibration part is not held-out data. To rewrite it, edit the
markdown file and run the script again — it replaces the cell and leaves the code outputs untouched.

Write `## 9. Conclusions and limitations` **from the saved tables** — no placeholders, no numbers you
did not read from `artifacts/paper/tables/*.csv` or the notebook outputs, no identifiers. English, like
the rest of the notebook. Suggested content:

1. Few-shot: rank of the four encoders at each k for accuracy and macro-F1 (rule A), and whether the
   order is stable; the k at which each encoder saturates; `k = all` with its bootstrap intervals
   (overlapping intervals mean "not distinguishable", say so).
2. Rule A versus rule B: where the scaled distance helps and where it hurts; B is defined from k = 2 and
   can never predict `a3c_lvocc_s` at `k = all` (one calibration clip, zero scale) — check the per-class
   table before judging B.
3. Per class (`vae_fewshot_per_class.csv`, confusion matrices): the easiest and hardest classes, the
   typical confusions, and whether they are plausible view similarities.
4. t-SNE (qualitative only): class separation per encoder, where `other` and low-confidence clips land,
   whether validation points sit inside the training contours. Distances and cluster sizes in a t-SNE
   plot are not evidence.
5. Interpolation and what the VAE learned: smoothness of the a4c → a2c path per decoder, quality of
   reconstructions and prior samples next to `val_active_dims` (121/128, 127/128, 119/128 and 67/128 for
   resnet18, mobilenetv4_conv_s, efficientnet_b0 and mobilevit_s at their best epochs 243, 241, 247, 247).
6. Limitations, at least: ECHOVIEW labels are classifier outputs above 0.9, not manual annotations; the
   class set (22 raw keys without `other`, `a5c`/`rvinf`/`suprasternal` included) differs from the
   paper's nine designated views, and nothing here is comparable with `val_proto_acc` of Table 4
   (window level, 17 classes, centres from the same monitoring subset); clips are scored, not windows or
   patients, with only 90 validation patients; the corpus lacks one annotated validation clip; the
   interpolation pair is the fallback (most confident clips) because `INTERP_CLIPS` is empty.

Append the cell with `insert_conclusions.py` (adds it as the last cell; code outputs stay untouched):

```powershell
uv run --with nbformat python <tools>\insert_conclusions.py notebooks\vae_baseline_fewshot_tsne.ipynb <work>\conclusions.md
```

Report to the user: timings of the export pass and of the analysis, the smoke-test result, the
byte-identity result, the headline numbers (k = all and k = 5 for every encoder and rule), anything
that deviated from this handover, and the open items (the user may fill `INTERP_CLIPS` and re-run —
one execution of about 3 minutes with the cached export; the notebook, `pyproject.toml`, `uv.lock`,
`artifacts/paper/` and this note are ready to commit).

## 9. Helper scripts (save them outside the repository)

### `make_smoke.py`

```python
"""Smoke copy of the notebook: same cells, small subsets, outputs redirected to a work directory.

    python make_smoke.py <repo>/notebooks/vae_baseline_fewshot_tsne.ipynb <workdir>/smoke.ipynb
"""

import json
import sys
from pathlib import Path

source, target = Path(sys.argv[1]), Path(sys.argv[2])
work = target.parent
nb = json.loads(source.read_text(encoding="utf-8"))


def replace_in(cell_id, old, new):
    cell = next(c for c in nb["cells"] if c["id"] == cell_id)
    src = "".join(cell["source"])
    assert src.count(old) == 1, (cell_id, old)
    cell["source"] = src.replace(old, new).splitlines(keepends=True)


def to_path(name):
    return f"Path({str(work / name)!r})"


replace_in(
    "config",
    'EXPORT_ROOT = REPO_ROOT / "runs/vae-baseline-fewshot-tsne/embeddings"  # gitignored (patient ids)',
    f"EXPORT_ROOT = {to_path('embeddings')}",
)
replace_in("config", 'TABLES_DIR = REPO_ROOT / "artifacts/paper/tables"', f"TABLES_DIR = {to_path('tables')}")
replace_in("config", 'FIGURES_DIR = REPO_ROOT / "artifacts/paper/figures"', f"FIGURES_DIR = {to_path('figures')}")
replace_in("config", "N_REPEATS = 100", "N_REPEATS = 8")
replace_in("config", "BOOTSTRAP_REPEATS, BOOTSTRAP_ALPHA = 2000, 0.05", "BOOTSTRAP_REPEATS, BOOTSTRAP_ALPHA = 64, 0.05")

entries = next(c for c in nb["cells"] if c["id"] == "entries")
entries["source"] += [
    "\n",
    "# --- smoke subset ---\n",
    "_rng = np.random.default_rng(123)\n",
    "calib_entries = [calib_entries[i] for i in np.sort(_rng.choice(len(calib_entries), 150, replace=False))]\n",
    "_a2c = [i for i, e in enumerate(val_entries) if is_labelled(e) and e['view'] == 'a2c']\n",
    "_a4c = [i for i, e in enumerate(val_entries) if is_labelled(e) and e['view'] == 'a4c'][:12]\n",
    "_rest = list(np.sort(_rng.choice(len(val_entries), 170, replace=False)))\n",
    "val_entries = [val_entries[i] for i in sorted(set(_a2c) | set(_a4c) | set(_rest))]\n",
]
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", target)
```

### `run_notebook.py`

```python
"""Execute a notebook top to bottom with nbclient and store it with its outputs.

    uv run --with nbclient --with ipykernel python run_notebook.py <notebook.ipynb> <kernel cwd> <log>

Cell starts / ends and the streamed stdout of every cell go to the log in real time.
"""

import ctypes
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

if sys.platform == "win32":  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no system sleep while this runs
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

nb_path, kernel_cwd, log_path = (Path(arg).resolve() for arg in sys.argv[1:4])
log = open(log_path, "a", encoding="utf-8")


def note(message):
    log.write(f"{time.strftime('%H:%M:%S')} {message}\n")
    log.flush()


process_message = NotebookClient.process_message


def logging_process_message(self, msg, cell, cell_index):
    if msg["msg_type"] == "stream":
        log.write(msg["content"]["text"])
        log.flush()
    return process_message(self, msg, cell, cell_index)


NotebookClient.process_message = logging_process_message
nb = nbformat.read(nb_path, as_version=4)
client = NotebookClient(
    nb,
    timeout=None,
    kernel_name="python3",
    resources={"metadata": {"path": str(kernel_cwd)}},
    on_cell_start=lambda cell, cell_index: note(f"--> cell {cell_index} [{cell.cell_type}] {cell.get('id')}"),
    on_cell_complete=lambda cell, cell_index: note(f"<-- cell {cell_index} [{cell.cell_type}] {cell.get('id')}"),
)
started, failed = time.time(), None
try:
    client.execute()
except Exception as error:  # the notebook is stored with the traceback either way
    failed = repr(error)[:2000]
finally:
    nbformat.write(nb, nb_path)
    note(f"=== finished in {(time.time() - started) / 60:.1f} min; failed={failed}")
    print(f"finished in {(time.time() - started) / 60:.1f} min; failed={failed}")
sys.exit(1 if failed else 0)
```

The equivalent without the script (no live log):
`uv run --with nbclient --with ipykernel --with nbconvert python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\vae_baseline_fewshot_tsne.ipynb`,
or "Run All" in VS Code / Jupyter followed by saving the notebook.

### `insert_conclusions.py`

```python
"""Append (or replace) the conclusions markdown cell of an executed notebook.

    uv run --with nbformat python insert_conclusions.py <notebook.ipynb> <conclusions.md>
"""

import sys
from pathlib import Path

import nbformat

nb_path, md_path = Path(sys.argv[1]), Path(sys.argv[2])
nb = nbformat.read(nb_path, as_version=4)
cell = nbformat.v4.new_markdown_cell(md_path.read_text(encoding="utf-8").strip("\n") + "\n")
cell["id"] = "conclusions"
rest = [c for c in nb.cells if c.get("id") != "conclusions"]
assert all(c["cell_type"] != "markdown" or not "".join(c["source"]).startswith("## 9.") for c in rest)
nb.cells = rest + [cell]
nbformat.write(nb, nb_path)
print(f"{nb_path}: {len(nb.cells)} cells, conclusions cell appended")
```

### `summarize_nb.py`

```python
"""Check an executed notebook: outputs per cell, errors, execution counts, identifier scan.

    uv run python summarize_nb.py <notebook.ipynb>
"""

import json
import re
import sys

nb = json.load(open(sys.argv[1], encoding="utf-8"))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
ok = True
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    kinds = sorted({o["output_type"] for o in c["outputs"]})
    print(f"cell {i:2d} {c['id']:20s} exec={c['execution_count']} outputs={len(c['outputs'])} {kinds}")
    for o in c["outputs"]:
        if o["output_type"] == "error":
            ok = False
            print("   [error]", o["ename"], o["evalue"])
        if o["output_type"] == "stream" and o["name"] == "stderr":
            print("   [stderr]", "".join(o["text"]).strip().replace("\n", " | ")[:300])
counts = [c["execution_count"] for c in code]
print("execution counts are 1..N:", counts == list(range(1, len(code) + 1)))
ok &= counts == list(range(1, len(code) + 1))
text = "".join("".join(o.get("text", "")) for c in code for o in c["outputs"])
text += "".join("".join(o["data"].get("text/plain", "")) for c in code for o in c["outputs"] if "data" in o)
subjects, studies = re.findall(r"\b1\d{7}\b", text), re.findall(r"M[0-9a-f]{12,}", text)
print("identifier scan of outputs: subject-like", len(subjects), "| study-like", len(studies))
ok &= not subjects and not studies
print("sections:", [m.group(1) for c in nb["cells"] if c["cell_type"] == "markdown"
                    for m in [re.match(r"## (\d)\.", "".join(c["source"]))] if m])
print("SUMMARY", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
```

## 10. Facts about the notebook you may need when something looks odd

* Cell ids in order: `title, setup, config-md, config, data-md, data, class-sizes, entries, export-md,
  models, export-helpers, export, export-checks, fewshot-md, fewshot-protocol, fewshot-run, fewshot-all,
  fewshot-tables, fewshot-figure, confusion-figure, tsne-md, tsne-setup, tsne-fit, tsne-figure,
  interp-md, interp-pair, interp-figure, learned-md, reconstructions, prior-samples, conclusions`.
* Vocabulary: the labelled clips of the train split are the **calibration part** (`calib_entries`,
  `X_calib`, `y_calib`, `calib_clips`, `calib_idx_by_class`, `tsne_xy[name]["calibration"]`); the
  validation part keeps `val_*` and `tsne_xy[name]["val"]`. The columns of `class_sizes` are
  `calibration` / `validation` (+ `calibration (task)` / `validation (task)`).
* The t-SNE parameter dict is called `TSNE_FIT` (the plan sketched `TSNE`): the name `TSNE` is the
  imported openTSNE class.
* openTSNE 1.0.4: `TSNE(...).fit(X)` returns a `TSNEEmbedding`; `transform()` recentres the reference
  embedding in place, so the notebook copies the calibration coordinates only after `transform()`.
* Rule B at `k = all`: `a3c_lvocc_s` has a single calibration clip, hence zero class scale; its scaled
  distance is treated as infinite (never predicted) and its two validation clips count as errors for
  rule B. This is documented in the section 5 text.
* The class-size table is compared with the counts of the task statement; a mismatch is only a warning.
* Peak GPU memory of one export batch (8 clips = 384 frames of 224²) is the largest of the four
  encoders, which run one after another on every batch: 6.1 GB (mobilevit_s; 4.9 GB efficientnet_b0,
  2.8 GB resnet18, 1.5 GB mobilenetv4_conv_s). The result arrays of the whole pass stay in RAM
  (8 x 266 MB).
* The export pass is identified by one `embeddings/manifest.json` (`format` 2: per encoder the run,
  checkpoint size / mtime / epoch; windows, k, size, clip count, hash of the clip list). The cache
  carries no split names: the first 5 109 clips of every file are the calibration part, and the
  boundary is applied in memory. Changing `WINDOWS_PER_CLIP`, the clip lists or a checkpoint
  invalidates the manifest; changing `EXPORT_BATCH_SIZE` does not.
* The VAE objective is masked L1 + SSIM inside the eroded ultrasound sector (`train.py`): outside the
  sector the decoders output unconstrained bright content, so reconstructions must not be compared
  with the inputs pixel by pixel over the whole frame.

## 11. What was done (2026-12-07 / 08, main computer)

Followed `.kilo/plans/1796665957239-vae-fewshot-tsne-calibration-single-export.md`.

1. Notebook changes before any execution: the calibration vocabulary (section 1); the cells
   `export-train` + `export-val` merged into `export` (two lines); `export-helpers` gained
   `export_manifest`, `export_all`, `export_index` and `ensure_export` (a notebook-local mirror of
   `export_embeddings`: float32, cuDNN autotuning off, `INDEX_SCHEMA`, manifest written last and
   atomically); `export-checks` separates the two parts in memory (`n_calib = 5109`), checks the export
   order at both ends of the merged file and asserts that the partition follows the split manifests.
   No protocol constant changed.
2. Static checks: `ruff check --select E,F,B,I` clean on the notebook (one line-length finding was fixed
   before the execution), `ruff check src tests` clean, pytest 168 passed.
3. Smoke test: 386 clips, run 1 4.5 min, run 2 0.6 min with the single `[skip]` line; all expected
   lines and warnings of section 5.
4. Full run 1: 109.4 min (export 107.1 min at 0.59–0.62 s per clip, analysis 2 min 8 s), `failed=None`.
5. Reproducibility: run 2 in a fresh kernel 2.4 min, one `[skip]` line, all four CSVs byte-identical;
   `summarize_nb.py` printed `SUMMARY OK` (22 code cells, counts 1..22, no identifiers).
6. Section 9 written from the tables and inserted with `insert_conclusions.py`.

Deviations from the older text of this note:

* Scratch directories: `C:\Users\<user>\AppData\Local\Temp\vae-fewshot-tsne\tools` and `...\work`
  (`Temp\kilo` is blocked by a permission rule on the main computer). Helper scripts as in section 9,
  plus `apply_edits.py` (the notebook edit; every replacement asserted) and the scratch analyses
  `dump_outputs.py`, `figure_descriptors.py`, `recon_masked.py`, `audit_numbers.py`.
* The executing model could not view images. The smoke figures were judged from image statistics; for
  section 9 the figures were read numerically: the k = all tables were recomputed from the export cache
  and matched `vae_fewshot_per_class.csv` exactly, the t-SNE was refitted with the notebook's seeds and
  reproduced the printed KL divergences, and the reconstructions were measured inside the sector mask
  with the training's own masked L1 / SSIM. A human glance at the six figures is still recommended.
* Headline numbers (accuracy, rule A / rule B; macro-F1 in brackets):
  k = 5 — resnet18 0.506 / 0.329 (0.452 / 0.299), mobilenetv4_conv_s 0.469 / 0.302 (0.425 / 0.270),
  efficientnet_b0 0.516 / 0.308 (0.469 / 0.286), mobilevit_s 0.520 / 0.356 (0.468 / 0.325);
  k = all — resnet18 0.705 / 0.694 (0.587 / 0.588), mobilenetv4_conv_s 0.718 / 0.631 (0.600 / 0.549),
  efficientnet_b0 0.769 / 0.661 (0.644 / 0.578), mobilevit_s 0.713 / 0.677 (0.596 / 0.578).

Open items: `INTERP_CLIPS` is still empty (the fallback pair was used); filling it costs one
re-execution of about 3 minutes with the cached export and a fresh look at section 9. Nothing is
committed; the notebook, `artifacts/paper/` and this note are ready to commit on request.
