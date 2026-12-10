# Handover: run the CAMEO OOD test of the VAE latent space (`notebooks/vae_cameo_ood_fewshot_tsne.ipynb`)

**Status 2026-12-10: executed on the full data on this machine — section 12 documents the run.** Run 1
finished `failed=None` in 28.1 min, the analysis proved reproducible (byte-identical tables, one
`[skip]` line on the second run) and section 7 is written from the real tables. Sections 1–11 are the
build record of 2026-12-08 kept as the runbook for a re-execution. The executed notebook, the
`vae_cameo_*` tables and figures under `artifacts/paper/` and the section 12 addition are not
committed unless the user asks for it.

## 1. Goal

Execute `notebooks/vae_cameo_ood_fewshot_tsne.ipynb` on the full CAMEO corpus, write its conclusions
section from the real tables, prove that the analysis is reproducible, and report. The notebook is the
CAMEO counterpart of `vae_baseline_fewshot_tsne.ipynb` (in-distribution, MIMIC-IV-ECHO): few-shot
classification by prototypes and a t-SNE map of the latent space for the four trained regime-(a) runs
(`full-d3-{resnet18, mobilenetv4_conv_s, efficientnet_b0, mobilevit_s}`), on a corpus none of them has
seen a clip of. It contains inference, evaluation and plotting only.

One rule runs through it: **the calibration / test boundary is the official subject split of CAMEO**
(`configs/cameo/split.csv`, converted from `CAMEO_Train_Test_Split.txt`). Calibration clips (the 80
training subjects) alone fit the prototypes, the t-SNE embedding and the contours; test clips (the 20
testing subjects) alone are scored and projected.

Background documents, when present on the machine:

* `docs/tasks/vae_baseline_fewshot_tsne.md` — the task statement of the in-distribution notebook
  (protocol constants: k, repeats, bootstrap, t-SNE parameters), reused here unchanged;
* `.kilo/plans/1796724762764-cameo-ood-fewshot-tsne.md` — the approved plan (gitignored; optional,
  everything needed is repeated here);
* `notes/vae_baseline_fewshot_tsne_handover.md` — the runbook of the in-distribution notebook.

## 2. State

| Item | State (2026-12-10) |
| --- | --- |
| `notebooks/vae_cameo_ood_fewshot_tsne.ipynb` | executed build, 25 cells (7 markdown, 18 code), nbformat 4.5; outputs = full run 2, execution counts 1..18, sections 1–7 complete; an uncommitted change of the committed unexecuted build `dd13e43` |
| `configs/cameo/split.csv`, `configs/cameo/manifest.csv` | committed in `11efdee` (branch `init-repo`, **not pushed**): 100 split rows (80 training / 20 testing subjects), 900 manifest rows |
| `src/echocg_osc/cameo.py`, `tests/test_cameo.py`, `README.md` | committed in `11efdee`: `load_official_split`, `convert_split_txt`, `write_cameo_artifacts`, `OFFICIAL_SECTIONS`, `MANIFEST_COLUMNS`, seven new tests |
| `pyproject.toml`, `uv.lock` | unchanged (pandas, pydicom, pylibjpeg, openTSNE were already dependencies) |
| `uv run pytest` | 175 passed (168 before this task) |
| `uv run ruff check src tests` | All checks passed |
| `uv run ruff format --check src tests` | `src/echocg_osc/splits.py` reported by ruff 0.17.6 — a drift that predates this work (file untouched); leave it alone |
| `runs/vae-cameo-ood-fewshot-tsne/embeddings/` | the export cache of the full run: `manifest.json` and, per encoder, `clips_mu.npy`, `clips_logvar.npy` (`[14 400, 3, 128]` float32), `clips_index.parquet` — about 180 MB, gitignored. Keep it: it makes every re-execution skip the pass. The MIMIC export cache `runs/vae-baseline-fewshot-tsne/` is never touched |
| `artifacts/paper/` | `tables/vae_cameo_fewshot_{prototype,accuracy,macro_f1,per_class}.csv` and `figures/vae_cameo_{fewshot_metrics_vs_k,fewshot_confusion_matrices,latent_tsne}.png` — untracked, ready to commit |
| `.env` | `DATASET_CAMEO_PATH=D:\Datasets\EchoCG\CAMEO\CAMEO` (gitignored). On 2026-12-10 the dataset had moved one level deeper (the archive was re-extracted as `<...>\CAMEO\CAMEO\001..100`); the root must be the folder that directly holds the subject folders, and the committed manifest then passes the `data` cell unchanged |
| `runs/full-d3-mobilevit_s` | has `checkpoints/best.pt` but **no `COMPLETE` marker on this machine**; the notebook warns and uses `best.pt` |

What was verified on the build machine:

* the artifacts generated from the real distribution without a single warning, and a regeneration into
  another directory is byte-identical; `cameo.build_datalist` gives 720 training / 180 testing entries
  with `skipped == 0` from them;
* every DICOM of the corpus (900 files) is JPEG Baseline (Process 1), `YBR_FULL_422`, 8 bits,
  3 samples per pixel, 708 x 1016; `NumberOfFrames` min 65, median 153, max 876 — no clip is shorter
  than 48 frames, so the fastest decode path applies and no window is ever repeated;
* the export chain on four calibration clips: `(48, 224, 224)` float32 in [0, 1], 0.74 s per clip on
  the CPU (first call included);
* the static checks of section 11 (nbformat, ruff per cell and on the concatenated module, verbatim
  function bodies, identifiers, output names);
* every cell executed end to end on a real 15-subject subset (135 clips) in a Jupyter kernel, three
  times (section 11).

Known harmless findings you will meet:

* `tqdm ... IProgress not found` in the first cell: no ipywidgets in the environment.
* On a machine where `full-d3-mobilevit_s` lacks its `COMPLETE` marker (the build machine does):
  `UserWarning: full-d3-mobilevit_s: no COMPLETE marker ...` in the `models` cell. Expected.
* On the smoke copy only: `calibration class sizes differ from the official split ...` and the same
  for `test` in the `class-sizes` cell (the subset holds 12 / 3 clips per class; 80 / 20 are
  expected). On the full data this warning must not appear.
* `out of GPU memory -> retrying with batch_size=4` can appear on a small GPU; it is not a stop signal
  (the batch size does not change the exported values, and the order check of the next cell verifies
  them). It did not appear on the 8 GB RTX 4060 Laptop of the build machine.

## 3. Hard rules

1. **Do not relaunch training under the name `full-d3-mobilevit_s`** (or any `full-d3-*` name):
   `RunPaths.create` deletes `checkpoints/` of a run that has no `COMPLETE` marker. The notebook only
   warns and uses `best.pt`.
2. **Do not edit `src/` or `tests/` for the notebook.** The export pass mirrors
   `echocg_osc.export.export_embeddings` (same chain, flags and index columns) with a notebook-local
   loop over the four encoders. The two CAMEO artifacts are regenerated only through
   `cameo.write_cameo_artifacts`, never edited by hand.
3. CAMEO carries no data use agreement, but **do not print the `.info` files** (diagnosis, EF, age,
   body surface area per subject) and keep `summarize_nb.py` in the procedure: its identifier scan
   looks for MIMIC ids and is vacuous here, which is the intended result.
4. **Do not edit the notebook while it is executing**, and do not change any code cell after the full
   run without executing the whole notebook again (outputs must belong to the code next to them).
5. `num_workers=0` is mandatory (Windows). Do not "speed up" the export with DataLoader workers.
6. Keep Jupyter tooling out of `pyproject.toml`: `nbclient`, `ipykernel` and `nbformat` are used through
   `uv run --with ...` (an ephemeral overlay of the project environment).
7. **Do not commit** the notebook, `artifacts/paper/` or this note, and do not push `11efdee`, unless
   the user asks for it.

## 4. Step 1 — environment (10 minutes)

The library, the tests, the README and the two CSV artifacts travel with commit `11efdee`; the notebook
and this note travel as files. The data is the official distribution: `<root>/001..100/<View>/*.dcm`
with the nine view folders `A2C, A3C, A4C, PLAX, PSAX-Aortic, PSAX-Apical, PSAX-Mitral,
PSAX-Papillary, S4C`, plus `CAMEO_Train_Test_Split.txt` next to it. Then:

```powershell
uv sync
uv run pytest                                   # 175 passed
uv run ruff check src tests                     # All checks passed!
# .env: DATASET_CAMEO_PATH=<CAMEO root>          (the key is listed empty in .env.template)
uv run python -c "from echocg_osc import cameo; print(cameo.load_split_csv('configs/cameo/split.csv'))"
```

The last line must print 80 training and these 20 testing subjects: 005 008 015 018 025 027 028 029 030
031 032 033 041 071 074 075 076 077 078 079. The notebook itself stops (assertion in its `data` cell)
when the local split or the local tree differs from the committed manifest.

Regenerate the artifacts only after a new download or a changed official split file (deterministic: an
unchanged tree gives byte-identical files; a split subject without a folder or an unreadable DICOM
raises and writes nothing):

```powershell
uv run python -c "from echocg_osc.cameo import write_cameo_artifacts; print(write_cameo_artifacts(r'<root>', r'<CAMEO_Train_Test_Split.txt>', 'configs/cameo'))"
```

No output on stderr is expected; a `warning:` line names a local deviation from the official
distribution (an unlisted subject folder, a listed view folder without a DICOM, several DICOMs in one
view folder).

Put the helper scripts of section 9 into a scratch directory outside the repository (`<tools>`
below); create `<work>` for logs and scratch outputs. On the build machine both are under
`C:\Users\siniz\AppData\Local\Temp\kilo\cameo-ood\` (`tools\`, `work\smoke\`) and can be deleted.

## 5. Step 2 — smoke test on a small subset (about 5 minutes, GPU + data needed)

Purpose: exercise every code path of the real notebook on real data before paying for the full run.
`make_smoke.py` writes a copy of the notebook in which the three output paths point to `<work>`, the
repeat counts are reduced (`N_REPEATS = 8`, bootstrap 64, `K_SHOTS = (1, 2, 5, "all")`) and the clip
lists are subsampled to 12 training + 3 testing subjects (135 clips) at the end of the `entries` cell.
Everything else is byte-identical.

```powershell
python <tools>\make_smoke.py notebooks\vae_cameo_ood_fewshot_tsne.ipynb <work>\smoke\smoke.ipynb
uv run --with nbclient --with ipykernel python <tools>\run_notebook.py <work>\smoke\smoke.ipynb <repo>\notebooks <work>\smoke\run1.log
```

Pass criteria: the log ends with `failed=None`; it contains `export order check passed`,
`calibration and test clips share neither a clip nor a patient`,
`the calibration / test partition follows the official split`, `self-checks passed`, `t-SNE
reproducibility check passed: 108 points`, four `saved ...tables\vae_cameo_fewshot_*.csv` lines and
three `saved ...figures\vae_cameo_*.png` lines. On the subset the printed counts read 27 queries, 108
support clips at `k = all`, 108 reference clips and `patient bootstrap: 3 patients, 27 query clips, 64
resamples`. Measured on the build machine (RTX 4060 Laptop, 8 GB): 4.1 min, the export pass 3.2 min
for 135 clips (about 1.4 s per clip, batch 8, no out-of-memory retry).

Run the same command a second time (`run2.log`): the single line `[skip]   embeddings already exported:
135 clips x 4 encoders` proves that the manifest mechanism works and the analysis is fast without the
pass (0.8 min measured). A third run gave four CSVs byte-identical to the second.

`uv run python <tools>\summarize_nb.py <work>\smoke\smoke.ipynb` must end with `SUMMARY OK`
(execution counts 1..18, no error output; the stderr outputs are exactly the expected warnings above).

Open the three PNGs once: the t-SNE figure shows small translucent calibration points and large
dark-edged test points in nine colours with class contours, the confusion matrices have nine rows and
columns, and the metrics figure has rule B starting at k = 2. **The numbers of the smoke copy are not
results** (15 subjects) and are not to be reported.

## 6. Step 3 — full run (28.1 min measured on this machine's GPU, most of it decoding)

```powershell
uv run --with nbclient --with ipykernel python <tools>\run_notebook.py notebooks\vae_cameo_ood_fewshot_tsne.ipynb <repo>\notebooks <work>\full_run1.log
```

Measured: 28.1 min in all, the export pass 26.5 min (900 clips at about 1.76 s per clip on the RTX 4060
Laptop, 8 GB, batch 8, no out-of-memory retry); the analysis after the cache takes 1.5 min. Without a
GPU the export runs on the CPU and takes considerably longer. Expected lines of the
full run, as produced by run 1:

```text
official split: 80 training / 20 testing subjects
clips: 900 in the manifest = 900 DICOMs on disk, 9 protocol views
frames per clip: min 65, median 153, max 876
calibration part: 720 clips of 80 subjects, 9 classes
test part: 180 clips of 20 subjects, 9 classes
clips: calibration 720, test 180, in 9 classes
clips with fewer than 48 frames: 0 (0 repeated)
[export] 900 clips x 16 windows x 4 encoders ...
[done]   export in 26.5 min
export order check passed: exported and freshly encoded posteriors agree
calibration and test clips share neither a clip nor a patient
the calibration / test partition follows the official split
clip embeddings: {'resnet18': (720, 128), 'mobilenetv4_conv_s': (720, 128), 'efficientnet_b0': (720, 128), 'mobilevit_s': (720, 128)}
labels: calibration 720 clips in 9 classes, test 180 clips in 9 classes
k =   1:  9 classes,    9 support clips, 180 queries
k =   2:  9 classes,   18 support clips, 180 queries
k =   5:  9 classes,   45 support clips, 180 queries
k =  10:  9 classes,   90 support clips, 180 queries
k =  20:  9 classes,  180 support clips, 180 queries
k = all:  9 classes,  720 support clips, 180 queries
self-checks passed: identical support sets for every encoder (one shared draw per repeat), k distinct subjects per support
3608 evaluations in 11s
patient bootstrap: 20 patients, 180 query clips, 2000 resamples
reference set: 720 labelled calibration clips, 9 classes, perplexity 30
t-SNE reproducibility check passed: 300 points fitted twice, identical coordinates
```

followed by four `saved ...tables\vae_cameo_fewshot_{prototype,accuracy,macro_f1,per_class}.csv` lines,
three `saved ...figures\vae_cameo_{fewshot_metrics_vs_k,fewshot_confusion_matrices,latent_tsne}.png`
lines and four `KL divergence` lines.

Stop signals: an `AssertionError` in the `data` cell (the local split, manifest or tree differs —
compare with section 4, do not bypass the guards), any `error` output in the stored notebook
(`summarize_nb.py` reports them), a class-size warning on the full data.

## 7. Step 4 — reproducibility (about 3 minutes with the cached export)

Run the same command again into `full_run2.log`: one `[skip]   embeddings already exported: 900 clips
x 4 encoders` line, `failed=None`, and the four CSVs byte-identical to the first run:

```powershell
Get-ChildItem artifacts\paper\tables\vae_cameo_fewshot_*.csv | Get-FileHash   # before and after
uv run python <tools>\summarize_nb.py notebooks\vae_cameo_ood_fewshot_tsne.ipynb
```

`summarize_nb.py` must end with `SUMMARY OK`: execution counts 1..18, no error output, no identifier
in any output.

## 8. Step 5 — section 7, then report

Write the conclusions into `<work>\conclusions.md` starting with the line
`## 7. Conclusions and limitations` (this notebook has seven sections; its `conclusions` cell is a
placeholder that states only number-independent limitations and is replaced entirely). Then:

```powershell
uv run --with nbformat python <tools>\insert_conclusions.py notebooks\vae_cameo_ood_fewshot_tsne.ipynb <work>\conclusions.md
uv run python <tools>\summarize_nb.py notebooks\vae_cameo_ood_fewshot_tsne.ipynb
```

`insert_conclusions.py` is the script of the in-distribution handover, verbatim: it replaces the cell
with id `conclusions`; its guard against a second `## 9.` section never fires here.

Read, and report with the numbers taken from the tables only:

1. Few-shot (`vae_cameo_fewshot_accuracy.csv`, `..._macro_f1.csv`): rank of the four encoders at each k
   for accuracy and macro-F1 under rule A, and how far the curves are above chance (1/9 = 0.111).
2. Rule A against rule B: where the scaled distance helps and where it hurts (B is defined from k = 2).
3. `k = all` (`..._prototype.csv`, `..._per_class.csv`, `vae_cameo_fewshot_confusion_matrices.png`):
   accuracy and macro-F1 with their 95% patient-bootstrap intervals; the easiest and hardest classes;
   confusions inside the PSAX family (`psax_apical`, `psax_aortic`, `psax_mitral`, `psax_papillary`)
   and between the apical views; `psax_apical`, a class that had no labelled clip in MIMIC-IV-ECHO.
4. t-SNE (`vae_cameo_latent_tsne.png`, qualitative only): class separation per encoder, where the
   projected test clips land relative to the calibration contours.
5. Limitations, at least: protocol labels assigned by the dataset authors; closed set of nine classes
   under domain shift; 20 testing subjects behind every interval; not comparable with
   `vae_baseline_fewshot_tsne.ipynb` (22 raw ECHOVIEW keys, 5 109 calibration clips in 21 classes) nor
   with `val_proto_acc` in Table 4 (window level, 17 classes, centres from the same monitoring subset).

## 9. Helper scripts (save them outside the repository)

### `make_smoke.py`

```python
"""Smoke copy of the CAMEO notebook: same cells, a small subset, outputs redirected to a work directory.

    python make_smoke.py <repo>/notebooks/vae_cameo_ood_fewshot_tsne.ipynb <workdir>/smoke.ipynb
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


replace_in("config", 'REPO_ROOT / "runs/vae-cameo-ood-fewshot-tsne/embeddings"', f"{to_path('embeddings')}")
replace_in("config", 'TABLES_DIR = REPO_ROOT / "artifacts/paper/tables"', f"TABLES_DIR = {to_path('tables')}")
replace_in("config", 'FIGURES_DIR = REPO_ROOT / "artifacts/paper/figures"', f"FIGURES_DIR = {to_path('figures')}")
replace_in("config", "N_REPEATS = 100", "N_REPEATS = 8")
replace_in("config", "BOOTSTRAP_REPEATS, BOOTSTRAP_ALPHA = 2000, 0.05", "BOOTSTRAP_REPEATS, BOOTSTRAP_ALPHA = 64, 0.05")
replace_in("config", 'K_SHOTS = (1, 2, 5, 10, 20, "all")', 'K_SHOTS = (1, 2, 5, "all")')

entries = next(c for c in nb["cells"] if c["id"] == "entries")
entries["source"] += [
    "\n",
    "# --- smoke subset: 12 training + 3 testing subjects = 135 clips ---\n",
    "_rng = np.random.default_rng(123)\n",
    "_pick = lambda ids, n: set(_rng.choice(sorted(ids), size=n, replace=False).tolist())\n",
    '_keep = {"train": _pick(split["train"], 12), "test": _pick(split["test"], 3)}\n',
    'calib_entries = [e for e in calib_entries if str(e["subject_id"]) in _keep["train"]]\n',
    'test_entries = [e for e in test_entries if str(e["subject_id"]) in _keep["test"]]\n',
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

## 10. Facts about the notebook and the data you may need when something looks odd

* **Cells** (25): `title, setup, config-md, config, data-md, data, entries, class-sizes, export-md,
  models, export-helpers, export, export-checks, fewshot-md, fewshot-protocol, fewshot-run, fewshot-all,
  fewshot-tables, fewshot-figure, confusion-figure, tsne-md, tsne-setup, tsne-fit, tsne-figure,
  conclusions`. Sections 1–7. Compared with the in-distribution notebook, the cells of interpolation,
  reconstructions and prior samples are absent (by decision), and `entries` precedes `class-sizes` so
  that the class-size table describes the clips that are exported.
* **Artifacts.** `split.csv` (`subject_id,split`) is converted from the official file by
  `cameo.load_official_split` / `cameo.convert_split_txt` (sections `Training set` / `Testing set`,
  case-insensitive; BOM, CRLF, blank lines and the file title tolerated; training subjects first, then
  testing subjects, ids ascending). `manifest.csv`
  (`subject,view,dicom_path,frame_count,split`) is scanned by `cameo.write_cameo_artifacts` from
  `<subject>/<View>/*.dcm`; `dicom_path` is relative with `/`; non-DICOM files (1 800 `_ED` / `_ES`
  PNGs, 22 `Thumbs.db`, 100 `.info`, `diagnosis_abbreviation_list.xlsx`) and view folders outside the
  nine designated views are ignored. `build_datalist` reads both with ids kept as strings (`001`).
* **Line ends.** Both CSVs are written with `\n`. The build machine has `core.autocrlf=true`, so a
  fresh checkout there stores CRLF in the working tree; both readers (the `csv` module, pandas) accept
  either. The SHA-256 of the two CSVs recorded in the export `manifest.json` therefore follows the
  local line ends: on a machine with other line ends the first run exports again instead of skipping.
* **Export.** One pass over 900 clips (calibration first, then test) through the validation chain of
  `cameo.build_dataset` (`cache_rate=0`, lazy reader: 48 frames decoded per access), all four encoders
  per batch; `clips_mu.npy [14 400, 3, 128]` float32 per encoder, about 180 MB in all. The clip
  embedding is the mean of 16 windows x 3 posterior means, float64.
* **Labels.** A CAMEO entry has `label` = index into `cameo.VIEWS` (= `VIEW9` order); the notebook
  asserts that the label equals the view folder of the DICOM path. The export index carries
  `view` = canonical class and `confidence` = NaN (no classifier is involved).
* **Guards** that stop the notebook: the split must equal the official one (`EXPECTED_TEST_SUBJECTS`,
  `EXPECTED_TRAIN_SUBJECTS` = `001`–`100` minus test); the DICOMs on disk must be exactly the manifest;
  one clip per subject and view; no subject in both parts; the four encoders must share the training
  configuration (`data_signature`); the exported posteriors must equal a fresh encoder pass at the
  start of both parts; labels of the index must equal the datalist.
* **Few-shot.** All nine classes are eligible at every k (80 calibration / 20 test clips each). The
  self-check verifies for every repeat that a support holds k distinct subjects. `k = all` uses all 720
  calibration clips; its intervals are a patient bootstrap over the 20 testing subjects (each has all
  nine views, so every resample holds all nine classes).
* **t-SNE.** Fitted on the 720 calibration clips (perplexity 30, exact neighbours, PCA initialisation);
  the 180 test clips are only projected. The palette is the nine non-grey colours of `tab10`.
* **The vocabulary is calibration / test everywhere**; the word "validation" appears only for how the
  runs were trained (monitoring validation ELBO, `val_fraction`), for the `split="val"` chain and for
  `val_proto_acc`, the metric of Table 4 that the conclusions must not be compared with.

## 11. What was done (2026-12-08, build machine)

1. Library: `load_official_split`, `convert_split_txt`, `write_cameo_artifacts` in
   `src/echocg_osc/cameo.py`; seven tests added to `tests/test_cameo.py` (fixture `cameo_official`:
   the official file with BOM, CRLF and lower-case sections, noise files, an `A5C` cine, an unlisted
   subject folder; cases: round trip, deterministic regeneration, partial download, local deviations);
   README (artifact paths and regeneration). `uv run pytest` 175 passed, `uv run ruff check src tests`
   clean; the `ruff format` drift of `splits.py` predates this work and was left alone.
2. Artifacts: generated from `D:\Datasets\EchoCG\CAMEO` with
   `D:\Datasets\EchoCG\CAMEO_Train_Test_Split.txt` without warnings; 100 = 80 + 20 subjects, 900 rows
   (100 per view, 80 / 20 per split), tree == manifest, a regeneration byte-identical, datalists 720 /
   180 with `skipped == 0`. Committed together with the library, the tests and the README as `11efdee`
   (not pushed).
3. Data probe: all 900 DICOMs are JPEG Baseline 8-bit `YBR_FULL_422`, 708 x 1016, 65–876 frames; the
   export chain on four clips gives `(48, 224, 224)` in [0, 1].
4. Notebook: built unexecuted (25 cells). Static checks: nbformat 4.5 valid, unique ids, no outputs;
   `ruff check` with the repository configuration clean on every cell and on the concatenated module;
   22 function and class bodies are verbatim copies of the in-distribution notebook (docstrings
   aside; `eligible_classes` / `queries_of` with the planned `val_idx_by_class` →
   `test_idx_by_class` rename); no `SPLIT_DIR` / `INTERP_` / `ECHOVIEW_KEYS` / `Trainer` /
   `load_checkpoint`; the only `val_` names left are `val_fraction` (training configuration) and
   `val_proto_acc` (prose); four tables and three figures, all named `vae_cameo_*`; the export cache
   goes to the new `runs/vae-cameo-ood-fewshot-tsne/`.
5. Smoke test on a scratch copy (135 clips, RTX 4060 Laptop): run 1 4.1 min `failed=None`, run 2
   0.8 min with the single `[skip]` line, run 3 0.8 min with the four CSVs byte-identical to run 2;
   `summarize_nb.py` → `SUMMARY OK`; the three figures were looked at.
6. Not done, by decision: the full execution (the notebook in the repository has no outputs), the
   conclusions (placeholder cell), any commit of the notebook / `artifacts/paper/` / this note, any
   push.

Where the result departs from the plan's text, and why:

* **Cell order:** `entries` before `class-sizes`. The smoke script subsamples at the end of `entries`,
  as the plan prescribes; with the plan's order the class-size table would be computed before the
  subsampling and the class-size warnings the plan expects on the smoke copy could not appear.
* **Palette:** the nine non-grey colours of `tab10`, not `tab10[:9]` (whose eighth entry is the grey
  reserved for unlabelled clips in the in-distribution figures).
* **`load_official_split`** also raises when one of the two sections is missing and when an id is
  repeated inside one section — a superset of the two errors the plan names.
* **An unlisted subject folder without DICOMs does not warn** (the plan's fixture `sub_04` is such a
  folder and the plan expects no warning there); an unlisted folder with DICOMs enters the manifest
  with an empty split and warns, as specified.
* **Short clips:** the plan says the chain repeats windows below 48 frames; it repeats them below
  `m + k - 1 = 18` frames and merely overlaps them below `m * k = 48`. The notebook counts both and
  warns; on CAMEO both counts are 0.
* **Confusion figure:** colourbar ticks `0, 1, 2, 5, 10, 20` (a class has 20 test clips) and a
  figure size for nine classes; `mass_contour` deduplicates equal contour levels (robustness only).
* **`EXPECTED_TRAIN_SUBJECTS`** is derived (`001`–`100` minus the testing subjects), not typed out.

## 12. Full run (2026-12-10, this machine)

1. **Pre-flight correction.** The dataset had moved one level deeper since the build: the subject
   folders live at `D:\Datasets\EchoCG\CAMEO\CAMEO\001..100` (the archive was re-extracted with its own
   folder; the official `CAMEO_Train_Test_Split.txt` stayed next to it). `DATASET_CAMEO_PATH` in the
   local `.env` was updated to the folder that directly holds the subject folders; every guard of the
   `data` cell then passes against the committed artifacts unchanged (the manifest paths are relative
   to that root). The first attempt with the stale root stopped at the notebook's own guard, as
   designed — nothing was written.
2. **Run 1** (`full_run1.log`): `failed=None` in 28.1 min; the export pass 26.5 min (900 clips at
   1.76 s per clip, batch 8, no out-of-memory retry on the 8 GB RTX 4060 Laptop); every expected line
   of section 6 present; no class-size warning on the full data; the `no COMPLETE marker` warning for
   `mobilevit_s` as expected on this machine. Four tables and three figures written under
   `artifacts/paper/`.
3. **Reproducibility** (`full_run2.log`): fresh kernel, 1.5 min, one `[skip]   embeddings already
   exported: 900 clips x 4 encoders` line, `failed=None`; all four CSVs byte-identical to run 1.
4. **Conclusions.** Section 7 written from the tables only and inserted with `insert_conclusions.py`
   (verbatim script; the placeholder cell replaced); `summarize_nb.py` → `SUMMARY OK` (execution
   counts 1..18, no error output, no identifier in any output; sections 1–7 complete).
5. **Not committed** (until the user asks): the executed notebook, the four `vae_cameo_*` tables, the
   three figures, this note's updates. The export cache `runs/vae-cameo-ood-fewshot-tsne/` stays in
   place so any re-execution skips the pass.
