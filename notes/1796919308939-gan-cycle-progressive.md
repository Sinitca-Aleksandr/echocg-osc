# План: `train-gan` — энкодер с GAN и ограничением сердечного цикла

Репозиторий `echocg-osc`, коммит `2712eb3` (код тот же, что в `8494c64`; добавлены только задача и этот план),
план от 10.12.2026 (ревизия 4 от 11.12.2026). Постановка —
`docs/tasks/gan_cycle_progressive.md` (далее «задача»); ссылки §N — на её разделы, они не пересказываются. Схема
сопряжения — эталон RDCGAN (`model.py`, `main.py`), прогрессивный рост — рис. 2 Progressive Growing of GANs.

**Где исполняется:** всё — на машине обучения (Windows 11, RTX 5090 32 ГБ, 128 ГБ ОЗУ; данные — на локальном
USB-HDD `G:\Datasets\`, а не на сетевом диске `X:`). Обучающий пул — все проверенные клипы на `G:` на момент этапа 0,
а не набор файлов базлайна (решение пользователя, 10.12.2026; пул вдвое больше базлайна, §3). Замеры и пробы, на
которые опирается план (§3), сделаны на build-ноутбуке (RTX 4060 Laptop 8 ГБ, 32 ГБ ОЗУ, локальная неполная копия
MIMIC-IV-ECHO, 39 901 файл в индексе): это ориентиры, машина обучения проверяет их заново на этапах 0 и 2–3.

**Как пользоваться планом.** §2–§5 — обязательная спецификация (что и как строить), §6 — порядок работ, точки
остановки и команды, §7–§9 — проверки, риски и открытые вопросы. Исполнитель читает план и задачу целиком до первой
правки.

**Ревизия 3 (10.12.2026):** все этапы переносятся на машину обучения — код, тесты, аудит данных, быстрый профиль,
пилот, полные прогоны и оценка; добавлены условия входа, правило запуска долгих прогонов и точка входа для случая,
когда код уже реализован на другой машине.

**Ревизия 4 (11.12.2026):** адаптация к машине обучения. Данные — на локальном USB-HDD `G:` (была сеть `X:`),
коммит `2712eb3`; датасет ещё копируется на `G:`, поэтому этапы 0 и 2–6 ждут ворот данных (§6), а этапы 1 и 1a не
ждут; пул — всё проверенное на `G:` к этапу 0; добавлены ворота покрытия — расписание кэша и шагов полных прогонов
пересматривается по замерам этапов 2–3 (решение пользователя, 10.12.2026); правила и остановки этапа 0, ожидаемые
числа, запуск многочасовых прогонов и питание машины уточнены; обёртка `run_gan.ps1` получает параметры расписания,
ожидаемый шаг ноутбуков считается из конфига прогона. Проектирование (§2, §5.1–§5.6, §5.8) не меняется.

## 1. Цель и границы

Реализовать задачу целиком на одной машине, в порядке этапов 1 → 1a → 0 → 2 → 2b → 3 → 4 → 5 → 6 (§6): код и
тесты (CPU), параметризация ноутбуков, аудит данных и заморозка пула, быстрый профиль, ворота пропускной
способности, пилот по λ, четыре полных прогона, оценка и заметка.

**Не меняются:** путь VAE (`echocg train`, `Trainer`, `vae_loss`, `build_transform_chain`,
`compose_cached_dataset`), `export.py`, `configs/base.yaml`, ожидания существующих тестов (кроме дополнений в
`tests/test_train.py`), файлы базлайна (`runs/full-d3-*`, `runs/vae-*`, `artifacts/paper/**/vae_*`).

**Вне рамок:** режимы (b)/(c), EfficientNet-B0, другие сиды, правки `template.tex` (только список правок для
автора, §9). Новых зависимостей нет (§16 задачи): Jupyter-инструменты — через `uv run --with`, как в runbook CAMEO.

**Коммиты и push — только по указанию пользователя.** Хеш коммита, на котором обучаются прогоны, попадает в
`env.txt` каждого прогона (`git_commit`).

## 2. Решение интервью

| Вопрос | Решение |
|---|---|
| Центр `c` цикла | **Среднее восьми точек** `h_0..h_7` (константа `CYCLE_CENTROID_FRAMES = 8`); `u_8 = h_8 − c` входит в plane, radius и close, `θ_8` — в `δ_7`, как раньше. |

Основание (проверено численно): при среднем девяти точек, как в §6 и в статье, идеальный цикл (восемь точек на
окружности через равные промежутки, девятая совпадает с первой) даёт штраф 0.0913 (radius 0.0620 + angle 0.0292),
а не 0, как требует §14: замыкающий кадр смещает центр на R/9. При среднем восьми штраф идеального цикла равен
ровно 0. Следствие для автора — одна фраза в статье (§9).

## 3. Проверенные факты (build-ноутбук, коммит `8494c64`)

- **Состояние репозитория:** `uv run ruff check src tests scripts` чист; `uv run ruff format --check src tests
  scripts` **красный** — существовавший до задачи дрейф `src/echocg_osc/splits.py:119` (один ханк); `uv run
  pytest` — 175 passed за 43 с.
- **Версии:** torch 2.11.0+cu128, MONAI 1.6.2, timm 1.0.31, pydicom 3.0.2, numpy 2.4.6, pandas 3.1.2.
- **Заголовки DICOM (локальная копия, 400 случайных файлов):** 6.7 мс на заголовок (локальный диск);
  однокадровых 11.0 %; `HeartRate` есть у 99.3 % (квантили 1/50/99: 48.9 / 71.0 / 135.4); `FrameTime` — во всех
  многокадровых; `CineRate` — у 89 %; fps 28.2 / 29.8 / 100.5; кадров в многокадровом клипе 66 / 80 / 93 / 118
  (25/50/75/95); шаг фазы 1.67 / 3.2 / 9.09 (1/50/99); **вмещают цикл 88.5 %** файлов, коротких 0.5 %; все
  JPEG Baseline. На машине обучения состав проверяет этап 0.
- **Путь данных (96 реальных клипов):** цепочка MONAI после кэша — 4.9 мс на клип, **79 мс на батч** 16 клипов ×
  9 кадров; выборка numpy из кэша + один `torch.from_numpy` — **1.06 мс на батч**; проход по целиком
  закэшированному клипу — 0.004 мс. `ScaleIntensityRanged(0..255 → 0..1)` совпадает с `uint8 / 255` бит в бит.
- **Стоимость (RTX 4060 Laptop, 144 кадра, fp32), G fwd+bwd / D fwd+bwd:** 4.6 / 1.5 мс (14), 62 / 16 (28),
  155 / 40 (56), 325 / 86 (112), 2043 / 187 (224); G fwd на 224 — 208 мс; энкодер MobileNetV4-Conv-S fwd+bwd
  bf16 — 123 мс. Параметров: G 7.07 млн, D 0.448 млн. На RTX 5090 проверяет этап 2.
- **torch:** градиент `torch.linalg.vector_norm` в нуле равен 0 (конечен), `sqrt(sum(x²))` даёт NaN; обратный
  проход через `linalg.svd` на матрице ранга 2 даёт бесконечные градиенты (подтверждает отсоединение `V`);
  `atan2(sin, cos)` сворачивает в (−π, π]. Adam не трогает параметры с `requires_grad=False` (`grad is None`) —
  проверено; поэтому `zero_grad(set_to_none=True)` обязателен: AdamW применяет decay ко всем параметрам с
  не-`None` градиентом, включая нулевые (стандартное поведение PyTorch; проверяется тестом, §5.8).
  `torch.load(weights_only=True)` принимает тензоры и простые контейнеры — состояния RNG хранятся
  тензорами/числами/строками.
- **MONAI 1.6.2:** граница кэша — первый `RandomizableTrait` или не-`Transform`; закэшированный словарь сохраняет
  все ключи элемента `datalist`; если после границы transforms нет, `get_index_of_first` возвращает `None` и
  доступ возвращает элемент кэша без копирования; `SmartCacheDataset.__len__` = `cache_num`, `runtime_cache` не
  реализован.
- **Статья 2.2.4** совпадает с задачей, в том числе «blocks of **one** 3×3 convolution of stride two» у D.
- **Ноутбуки:** CAMEO уже имеет `FILE_PREFIX`; базовый хранит имена `vae_*` литералами; ячейки `interp-pair`,
  `interp-figure`, `reconstructions`, `prior-samples` базового требуют декодер VAE.

**Проверенные факты (машина обучения, 10.12.2026, 23:14–23:53, только чтение, коммит `2712eb3`):**

- **Состояние репозитория:** HEAD `2712eb3` = `8494c64` плюс два документа; ветка `init-repo`, дерево чистое.
  `uv run ruff check src tests scripts` чист; `uv run ruff format --check src tests scripts` — тот же один хук
  `src/echocg_osc/splits.py:119`; `uv run pytest` — 175 passed за 29 с. `uv sync --dry-run` → «Would make no
  changes» (повторять `uv sync` не нужно); обычный `uv run` ничего не пересобирает.
- **Версии:** Python 3.12.11; torch 2.11.0+cu128 (CUDA 12.8, cuDNN 91900), MONAI 1.6.2, timm 1.0.31, pydicom
  3.0.2, pandas 3.1.2, numpy 2.5.5 (не 2.4.6: `uv.lock` закрепляет 2.4.6 только для Python < 3.12).
- **Железо:** Windows 11 Pro 10.0.26300; RTX 5090 (32 607 МиБ, driver 621.47, compute capability 12.0, bf16 есть);
  ОЗУ 125.6 ГБ, свободно 106–112 ГБ; Ryzen 9 9950X (16C/32T).
- **Диски:** репозиторий и `runs/` — на `I:` (NVMe, 451.5 ГБ свободно). **`G:` — «ShuoLe Super Disk»,
  вращающийся HDD на USB** (UAS-мост на хост-контроллере AMD USB 3.10), 3 726 ГБ, ≈ 3.6 ТБ свободно — не SSD.
  `X:` (`\\digiratory_nas\home`, 1 Гбит/с) всё ещё подключён.
- **`.env`:** `DATASET_MIMIC_IV_ECHO_PATH=G:\Datasets\mimic-iv-echo-1.0.1`,
  `DATASET_ECHO_VIEW_PATH=G:\Datasets\echoview-0.1`,
  `DATASET_CAMEO_PATH=I:\git\MICA\ml-EchoView-classifier\data\CAMEO` (существует); переменные окружения их не
  перекрывают.
- **Копия ещё идёт.** FreeFileSync зеркалит `X:\Datasets` → `G:\Datasets` (запущен 10.12.2026 23:01:45, порядок
  путей p10→p19). Признаки: процесс `FreeFileSync*`, файл `G:\Datasets\sync.ffs_lock`, `*.ffs_tmp` внутри `files\`.
  NAS при этом растёт (PhysioNet CLI докачивает `files/p10/*`, второй компьютер тоже пишет на `X:`).
- **Датасет против базлайна** (`X:` на 23:52, против `data/splits/index/dicom-index-2e39eee088d4.parquet`): все
  59 560 файлов базлайна на месте; **+57 323 файла — все от пациентов вне манифестов EchoView**, то есть без меток
  и только train-side. Train-side datalist 53 864 → 111 187 (646 → 1 124 пациентов). **Val не изменился: 5 696** —
  ни один val-пациент не получил файла. Размеченные клипы на месте: train 23 377 / 23 377, val 5 696 / 5 697.
- **Списки оценки поэтому не меняются.** Базовый ноутбук экспортирует 5 109 размеченных калибровочных + 5 696
  валидационных клипов = 10 805 — ровно `runs/vae-baseline-fewshot-tsne/embeddings/manifest.json` (`clip_hash
  7522cb57…`, 13 файлов, 2.1 ГБ). `best.pt` прогонов `full-d3-mobilenetv4_conv_s` и `full-d3-mobilevit_s` совпадают
  с ним по размеру; все шесть прогонов `full-d3-*` / `fast-eda-*` имеют `COMPLETE` и `best.pt` → решение 17 выполнимо
  без повторного экспорта. `runs/vae-cameo-ood-fewshot-tsne/` на машине нет.
- **Кэши индекса привязаны к разрешённому корню данных** (`mimic_echo.default_index_path`: md5 разрешённого пути
  корня, первые 12 hex). `X:` разрешается в UNC-путь → ключ `2e39eee088d4`: существующие
  `dicom-index-2e39eee088d4.parquet` (59 560 строк, 738 пациентов) и `checksums-2e39eee088d4-e114ad735708.parquet`
  (59 593 строк, в том числе 33 известных `ok=False`) — от `X:`. `G:` разрешается в себя → ключ `d1600474f248`:
  этап 0 создаёт `dicom-index-d1600474f248.parquet` и `checksums-d1600474f248-e114ad735708.parquet`; первый скан
  считает SHA-256 каждого DICOM на `G:` один раз (вердикты кэшируются по `(size, mtime_ns)`), поэтому около часа
  ничего не печатает; испорченные файлы библиотека печатает только в stderr (`warning: N corrupt files skipped …`,
  первые 10 имён).
- **`scan_dicom_index` при существующем кэше и `refresh=False` возвращает его без проверки** и никогда не
  пересчитывает хеши; `refresh_index=true` пересканировывает всё и перезаписывает файл кэша.
- **Порядок `datalist` не зависит от корня:** `build_mimic_datalist` сортирует по `(subject_id, индекс класса,
  image)`, `dicom_relpath` относителен корня; идентичность экспорта в ноутбуках (`clip_hash`) строится из
  `Path(entry["image"]).stem` — перенос корня с `X:` на `G:` не инвалидирует `manifest.json`.
- **Умный кэш** (`transforms.make_cached_dataset`, MONAI 1.6.2, `SmartCacheDataset`): список предперемешан
  `np.random.default_rng(seed).permutation`; `n_cache = min(cache_num, N − 1)`; начальный кэш — первые `n_cache`
  элементов; окно сдвигается на `min(ceil(cache_num · replace_rate), N − cache_num)` клипов каждые
  `cache_num // batch_clips` шагов; `update_cache()` блокирует шаг, пока фоновая замена не завершится.
- **`runtime_cache` в `configs/gan.yaml` не задан** → False (блокирующее детерминированное заполнение). Базлайн
  (`configs/base.yaml`, прогоны `full-d3-*`) шёл с `runtime_cache: true` и заполнял 10 240 клипов ≈ за 38 мин из NAS.
- **Ожидаемые строки базлайна** (`runs/full-d3-*/train.log`): `train: 53864 clips (4855 annotated, 49009
  label-free; 0 skipped: DICOM missing)`, `val: 256 clips (51 annotated, 205 label-free; 1 skipped: DICOM missing)`.
- **Прочее:** `train.git_commit()` — голый `git rev-parse HEAD`, без пометки незафиксированного дерева;
  `seeds.seed_everything` ставит `cudnn.benchmark=True` и `use_deterministic_algorithms(warn_only=True)`;
  `%USERPROFILE%` — не-ASCII путь (`C:\Users\Александр`), `%TEMP%` — его ASCII-форма 8.3 (`C:\Users\8523~1\…`).
- **Питание** (схема «Сбалансированная», от сети): сон — никогда (0x0), гибернация выключена; **отключение диска
  через 1 200 с (0x4b0), избирательная приостановка USB включена (0x1)** — оба параметра существенны для USB-HDD
  (снятие и возврат — §6).

## 4. Принятые без опроса решения (возражения — в ревью плана)

| # | Решение |
|---|---|
| 1 | **Два пути выборки кадров, оба в этапе 1.** `gan.sampling = "chain"` (по тексту задачи: трансформ выбирает кадры после кэша) — по умолчанию; `"buffer"` (кэш отдаёт целый клип, батч собирается numpy-индексированием, один `torch.from_numpy`) — включается воротами этапа 3. По замерам ворота сработают: 79 мс против 1 мс на батч. Эквивалентность проверяется тестом. |
| 2 | **D:** блок = один `Conv3×3` со шагом 2 + BN + LeakyReLU(0.2), каналы `w_i → w_{i−1}`; skip — `avg_pool2d(x, 2)` в `from_rgb[i−1]` (ProGAN). **G:** skip — nearest ×2 выхода прежнего `to_rgb`. |
| 3 | **α:** в сегменте `fade` на шаге `t` (с 0) `α = t / steps_fade` ∈ [0, 1); в `stab` `α = 1`. Обе ветви считаются всегда (BN новой ветви прогревается с первого шага). |
| 4 | **Неактивные блоки:** все параметры G и D лежат в оптимизаторах с начала; блоки выше текущего разрешения — `requires_grad=False` до активации (`set_level`). |
| 5 | **Таблица времени:** ключ кэша — sha-256 сортированного списка `dicom_relpath` индекса (12 hex), присоединение по `dicom_relpath`. |
| 6 | **Заморозка пула:** `data/splits/mimic-echoview/gan-pool.{train,val}.txt` (sort, `\n`, sha-256 байтов файла). Если файлы есть — несовпадение с построенным списком останавливает прогон; если нет — предупреждение. Размер и sha-256 всегда в `env.txt`. |
| 7 | **Мониторинговое подмножество:** сначала лимит 256 по **нефильтрованному** val-списку тем же сидом, что в режиме (a), — состав совпадает с базлайном; затем фильтр цикла (≈ 225 годных; число — в лог). |
| 8 | **`val_fewshot_acc`:** 22 ключа ECHOVIEW без `other`, уверенность > 0.9 (раздел 2.4.2 статьи); множества кэшируются как uint8-окна (≈ 15 ГБ), проход энкодера под bf16-автокастом в `eval()`. |
| 9 | **Диагностика цикла** — одна библиотечная функция для тренера и ноутбука; определения зафиксированы в §5.4. |
| 10 | **Ноутбуки few-shot** параметризуются на месте (`RUN_FAMILY`, `RUNS`, `CHECKPOINT`, `EXPORT_ROOT`, `FILE_PREFIX`); секции 7–8 базового (декодер) выполняются только при `RUN_FAMILY == "vae"`; строки VAE двух тех же бэкбонов дописываются в таблицы `gan_*` из `vae_*`, на графике — пунктиром того же цвета. |
| 11 | **Новый ноутбук** `notebooks/gan_cycle_diagnostics.ipynb` — таблица диагностики и рисунок траекторий. |
| 12 | **`--resume`** восстанавливает веса, три оптимизатора, сегмент, α, все RNG; кэш SmartCache заполняется заново с исходного состава (позиция окна не восстанавливается) — указывается в заметке. |
| 13 | **`ruff format`** для `splits.py` (один ханк) — иначе требование 8 недостижимо. |
| 14 | **Имена:** `gan-full-{mnv4|mvit}-lam{λ:g}` (для 0 — `lam0`), пилот `gan-pilot-mnv4-lam{λ}`, профили `gan-fast-512` (путь `chain`) и `gan-fast-512-buffer`. |
| 15 | Путь `buffer` требует `num_workers = 0` (иначе `ValueError`). |
| 16 | **Быстрый профиль (этап 2) — два прогона:** `gan-fast-512` с путём `chain` и оценкой few-shot (проверяет её на реальных данных один раз), `gan-fast-512-buffer` с путём `buffer` и `gan.val_fewshot=false` (измеряет только путь данных). |
| 17 | **Регрессия таблиц `vae_*`** (байт-в-байт) делается, только если на машине есть кэш экспорта `runs/vae-baseline-fewshot-tsne/embeddings`; иначе отмечается как непроверенное — полного экспорта VAE ради неё не делать. |

## 5. Проект

### 5.1 Конфигурация — `config.py`, `configs/gan.yaml`, `tests/test_config.py`

```python
class GanConfig(BaseModel):            # extra="forbid"
    resolutions: tuple[int, ...] = (14, 28, 56, 112, 224)
    widths: tuple[int, ...] = (256, 128, 64, 32, 16)
    batch_clips: int = Field(16, ge=1)
    steps_fade: int = Field(4000, ge=1)
    steps_stab: int = Field(7000, ge=1)
    lambda_cycle: float = Field(1.0, ge=0.0)
    enc_gen_rounds: int = Field(2, ge=1)
    lr_generator: float = Field(2e-4, gt=0.0)
    lr_discriminator: float = Field(2e-4, gt=0.0)
    adam_betas: tuple[float, float] = (0.5, 0.999)
    val_every: int = Field(500, ge=1)
    default_heart_rate: float = Field(65.0, ge=20.0, le=250.0)
    default_fps: float = Field(30.0, gt=0.0)
    timing_workers: int = Field(16, ge=1)      # потоки аудита заголовков
    sampling: Literal["chain", "buffer"] = "chain"
    val_fewshot: bool = True
```

- Валидатор `GanConfig`: `len(resolutions) == len(widths) >= 2`, каждое следующее разрешение вдвое больше
  предыдущего. Валидатор `Config._consistent`: последнее разрешение равно `spatial_size[0]`.
- `Config.gan: GanConfig = GanConfig()`. Старые чекпоинты валидны (раздел отсутствует — берётся умолчание).
- Число кадров цикла (9) и интервалов (8) — константы, не конфиг: математика потерь на них завязана.
- `configs/gan.yaml` — базовый файл `train-gan`: `backbone: mobilenetv4_conv_s`, `pretrained: true`,
  `spatial_size: [224, 224]`, `k: 3`, `label_space: echoview`, `prob_threshold: 0.9`, `seed: 0`,
  `split_seed: 0`, `val_fraction: 0.2`, `eval_windows_per_clip: 16`, `max_train_clips: null`,
  `max_val_clips: 256`, `latent_dim: 128`, `lr: 1.0e-4`, `weight_decay: 1.0e-4`, `grad_clip: 1.0`, `amp: true`,
  `amp_dtype: bfloat16`, `num_workers: 0`, `cache_rate: 1.0`, `cache_num: 10240`, `replace_rate: 0.025`,
  `num_init_workers: 16`, `num_replace_workers: 16`, `sector: {threshold: 0.02, closing_radius: 5}`, `gan: {…}`
  со значениями по умолчанию из таблицы §13 задачи. `configs/base.yaml` не трогается.
- Тесты: неизвестный ключ `gan.*` — ошибка; нарушения удвоения, длины `widths`, несоответствие `spatial_size`;
  `--set gan.lambda_cycle=1` и вложенное слияние с YAML; `to_yaml`-round-trip с разделом `gan`.

### 5.2 `src/echocg_osc/cine.py` — время клипа и позиции кадров

Чистые функции без MONAI; англоязычные docstrings в стиле репозитория.

| Функция | Контракт |
|---|---|
| `resolve_cine_timing(*, heart_rate, frame_time, cine_rate, default_heart_rate, default_fps) -> CineTiming` | fps = `1000/FrameTime`, иначе `CineRate`, иначе `default_fps`; `FrameTime`/`CineRate` годны, если конечны и > 0; источник `dicom`, если взято из любого тега, иначе `default`. HR годен, если конечен и лежит в `[20, 250]`, иначе `default_heart_rate` и источник `default`. Многозначные теги — первый элемент. |
| `cycle_length_frames(fps, heart_rate)` | `60·fps/HR`. |
| `cycle_positions(n_frames, tau, start=0) -> list[int]` | `i_j = start + round(j·τ/8)`, `j = 0..7`; `i_8 = start + round(τ)` считается напрямую. Округление — `np.rint` (к чётному). `ValueError`, если `round(τ) > n_frames − 1`. |
| `cycle_last_start(n_frames, tau)` | `n_frames − 1 − round(τ)`. |
| `cycle_angle_targets(indices, tau, *, fixed45) -> np.ndarray[8] float32` | `fixed45` → `π/4`; иначе `2π·(i_{j+1} − i_j)/τ`. |
| `read_cine_timing(root, relpath) -> dict` | `pydicom.dcmread(path, stop_before_pixels=True, specific_tags=[…])` — читаются только четыре тега: `n_frames` (`NumberOfFrames` отсутствует → 1), `heart_rate`, `frame_time`, `cine_rate` (`None`, если тега нет). |
| `audit_cine_timing(root, relpaths, *, workers) -> (DataFrame, counters)` | `ThreadPoolExecutor`; колонки `dicom_relpath, n_frames, heart_rate, frame_time, cine_rate` (неизвестное — NaN / 0), сортировка по пути; `counters = {"n_files", "n_unreadable"}`; прогресс в лог каждые 5 000 файлов. |
| `cine_timing_path(split_dir, relpaths)` | `data/splits/index/cine-timing-<digest>.parquet`. |
| `load_cine_timing(data_root, split_dir, *, refresh=False, workers=16) -> DataFrame` | `scan_dicom_index` → путь по digest → чтение, либо аудит + запись через `splits.write_parquet`. |
| `with_cine_timing(raw, data_root, timing, *, default_heart_rate, default_fps) -> (dataset, stats)` | Мелкая копия `MimicEchoDataset`, чей `datalist` содержит только клипы, вмещающие цикл; каждый элемент получает `n_frames, heart_rate, fps, tau, heart_rate_source, frame_time_source`. Отбрасываются и считаются: однокадровые, короткие, без строки аудита. `stats`: `n_total, n_unaudited, n_single_frame, n_too_short, n_kept, n_hr_default, n_fps_default, n_targets_fixed45, n_annotated, n_patients`. Атрибут `cycle_stats` у копии — маркер «время присоединено». |
| `pool_bytes(relpaths)`, `write_pool(path, relpaths) -> (n, sha256)`, `check_pool(path, relpaths)` | Список пула: `"\n".join(sorted(relpaths)) + "\n"`, utf-8 без BOM; sha-256 — от байтов файла. `check_pool` возвращает `None` (файла нет), `True` (совпало) или бросает `RuntimeError` с числами missing/extra. |
| `timing_summary(timing, stats) -> dict` | Квантили и доли для заметки (без идентификаторов). |

В `mimic_echo.py`: выделить `seeded_subset(entries, limit, seed)` (та же логика, что в
`MimicEchoDataset.__init__`, поведение не меняется) и добавить `build_cycle_dataset(...)` (§5.3).

### 5.3 Трансформы и датасеты — `transforms.py`, `mimic_echo.py`

```python
class SelectCycleFramesd(MapTransform):   # i0 = 0 (валидация)
    # читает heart_rate, fps, heart_rate_source; отсутствуют — 65 bpm / 30 fps / default
    # пишет frame_indices, angle_targets (float32[8]), angle_target_source ("phase" | "fixed45"),
    #        heart_rate, fps, heart_rate_source; при select_frames=True заменяет image на (9, H, W)
class RandSelectCycleFramesd(Randomizable, SelectCycleFramesd):   # i0 ~ U{0..N-1-round(tau)}
```

- `select_frames=False`: позиции и цели считаются, `image` остаётся целым клипом `(N, H, W)` uint8 (путь
  `buffer`); сборка кадров — в `collate_cycle_clips`.
- Фактическая длина клипа меньше заголовочной и не вмещает цикла: старт 0, индексы `min(i_j, N − 1)`,
  `warnings.warn` с фиксированным текстом (показывается один раз). Обучение не падает.
- Адаптеры: `clip_cycle_item(d)` → `{"image": float32 (9,H,W) в [0,1], "mask": bool (9,H,W), "label",
  "frame_indices", "angle_targets", "angle_target_source", "heart_rate", "fps", "heart_rate_source",
  "frame_time_source"}`; `clip_cycle_raw(d)` → то же, но `image` — целый клип uint8, `mask` — bool `(H,W)`.
- `collate_cycle_clips(batch)` (путь `buffer`): предвыделенный `np.empty((B, 9, H, W), uint8)`, заполнение
  `arr[frame_indices]` из `item["image"].as_tensor().numpy()` (нуль-копия), один `torch.from_numpy` на массив
  (image, mask, frame_indices, angle_targets); метки — `_collate_labels`.
- `build_cycle_chain(split, image_size, *, sector, default_heart_rate, default_fps, buffer, seed) -> list`:
  общая часть — `LoadImaged(DicomCineReader(with_mask=True))`, `ToGrayscaled`, `SectorMaskd`, `PadToSquared`,
  `Resized(mask, nearest)`, `Resized(image)`, `CastToTyped(uint8)`; далее
  val: `SelectCycleFramesd` → `ScaleIntensityRanged` → `ToTensord` → `clip_cycle_item` (кэшируется целиком);
  train/chain: `RandSelectCycleFramesd` → `ScaleIntensityRanged` → `ToTensord` → `clip_cycle_item`;
  train/buffer: `RandSelectCycleFramesd(select_frames=False)` → `clip_cycle_raw`.
  В обоих train-вариантах `RandSelectCycleFramesd` — первый `Randomizable`: кэш хранит целый клип.
- `compose_cycle_dataset(raw, …)` — через существующий `make_cached_dataset`.
- `mimic_echo.build_cycle_dataset(data_root, split_dir, split, *, raw, image_size, default_heart_rate,
  default_fps, buffer=False, cache_rate, cache_num, replace_rate, num_workers, num_replace_workers, seed,
  runtime_cache=False, sector=None)`: требует `raw.cycle_stats` (иначе `ValueError` с подсказкой
  `cine.with_cine_timing`).
- `build_transform_chain` и `compose_cached_dataset` не меняются: путь VAE и CAMEO нетронуты.

### 5.4 `src/echocg_osc/gan.py` — G, D, потери, расписание, диагностика

```python
class Generator(nn.Module):      # forward(h, level, alpha=1.0) -> [N, 1, r, r] в [0,1]; set_level(level)
class Discriminator(nn.Module):  # forward(x, level, alpha=1.0) -> логиты [N]; set_level(level)
```

- **G:** ствол `Linear(128 → r0·r0·w0)` → `Unflatten` → `BatchNorm2d(w0)` → `ReLU`; блок
  `Upsample(nearest ×2), Conv3×3(w_{i−1}→w_i), BN, ReLU, Conv3×3(w_i→w_i), BN, ReLU`; `to_rgb[i]` =
  `Conv3×3(w_i→1)` + sigmoid.
- **D:** `from_rgb[i]` = `Conv3×3(1→w_i)`; блок `Conv3×3(w_i→w_{i−1}, stride 2), BN, LeakyReLU(0.2)`;
  `head` = `Linear(r0·r0·w0 → 1)`.
- **Переход к разрешению `level` (α < 1):** G: `(1−α)·nearest×2(sigmoid(to_rgb[level−1](f))) +
  α·sigmoid(to_rgb[level](block(f)))`; D: `(1−α)·from_rgb[level−1](avg_pool2d(x, 2)) + α·block(from_rgb[level](x))`,
  далее прежние блоки до 14×14. `level = 0` — без перехода.
- `init_gan`: `Conv2d`/`Linear` — `N(0, 0.02²)`, смещения 0; `BatchNorm2d` — вес `N(1, 0.02²)`, смещение 0.
- `set_level(level)`: `requires_grad=True` у `blocks[:level]`, `to_rgb[:level+1]` / `from_rgb[:level+1]`
  и ствола/головы; у остальных `False`.
- `downsample_frames(x, r)` = `F.interpolate(mode="area")`; `downsample_mask(m, r)` = nearest + `> 0.5`.

Потери (логиты, `BCEWithLogits`, среднее по кадрам; fp32):

| Функция | Формула |
|---|---|
| `masked_mse(recon, target, mask) -> (loss, mask_empty)` | `Σ M (a−b)² / Σ M`; если все маски батча пусты — 0 и флаг. |
| `discriminator_loss(d_real, d_fake_z)` | `bce(d_real, 1) + bce(d_fake_z, 0)` |
| `encoder_loss(rec, d_fake_h, cycle, lambda_cycle)` | `rec + bce(d_fake_h, 1) + λ·cycle` |
| `generator_loss(d_fake_z, rec, d_fake_h)` | `bce(d_fake_z, 1) + rec + bce(d_fake_h, 1)` |
| `cycle_loss(h[B,9,D], targets[B,8]) -> (CycleBreakdown, total)` | §6 задачи с центром из §2: `c = mean(h[:, :8])`; `U = h − c` (строки — кадры); `V` — два правых сингулярных вектора `U.detach()`; `r̂ = max(mean‖p_j‖, 1e-8)` — константа; `L_angle` с `σ = +1`, если `Σ_j δ_j δ*_j ≥ 0`, иначе `−1` (без градиента); `wrap(x) = atan2(sin x, cos x)`; для `‖p_j‖ < 1e-8` угол равен 0 через подстановку `(p1, p2) = (1, 0)` в аргументы `atan2` (нулевого градиента через `torch.where` не возникает); нормы — только `torch.linalg.vector_norm`. Суммы по кадрам, среднее по клипам. |

```python
@dataclass(frozen=True)
class Segment: index: int; level: int; phase: str; resolution: int; start: int; length: int
def build_segments(resolutions, steps_fade, steps_stab) -> list[Segment]   # 2n−1 сегментов; 9 и 51 000 шагов по умолчанию
def alpha_at(segment, t) -> float
def cycle_diagnostics(h[N,9,D], targets[N,8]) -> dict[str, float]
```

`CycleBreakdown`: `plane, radius, angle, close, total, radius_hat` (detach), `as_dict()`.

`cycle_diagnostics` (numpy, средние по клипам; `c` и плоскость те же, что в потере):
`flatness` = `(s1² + s2²) / Σ s_k²` (1.0 при нулевой дисперсии); `radius_spread` = `std_j ‖p_j‖ / r̂`;
`angle_error_deg` = `mean_j |σδ_j − δ*_j|·180/π`; `closure` = `‖h_8 − h_0‖ / r̂`; `relative_radius` =
`mean_N r / spread_between`, `spread_between = sqrt(mean_d Var_N(c_d))` (ddof = 0, `c` — центр клипа);
плюс четыре слагаемых потери. Проверка на идеальных циклах: 1, 0, 0, 0.

### 5.5 `src/echocg_osc/train_gan.py` — тренер

```python
class GanTrainer:   # __init__(cfg, run_name, *, data_root, split_dir=None, device=None, resume=False,
                    #        train_dataset=None, val_dataset=None, fewshot_support=None, fewshot_queries=None)
    setup(); fit(); train_step(batch); validate(); fewshot(); render_samples(tag); _cache_record(...)
def save_gan_checkpoint(path, encoder, generator, discriminator, cfg, *, step, level, alpha, val_metrics, training=None)
def prepare_cycle_batch(batch, mean, std, device, resolution) -> CycleBatch
def fewshot_entries(entries, prob_threshold) -> list[dict]
def fewshot_accuracy(x_support, y_support, x_query, y_query) -> (acc, n_classes, n_queries)
def build_window_cache(raw_subset, image_size, k, windows_per_clip, seed, num_workers) -> Dataset
def summarize_metrics(run_dir) -> pd.DataFrame       # по сегментам: средние шага, wait, d_acc, val_fewshot_acc
```

**setup():** `seed_everything(cfg.seed)` → лог (`train.log`), `config.yaml`, `env.txt` → `load_cine_timing` →
`raw_train` (без лимита), `raw_val` (`limit=max_val_clips`, сид `"limit-val"`, как в режиме (a)), `raw_val_full`
(без лимита — только список запросов few-shot) → `with_cine_timing` для train и `raw_val` (val: лимит, затем
фильтр) → `assert_datasets_disjoint` → проверка пула (решение 6) → лимит train (`max_train_clips`, сид
`"limit-train"`, после фильтра) → модели (`Encoder(create_backbone(…), latent_dim, size)`, G, D; порядок создания
фиксирован) → оптимизаторы (AdamW для энкодера: `lr`, `weight_decay`; Adam для G и D: `lr_generator` /
`lr_discriminator`, `adam_betas`) → датасеты: train — `SmartCacheDataset` (`cache_num`, `replace_rate`; сид
`derive_seed(seed, "train-chain")` задаёт и порядок кэша, и RNG трансформов, как в `make_cached_dataset`; сид
загрузчика `"loader"`; `collate_cine_batches` при `chain`, `collate_cycle_clips` при `buffer`); мониторинг —
`CacheDataset` целиком (сид `"val-chain"`); few-shot — `build_window_cache` (uint8, `eval_windows_per_clip`
окон); `z`-генератор — сид `"gan-z"`, генератор образцов — `"gan-samples"`. `num_workers > 0` на Windows — отказ,
как у `Trainer`. Строки лога о составе train и val — того же формата, что в базлайне (`N clips (A annotated,
B label-free; S skipped)`), затем строка фильтра цикла. `env.txt`: `environment_info`, `git_commit`,
`mask_source_train`, `pool_{train,val}_{clips,sha256}`, `pool_frozen`, `cycle` (счётчики `stats`).

**train_step(batch)** — один шаг оптимизатора при текущих `level` и `α`:
1. Кадры — на устройстве (путь `buffer`: uint8 → `float()/255`); для энкодера — всегда 224 через
   `to_encoder_input`; `x_r`, `M_r` — уменьшенные кадр и маска.
2. `z ~ N(0, I)`, по одному на кадр (144), один набор на шаг. **D:** `d_real = D(x_r)`, `d_fake_z = D(G(z))`
   (без градиента в G), `L_D`, шаг D. Заодно `d_acc_real = mean(d_real > 0)`, `d_acc_fake = mean(d_fake_z < 0)`.
3. `enc_gen_rounds` раз: **E** — энкодер под bf16-автокастом, `h = mu.float()`; `rec = masked_mse(G(h), x_r, M_r)`;
   `cycle, terms = cycle_loss(h.view(B, 9, D), targets)`; `L_E`; `zero_grad(set_to_none=True)`, backward,
   `clip_grad_norm_(…, grad_clip)`, шаг. **G** — `h_const = h.detach()`; `L_G` с новым проходом `G(h_const)`;
   шаг G (энкодер не обновляется: его параметры не в оптимизаторе G).
4. G, D и все потери — вне автокаста. Возвращает слагаемые, нормы градиентов E/G/D (до обрезки), точности D
   как отключённые тензоры на устройстве (синхронизация — только на мониторинге).

**fit():** `cache_base.start()`; «эпоха» кэша = `cache_num // batch_clips` шагов (640), после неё
`update_cache()` и запись в `cache_hash.jsonl`, как в режиме (a). Для каждого сегмента: `set_level`, шаги с
`α = alpha_at`. Мониторинг каждые `val_every` шагов и в конце каждого сегмента: `validate()` → запись в
`metrics.jsonl` → `last.pt`. В конце сегмента дополнительно `fewshot()` (если `gan.val_fewshot`), сегментный
чекпоинт, `samples/`. После последнего — `final.pt`, `COMPLETE`.

**Запись `metrics.jsonl`:** `step`, `resolution`, `level`, `segment` (`fade`|`stab`), `segment_index` (1–9),
`alpha`, `segment_end`; средние с прошлой записи: `train_l_d, train_l_g, train_l_e, train_l_rec, train_cycle,
train_cycle_plane/radius/angle/close` (все четыре — в §8 сказано «три», в §9 — четыре),
`train_grad_e/g/d, train_d_acc_real, train_d_acc_fake, train_data_wait_frac, train_step_s`; `val_rec`,
`val_proto_acc` (+`val_proto_counts`), `val_cycle_*` (слагаемые + пять диагностик); в конце сегмента —
`val_fewshot_acc, val_fewshot_n_classes, val_fewshot_n_queries`; `cache`.

**validate():** модели в `eval()`; `val_rec` — masked MSE в текущем разрешении; диагностика цикла по всем годным
клипам подмножества; `val_proto_acc` — `train.prototype_accuracy` по доверенным меткам (`view`, если `label`
не `None`), эмбеддинг клипа — среднее первых восьми кадров.

**fewshot():** Clip embedding = среднее `m·k` апостериорных средних (цепочка окон режима оценки). Опора —
`fewshot_entries(raw_train.datalist)`, запросы — `fewshot_entries(raw_val_full.datalist)`; правило A, `k = all`,
без бутстрэпа. Классы с ≥ 1 опорным и ≥ 1 запросным кликом.

**Чекпоинты** (`train.save_payload`, атомарно): ключи `backbone, latent_dim, encoder, config
(cfg.model_dump(mode="json")), generator, discriminator, step, resolution, level, alpha, segment, phase,
val_metrics, git_commit, seed`; в `last.pt` — `training` (состояния трёх оптимизаторов, `z`-генератор, torch /
numpy / python / loader-generator / RNG трансформа — тензорами и числами, счётчики предупреждения D).
`checkpoints/last.pt` — на каждом мониторинге; `seg<NN>-<r>-<fade|stab>.pt` — девять; `final.pt` — после
последнего. `best.pt` не пишется.

**samples/** (конец сегмента, `eval()`): сетка 9 × 9 — строка `G_r(z)` для девяти фиксированных `z`; для
четырёх фиксированных годных клипов мониторинга — строка цели `x_r` и строка реконструкции `G_r(h)` (по девять
кадров).

**Предупреждение D:** подряд идущие шаги с (`d_acc_real > 0.9` и `d_acc_fake > 0.9`) или (оба `< 0.1`); при
длине серии 2 000 — `logger.warning` с шагом и длиной, серия обнуляется. Вмешательства нет.

**Возобновление:** `--resume` → `RunPaths.create(..., resume=True)` ничего не удаляет; загрузка `last.pt`;
продолжение с сохранённого шага. `COMPLETE`-прогон возобновить нельзя.

**`COMPLETE`** — JSON: `run, backbone, lambda_cycle, sampling, steps, resolution, git_commit,
final_val_fewshot_acc` (или `null`).

**Приватное поле MONAI.** Путь `buffer` читает `dataset._cache[i]`; в базлайне так же читается `mask_source`
(`getattr(self.cache_base, "_cache", [])`) — прецедент есть, версия MONAI закреплена в `uv.lock`; оговорка в
docstring `collate_cycle_clips`.

**SVD на GPU.** `cycle_loss` считает `torch.linalg.svd` по отсоединённому `[B, 9, D]`. Если cuSOLVER откажет на
пакете 9 × 128, `V` считается через `torch.linalg.eigh(UᵀU)` (два старших собственных вектора, нормированные на
корни из собственных чисел) — та же плоскость, тест эквивалентности против numpy остаётся в силе. Проверяется на
реальном GPU в этапе 2.

### 5.6 `train.py` — три правки, поведение VAE не меняется

- `save_payload(path, payload)` (tmp + `os.replace`); `save_checkpoint` вызывает её.
- `RunPaths.create(cfg, name, *, dirs=("checkpoints", "recon"), resume=False)`: удаляет `dirs` и временные
  файлы незавершённого прогона, при `resume=True` ничего не удаляет; завершённый прогон — отказ. Свойство
  `samples`.
- `configure_logging(logger, log_path) -> handlers`, `release_handlers(logger, handlers)`; `Trainer` пользуется
  ими.
- Тесты в `tests/test_train.py`: `save_payload` атомарен и загружается; `create` с `dirs=("checkpoints",
  "samples")`; `resume=True` сохраняет `checkpoints/`.

### 5.7 CLI, скрипт, README

- `echocg train-gan [--name] [--config] [--backbone] [--seed] [--device] [--resume] [--set …] [--verbose]`.
  Без `--config` базовый файл — `configs/gan.yaml` (через `find_repo_root()`); имя по умолчанию
  `gan-full-{mnv4|mvit|r18|efb0}-lam{λ:g}`. `--resume` передаётся в `GanTrainer`.
- `echocg gan-pool [--config] [--set …]` — этап 0 одним запуском: `scan_dicom_index` (с `refresh_index` из
  `--set`), аудит времени (если таблицы нет или индекс изменился), `with_cine_timing` для train и val без
  лимитов, запись `gan-pool.{train,val}.txt` и `gan-pool.json`, печать сводки этапа 0 (§6). Сводка печатается и
  пишется в `gan-pool.json`: `data_root`, имя файла индекса, счётчики `scan_dicom_index` (`skipped_no_parse`,
  `skipped_no_subject`, `skipped_duplicate`, `skipped_corrupt`, `unverified`) и число строк индекса; имена
  испорченных файлов библиотека печатает сама.
- `scripts/run_gan.ps1` — обёртка для этапов 0, 2, 4, 5, по образцу `run_grid.ps1`:
  `-Stage Pool|Fast|Pilot|Full`, `-Sampling chain|buffer` (по умолчанию `chain`), `-LambdaCyc <float>` (для
  `Full`; по умолчанию `1`), необязательные `-CacheNum`, `-ReplaceRate`, `-StepsFade`, `-StepsStab` (по умолчанию —
  значения задачи: 10240, 0.025, 4000, 7000; значение, отличное от умолчания, добавляет к команде соответствующий
  `--set`: `cache_num=…`, `replace_rate=…`, `gan.steps_fade=…`, `gan.steps_stab=…`; нужны воротам покрытия, §6),
  `-Resume` (добавляет `--resume` к прогонам без `COMPLETE`), `-DryRun` (печать команд).
  Прогон с `COMPLETE` пропускается со строкой `[skip]`; прогоны одного запуска идут последовательно;
  `Fast` = `gan-fast-512` и `gan-fast-512-buffer` (решение 16);
  `Full` = `gan-full-mnv4-lam<λ>`, `gan-full-mnv4-lam0`, `gan-full-mvit-lam<λ>`, `gan-full-mvit-lam0`;
  `Pilot` = четыре значения λ; остановка при первом ненулевом коде выхода.
- `README.md`: команды `gan-pool`, `train-gan` в «Command order»; состав каталога GAN-прогона; абзац о
  девяти кадрах цикла и таблице времени.

### 5.8 Тесты (CPU, без данных и сети)

`tests/helpers.py`: `write_dicom(..., heart_rate=None, cine_rate=None)`; `write_jpeg_cine(..., heart_rate=None,
frame_time=None, cine_rate=None)`; `write_echoview_csv(..., confidence_range=(0.5, 0.99))`; `write_clip` читает
из спецификации `heart_rate`, `frame_time` (`None` — тега нет), `cine_rate`, `jpeg`; новые `CYCLE_CLIP_SPECS`
(5 субъектов, нативные кадры 24×32, 30–60 кадров; варианты: обычный, без `HeartRate`, HR вне диапазона, fps из
`CineRate`, fps по умолчанию, HR на границе 250, цветной, 16-бит, JPEG Baseline, без аннотации, однокадровый,
короткий; у субъекта val — 4 клипа, из них 3 годных) и `build_cycle_corpus(root)`. Существующий `CLIP_SPECS` не
меняется — счётчики текущих тестов не сдвигаются.

`tests/conftest.py`: фикстуры `cycle_corpus`, `cycle_split_dir` (session), `make_gan_cfg` (`backbone="tiny"`,
`spatial_size=(32, 32)`, `latent_dim=8`, `gan: resolutions=[8, 16, 32], widths=[8, 4, 2], batch_clips=2,
steps_fade=2, steps_stab=3, val_every=4`, `cache_num=6`, `eval_windows_per_clip=1`).

| Файл | Тесты |
|---|---|
| `test_cine.py` | `resolve_cine_timing` — все источники и диапазон (границы 20/250 включительно); позиции по формуле, замыкающий отстоит на `round(τ)`, округляется каждая позиция, а не шаг (τ ≈ 29.6: шаг 3.7 → 30, округлённый шаг дал бы 32); старт в допустимом диапазоне; цели — фазовые интервалы, при HR по умолчанию — 45°; `with_cine_timing` фильтрует однокадровые и короткие, считает источники, копирует элементы; аудит читает заголовки без пикселей (испорченный файл — NaN и счётчик), таблица переиспользуется (второй вызов не открывает файлы), файл пула детерминирован, `check_pool` ловит несовпадение |
| `test_transforms.py` (+) | формы и значения `SelectCycleFramesd` / `RandSelectCycleFramesd` (старты в диапазоне, более одного различного, `RandomizableTrait`); первый `Randomizable` train-цепочки — он, кэш хранит `(N, H, W)` uint8; val-цепочка детерминирована; **путь `buffer` совпадает с `chain` при тех же стартах** (`torch.equal`); клип без цикла — `ValueError` |
| `test_gan.py` | формы G и D на каждом разрешении и α; α = 0 — выход равен удвоенному прежнему, α = 1 — новой ветви, линейность по α (допуск 1e-5, `eval()`); неактивные блоки не меняются до активации, активные меняются; статистика инициализации; **идеальный цикл — нулевой штраф** (любой радиус, плоскость, поворот, промежутки равны целям, обход в обе стороны); зигзаг — штраф угла ≥ 4(π/2)²; девять одинаковых — угол π²/2, всё конечно; девятая не на первой — `close = ‖h_8−h_0‖²/r̂²`; все слагаемые против независимой numpy-реализации; градиенты конечны на вырожденных входах; adversarial-потери против формул §6 на численном примере; `masked_mse` вне маски не видит ошибок, пустая маска — 0; `build_segments` — девять сегментов, 51 000 шагов, значения α; `cycle_diagnostics` на идеальных циклах |
| `test_train_gan.py` | прогон проходит все сегменты и создаёт каталог §8 (`config.yaml, env.txt, train.log, metrics.jsonl, checkpoints/last.pt`, девять сегментных, `final.pt`, `samples/*.png`, `COMPLETE`; `best.pt` нет); чекпоинт загружается `export.load_encoder`, `load_run_config` проходит; **один сид — одинаковые потери первых 50 шагов, разные сиды — разные** (трасса шагов `GanTrainer.step_log`); **потери не зависят от меток** (один и тот же батч с `label=None` и с числовыми метками); `--resume` доводит прерванный прогон до конца; `fewshot_accuracy` против перебора; проверка пула (совпало / несовпадение); `sampling="buffer"` с `num_workers=1` — ошибка; Windows-защита как у `Trainer`; **неактивные параметры не трогаются оптимизаторами** — параметр с `grad is None` не меняется ни Adam, ни AdamW, с нулевым градиентом-тензором AdamW применяет decay (прямая проверка `set_to_none=True`), веса ветви `logvar` энкодера после прогона совпадают с исходными |
| `test_config.py` (+), `test_train.py` (+) | см. §5.1, §5.6; `parse_set(["gan.lambda_cycle=1"])` |

### 5.9 Оценка: ноутбуки и заметка

**`notebooks/vae_baseline_fewshot_tsne.ipynb` и `notebooks/vae_cameo_ood_fewshot_tsne.ipynb` (на месте):**

- `config`: `RUN_FAMILY = "gan" | "vae"`; `RUNS` (метка строки → имя прогона; для GAN:
  `mobilenetv4_conv_s-lam<λ>`, `mobilenetv4_conv_s-lam0`, `mobilevit_s-lam<λ>`, `mobilevit_s-lam0`);
  `CHECKPOINT = "final.pt"` для GAN; `EXPECTED_STEP` считается из конфига самого прогона,
  `gan.steps_stab + 4 × (gan.steps_fade + gan.steps_stab)` (51 000 у расписания задачи; буквальным числом не
  пишется — бюджет шагов меняют ворота покрытия, §6), `EXPECTED_RESOLUTION = 224` (вместо
  `EXPECTED_BEST_EPOCH`, которая действует при `RUN_FAMILY == "vae"`); `EXPORT_ROOT` —
  `runs/gan-baseline-fewshot-tsne/embeddings` / `runs/gan-cameo-ood-fewshot-tsne/embeddings`; `FILE_PREFIX` —
  `gan` / `gan_cameo` (в базовом вводится); `VAE_REFERENCE` — метки строк VAE для тех же бэкбонов.
- `models`: проверки по семейству (у GAN — `step` и `resolution` чекпоинта; печать без `decoder`).
- `fewshot-tables`: имена через `FILE_PREFIX`; при `RUN_FAMILY == "gan"` — добавить строки `vae_*` для бэкбонов
  из `VAE_REFERENCE` с меткой `<encoder>-vae`.
- `fewshot-figure`: те же линии пунктиром для VAE.
- Строки и линии VAE остаются как задано, с пометкой «VAE обучен на 53 864 клипов»: пул GAN-прогонов вдвое
  больше и не совпадает с ним по составу (все дополнительные клипы без меток, от пациентов вне манифестов
  EchoView), так что сравнение с ними — справочное.
- `interp-pair`, `interp-figure`, `reconstructions`, `prior-samples` — под `if RUN_FAMILY == "vae":`.
- Markdown `title`, `config-md`, `export-md`, `fewshot-md`, `tsne-md`, `conclusions` переписываются под набор
  GAN-прогонов (сравнение с VAE — по строкам таблиц; без интерполяции и реконструкций).
- Регрессия (решение 17): копия с `RUN_FAMILY = "vae"` и выходами в scratch на закэшированном экспорте
  (`[skip]`) даёт CSV, байт-в-байт равные существующим `vae_*`.

**Новый `notebooks/gan_cycle_diagnostics.ipynb`** (инференс и графика только): все годные клипы val без лимита
(`build_cycle_dataset`, `split="val"`, кэш целиком), один проход на шесть энкодеров (четыре `final.pt` + `best.pt`
`full-d3-mobilenetv4_conv_s`, `full-d3-mobilevit_s`); эмбеддинги `[N, 9, 128]` и цели — под
`runs/gan-cycle-diagnostics/embeddings/`; `gan.cycle_diagnostics` → `artifacts/paper/tables/
gan_cycle_diagnostics.csv` (строки — прогоны); `gan_cycle_trajectories.png` — для одних и тех же 6–9 годных
размеченных клипов разных видов (самые уверенные по классу через `train.select_recon_clips`, первые девять
классов в порядке `ECHOVIEW_KEYS`): проекция на плоскость клипа (`V`), центрировано на `c`, нормировано на `r̂`,
объём равный, ориентация — против часовой от `h_0` к `h_1`, пунктирная единичная окружность; строки — прогоны,
включая базлайн; в подписях только классы.

**`notes/gan_cycle_handover.md`** (английский, по образцу CAMEO): заводится в этапе 1 как журнал исполнения с
командами и ожидаемыми строками этапов 0–6 и пустыми разделами результатов; заполняется по ходу этапов и
закрывается в этапе 6 (состав данных, выбор λ, протокол, числа, что не проверено, ограничения). Раздел данных
обязан указывать: размер пула и его отличие от базлайна (53 864 клипов); что каждый дополнительный клип без меток
и принадлежит пациенту вне манифестов EchoView; что val не изменился (5 696 клипов; а если изменился — как); и
покрытие выбранного расписания (различные клипы и их доля пула — из таблицы ворот покрытия, §6).

## 6. Порядок работ

Порядок выполнения: **1 → 1a → [ворота данных] → 0 → 2 → 2b → 3 → [ворота покрытия] → 4 → 5 → 6**. Этапы 1 и
1a не нуждаются ни в датасете, ни в GPU и запускаются сразу, пока копия на `G:` идёт; этапы 0 и 2–6 ждут ворот
данных. Останавливаться и писать автору нужно в точках «Останов» и на воротах этапа 3; на воротах покрытия выбор
делает пользователь. Точка входа, если код уже реализован на другой машине: перенести его коммитом
(или патчем), прогнать 1a и продолжить с ворот данных — этапы 0–6 не меняются.

**Условия входа (проверить до первой правки):** репозиторий на коммите `2712eb3` (`git log -1`; код тот же, что в
`8494c64`; если машина отстаёт или ушла вперёд — остановиться и спросить), рабочее дерево чистое; `.env` задаёт
пути к данным и указывает на `G:` (`DATASET_MIMIC_IV_ECHO_PATH=G:\Datasets\mimic-iv-echo-1.0.1`,
`DATASET_ECHO_VIEW_PATH=G:\Datasets\echoview-0.1`); `docs/tasks/gan_cycle_progressive.md` и этот план лежат в
репозитории (в git с `2712eb3`); `uv sync` выполнен (`uv sync --dry-run` → «Would make no changes», повторять не
нужно), `uv run pytest` даёт 175 passed; GPU свободна, свободно ≥ 70 ГБ ОЗУ и ≥ 20 ГБ на `I:` под `runs/`; на
время этапов 2–5 сон отключён — на этой машине от сети он уже «никогда» (проверить
`powercfg /query SCHEME_CURRENT SUB_SLEEP STANDBYIDLE`, не задавать), а отключение диска и приостановку USB —
снять («Долгие прогоны»); `runs/full-d3-mobilenetv4_conv_s` и `runs/full-d3-mobilevit_s` содержат
`checkpoints/best.pt` (нужны этапу 6). Ни одна команда этапов 1–1a не читает `G:` и `X:` (тесты — `_env_file:
None` и синтетический DICOM во временных каталогах).

**Ворота данных (перед этапом 0):** задание FreeFileSync завершено — нет процесса `FreeFileSync*`, нет
`G:\Datasets\sync.ffs_lock` и `*.ffs_tmp` внутри `G:\Datasets` — **и** все 59 560 путей базлайна (`dicom_relpath`
из `dicom-index-2e39eee088d4.parquet`) есть на `G:`. Проверяется не в цикле опроса, а в назначенное время
(следующая проверка планируется таймером, сессия завершает свой ход). Базовый набор содержит весь val-сплит и все
размеченные клипы, так что `baseline_missing` должен быть 0. Если NAS к этому моменту всё ещё растёт — спросить
пользователя, не сделать ли ещё одно зеркало перед срезом (рекомендация — да: срез должен быть полным состоянием
NAS, а не серединой докачки). Перечисление файлов — `[IO.Directory]::EnumerateFiles` (0.4 с на `G:`), а не
`Test-Path` по каждому пути и не `rglob` по NAS (минуты).

**Долгие прогоны (этапы 0, 2, 4, 5).** Обучение идёт часами и должно пережить сессию исполнителя: команда
запускается инструментом фоновых процессов исполнителя с временем жизни, переживающим сессию; консольный вывод —
в файл в `scratch/gan-cycle/console/` (`train.log` пишет сам тренер). Состояние читается по `metrics.jsonl`, `COMPLETE` и
списку процессов в назначенные перепроверки (следующая проверка планируется таймером, и сессия завершает свой
ход), никогда в цикле ожидания. Если правила исполнителя запрещают отсоединённый запуск — обёртку из обычного
окна PowerShell запускает пользователь, а сессия только читает файлы прогона. Два прогона параллельно не
запускать. Сбой — повторить с `-Resume`. Рабочие каталоги — внутри репозитория, вне git (каталог
`%TEMP%` машины закрыт исполнителю правилами пользователя; путь `%USERPROFILE%` содержит не-ASCII
символы; каталог `.kilo/` — конфигурация Kilo, исполнитель пишет в него только по подтверждению
пользователя): `scratch/gan-cycle/` (в `.gitignore` через `/scratch/`) с подпапками `tools` (скрипты runbook),
`work` (smoke-копии ноутбуков и их выходы) и `console` (консольный вывод фоновых прогонов).

**Питание на время этапов 2–5** (только от сети; прежние значения записать до изменения). Сон от сети на этой
машине уже «никогда» — только проверить (`powercfg /query SCHEME_CURRENT SUB_SLEEP STANDBYIDLE`), не задавать.
Отключение диска — «никогда» (`powercfg /change disk-timeout-ac 0`; было 1 200 с), избирательная приостановка
USB — выключена (`powercfg /setacvalueindex SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3
48e6b7a6-50f5-4782-a5d4-53bb8f07e226 0`, затем `powercfg /setactive SCHEME_CURRENT`; было 0x1). После этапа 5 —
вернуть (1 200 с и 1) и проверить теми же `/query`. Если пользователь против — продолжать без изменений
(`--resume` остаётся страховкой).

**Хранилище пула.** С этапа 0 до конца этапа 6 ни один прогон не передаёт `refresh_index=true` (он пересканирует
всё и перезапишет кэш индекса), а `.env` не переключается обратно на `X:` после среза на `G:` — иначе будет
перезаписан `dicom-index-2e39eee088d4.parquet`, единственная запись состава пула базлайна и списка 33 известных
испорченных файлов; оба файла с ключом `2e39eee088d4` остаются как есть. `gan-pool` не запускается, пока существует
`G:\Datasets\sync.ffs_lock`. С этапа 0 до конца этапа 6 никто не должен удалять или перезаписывать клипы пула на
`G:` (зеркальная синхронизация делает и то, и другое); добавление новых файлов безвредно: замороженные файлы пула и
кэш индекса держат все прогоны на одном снимке.

**Контрольный список этапа 1, в порядке выполнения:**

1. `tests/helpers.py`, `tests/conftest.py`: временные теги DICOM, `CYCLE_CLIP_SPECS`, `build_cycle_corpus`,
   фикстуры `cycle_corpus`, `cycle_split_dir`, `make_gan_cfg`; существующие тесты зелёные.
2. `src/echocg_osc/cine.py` + `tests/test_cine.py`.
3. `transforms.py` (`SelectCycleFramesd`, `RandSelectCycleFramesd`, адаптеры, `collate_cycle_clips`,
   `build_cycle_chain`, `compose_cycle_dataset`), `mimic_echo.py` (`seeded_subset`, `build_cycle_dataset`) +
   `tests/test_transforms.py`.
4. `config.py` (`GanConfig`, поле `gan`, валидаторы), `configs/gan.yaml` + `tests/test_config.py`.
5. `src/echocg_osc/gan.py` + `tests/test_gan.py`.
6. Три правки `train.py` + `tests/test_train.py`.
7. `src/echocg_osc/train_gan.py` + `tests/test_train_gan.py`.
8. `cli.py` (`train-gan`, `gan-pool`), `scripts/run_gan.ps1`, `README.md`.
9. Ноутбуки: параметризация двух, новый `notebooks/gan_cycle_diagnostics.ipynb`; только статические проверки
   (`nbformat.validate`, уникальные id ячеек, ruff по ячейкам, имена выходов с префиксом `gan`); выполнения
   пока нет — прогонов ещё не существует.
10. `notes/gan_cycle_handover.md` — журнал с командами этапов 0–6.

| Этап | Содержание |
|---|---|
| 1a | `uv run ruff format src tests scripts` (исправляет и дрейф `splits.py`), затем `uv run ruff check src tests scripts`, `uv run ruff format --check src tests scripts`, `uv run pytest` — всё зелёное, существующие 175 тестов проходят. |
| 0 | После ворот данных. `.\scripts\run_gan.ps1 -Stage Pool` (то есть `uv run echocg gan-pool --set refresh_index=true`) — **в фоне**, ≈ 1–2 ч на USB-HDD: сначала SHA-256 ≈ 500+ ГБ — около часа без единой строки вывода, это не зависание (судить по CPU и I/O процесса), затем заголовки ≈ 120 тыс. файлов (прогресс в лог каждые 5 000). Пересборка индекса DICOM, аудит времени, заморозка пула, сводка. Проверить: созданы `dicom-index-d1600474f248.parquet` и `checksums-d1600474f248-e114ad735708.parquet`, оба файла с ключом `2e39eee088d4` остались с прежними датами; все 59 560 файлов базлайна — в новом индексе; испорченных сверх известных 33 нет (прерванные докачки базлайна могут повториться); `unverified` — 0. Сверить с базлайном: **val — ожидается 5 696**, строка мониторингового подмножества `256 clips (51 annotated, 205 label-free)` из `runs/full-d3-*/train.log`; расхождение val — записать в заметку (решение 17 тогда «не проверено»: кэшированный экспорт VAE больше не соответствует), не останавливать. **Train ожидается другим:** ≈ 111 тыс. на момент планирования против 53 864. **Останов и сообщение автору**, если однокадровых > 25 %, годных < 70 %, есть нечитаемые заголовки, испорченные файлы сверх известных или отсутствует любой из 59 560 файлов базлайна. Числа сводки — в заметку. |
| 2 | `.\scripts\run_gan.ps1 -Stage Fast`: `gan-fast-512` (`max_train_clips=512`, `steps_fade=20`, `steps_stab=40`, `val_every=20`, путь `chain`, few-shot включён) и `gan-fast-512-buffer` (то же + `gan.sampling=buffer`, `gan.val_fewshot=false`); 280 шагов, девять сегментов 14→224, каталог §8 задачи, `COMPLETE` у обоих. Первый прогон на реальных данных: проверить, что обучение идёт, потери конечны, SVD на GPU работает, `val_fewshot_acc` записан, каталог и логи соответствуют §8. |
| 2b | Smoke ноутбуков на подмножестве (копии в scratch, выходы в scratch): оба few-shot в режиме `gan` с прогоном-подставкой `gan-fast-512`, ноутбук диагностики — с подставкой и двумя базовыми энкодерами; регрессия `RUN_FAMILY="vae"` — если есть кэш экспорта (решение 17). |
| 3 | Из `metrics.jsonl` обоих профилей (`summarize_metrics`): время шага и `train_data_wait_frac` по разрешениям. **Ворота:** ожидание данных > 30 % у `chain` — дальше вести все прогоны в `buffer` (иначе оставить `chain`). Прогноз: `Σ длины сегментов × время шага + 9 × t_fewshot + 102 × t_monitor + заполнение кэша`. Если превышает возможности машины — сокращать число шагов (не разрешение); решение — в заметку и автору до этапа 5. Для ворот покрытия — в заметку: среднее время шага по разрешениям из обоих профилей и выбранный путь выборки; время заполнения кэша профиля (511 клипов, 16 потоков) → секунд на клип (`c`); `train_data_wait_frac` по разрешениям; время одной оценки few-shot. |
| 4 | `.\scripts\run_gan.ps1 -Stage Pilot -Sampling <выбранный>` — с расписанием задачи (кэш и шаги пилота воротами покрытия не меняются): MobileNetV4-Conv-S, 2 048 клипа, `steps_fade=300`, `steps_stab=500` (3 700 шагов), λ ∈ {0, 0.1, 1, 10}. Критерий — `val_fewshot_acc` последнего сегмента при отсутствии вырождения (`val_cycle_relative_radius` не к нулю, `val_cycle_angle_error_deg` убывает по сегментам 224). Таблица и выбор — в заметку. Когда кэш пилота (2 047 клипов) заполнен — измерить private bytes процесса python и уточнить `m` в таблице ворот покрытия; если выбранный `N` больше не помещается с ≥ 15 ГБ свободной ОЗУ — остановиться и спросить снова. |
| 5 | Только после ответа на воротах покрытия, с выбранным расписанием (`-CacheNum` / `-ReplaceRate` / `-StepsFade` / `-StepsStab` обёртки). Сначала только `gan-full-mnv4-lam<λ>`; по `summarize_metrics` убедиться, что обучение идёт (точности D не в насыщении, `train_l_rec` убывает внутри сегментов, нормы градиентов конечны, `val_fewshot_acc` не разваливается). Затем `.\scripts\run_gan.ps1 -Stage Full -LambdaCyc <λ> -Sampling <выбранный>` с теми же параметрами расписания: остальные три. `config.yaml` каждого полного прогона несёт выбранные `cache_num`, `replace_rate`, `gan.steps_fade`, `gan.steps_stab`. |
| 6 | Экспорт и few-shot двумя ноутбуками, затем ноутбук диагностики; выполнение — через `run_notebook.py` из runbook CAMEO (`uv run --with nbclient --with ipykernel python run_notebook.py <ноутбук> <каталог ядра> <лог>`; листинги `run_notebook.py` и `insert_conclusions.py` переносятся в заметку). Выводы — из сохранённых таблиц, в конце; заметка закрывается. |

**Ворота покрытия (после этапа 3, до этапа 5; этап 4 их не ждёт).** Пул вдвое больше базлайна, а окно кэша — то
же. Полный прогон видит не более `min(P, N + U·R)` различных клипов, где `P` — годные для цикла клипы train,
`N = cache_num`, `L = N // batch_clips` — шагов на «эпоху» кэша, `S = steps_stab + 4·(steps_fade + steps_stab)` —
шагов оптимизатора (шаг D с парами E/G — один шаг), `U = floor(S / L)`, `R = min(ceil(N·replace_rate), P − N)`.
Каждый клип окна за «эпоху» достаётся примерно один раз, значит на каждом различном клипе обучение проходит
≈ один раз, пока окно не замкнётся. С расписанием задачи (N = 10 240, 0.025, S = 51 000): `L = 640`, `U = 79`,
`R = 256`, не более **30 464** различных клипов — ≈ 64 % цикл-пула размера базлайна и ≈ 31 % этого; VAE-базлайн
сделал 1.38 прохода по своим 53 864 клипам. Исполнитель строит пользователю таблицу только по измеренным
величинам: `P` — из `gan-pool.json`; среднее время шага `t` и `c` (секунд на клип заполнения кэша) — из этапов
2–3; ОЗУ на клип `m ≈ 4.2 МБ` (43 ГБ на 10 240 клипов; уточняется по private bytes процесса пилота). Строки:
`N` ∈ {10 240, 12 288, 14 336, 16 384} × `replace_rate` ∈ {0.025, 0.05, 0.075, 0.10} × множитель шагов ∈
{1, 1.5, 2}. Колонки: различных клипов и доля `P`; проходы по `P`; ОЗУ ≈ `N·m + 18 ГБ` (окна few-shot и процесс);
время замены за «эпоху» `R·c` против её длительности `L·t`; время прогона ≈ `S·t` + девять оценок few-shot +
мониторинг + заполнение `N·c`. Потолок ОЗУ на этой машине (≈ 106 ГБ свободно): `N` = 16 384 → ≈ 87 ГБ,
практический предел; `N` = 20 480 не помещается. Примеры при `S` = 51 000: `N` 10 240 с rate 0.05 → 50 688
клипов; с rate 0.10 → 91 136; `N` 16 384 с rate 0.05 → 56 564; шаги × 2 с кэшем задачи → 50 944. Пользователь
выбирает `N`, `replace_rate` и бюджет шагов для четырёх полных прогонов (либо оставляет расписание задачи);
таблица и выбор — в заметку как осознанное отступление от §13 задачи. До ответа этап 5 не начинается.

**Ожидаемые числа (ориентир по build-ноутбуку и по датасету на 10.12.2026, уточняется этапами 0 и 2–3):**
train-side datalist ≈ 111–116 тыс. (пул базлайна — 53 864; всё сверх — без меток, от пациентов вне манифестов
EchoView); цикл вмещают ≈ 88.5 % из них (доля по выборке build-ноутбука) → цикл-пул ≈ 98–103 тыс.; val — 5 696
(не изменился), из них годных ≈ 5 000, мониторинг ≈ 225 из 256. Полный прогон MobileNetV4-Conv-S ≈ 10–11 ч
(пересчёт с коэффициентом ≈ 6; сегменты 224 дают ≈ 7 ч), четыре прогона ≈ 2 суток GPU; пилот ≈ 1.5 ч на λ (из
них ≈ 45 мин — девять оценок few-shot), четыре значения ≈ 6 ч; профили этапа 2: ≈ 1 ч (`gan-fast-512`, почти всё
— девять оценок few-shot) и ≈ 10 мин (`gan-fast-512-buffer`); ОЗУ ≈ 60 ГБ из 128 (кэш train ≈ 43 ГБ + окна
few-shot ≈ 15 ГБ). Размер пула на времена прогонов и ОЗУ не влияет; всё измеряется на этапах 0 и 2–3 (пропускная
способность USB-HDD на замерах планирования не проверялась — синхронизация писала на диск).

**Коммиты — только по указанию пользователя:** (1) `gan: cycle sampling, progressive GAN and train-gan` — `src`,
`configs/gan.yaml`, `tests`, `scripts/run_gan.ps1`, `README.md`; (2) ноутбуки и заметка; (3) артефакты `gan_*` и
заметка с числами. Коммит (1) спрашивается у пользователя сразу после этапа 1a, до первого прогона на реальных
данных: иначе каждый `env.txt` назовёт `2712eb3` — коммит без GAN-кода (§8, «Провенанс»); push — только по
отдельному указанию.

## 7. Валидация

- `uv run ruff check src tests scripts`, `uv run ruff format --check src tests scripts`, `uv run pytest` — зелёные
  (CI: CPU, без данных).
- Соответствие критериям §14: выборка кадров → `test_cine.py`, `test_transforms.py`; ограничение цикла →
  `test_gan.py::cycle_*`; G и D → `test_gan.py::generator/discriminator*`; adversarial-потери → численный пример;
  чекпоинт → `export.load_encoder`, `load_run_config`; воспроизводимость и независимость от меток →
  `test_train_gan.py`; быстрый профиль → этап 2; полные прогоны → четыре каталога с `COMPLETE`, `final.pt`,
  девятью сегментными чекпоинтами, `metrics.jsonl`; оценка → `gan_*` в `artifacts/paper/`, хеши `vae_*` не
  изменились, заметка закрыта.
- Реальные данные: этап 0 (состав совпал с ожидаемым или остановлен), этап 2 (девять сегментов 14→224 обоими
  путями выборки, каталог §8 задачи).
- Этап 0: созданы `dicom-index-d1600474f248.parquet` и `checksums-d1600474f248-e114ad735708.parquet`,
  `gan-pool.{train,val}.txt`, `gan-pool.json`; файлы с ключом `2e39eee088d4` не тронуты; сводка — в заметке.
- Ворота покрытия: таблица и явный выбор пользователя — в заметке; `config.yaml` каждого полного прогона несёт
  выбранные `cache_num`, `replace_rate`, `gan.steps_fade`, `gan.steps_stab`; `env.txt` каждого прогона называет
  коммит, содержащий GAN-код.
- Ноутбуки: статические проверки (этап 1), smoke на подмножестве (этап 2b), полный прогон (этап 6).
- Питание: после этапа 5 отключение диска — снова 1 200 с, приостановка USB — снова включена (проверка `/query`).

## 8. Риски и подводные камни

- **Устойчивость GAN.** Требование 9: при неустойчивости — остановиться и сообщить автору; менять функцию потерь,
  сопряжение и состав слагаемых нельзя. Предупреждение D — только в лог.
- **Время GPU.** Проходы G на 224 (fp32, 144 кадра) — ≈ 85 % времени шага: узкое место. Первый кандидат на
  ускорение без изменения математики — повторное использование графа шага E в шаге G (сэкономит один проход
  `G(h)` с backward на раунд); применяется только по результатам этапа 3.
- **Пропускная способность данных.** Путь `chain`, вероятнее всего, не пройдёт ворота этапа 3; путь `buffer`
  читает `dataset._cache[i]` (приватное поле MONAI, версия закреплена в `uv.lock`) — задокументировать в
  docstring.
- **Память.** ≈ 60 ГБ ОЗУ на прогон; два прогона параллельно не запускать.
- **Маски на 14×14:** nearest по маске может дать пустую маску у узкого сектора — нормировка на сумму масок батча
  это допускает; предупреждение — только при пустых масках во всём батче.
- **Заголовок ≠ фактическая длина клипа** — позиции обрезаются (§5.3), без падения.
- **Смета §13** не учитывает `enc_gen_rounds = 2`: фактически ≈ 14.7 млн проходов энкодера fwd+bwd, а не 7.3 млн.
- **USB-HDD `G:`** — вращающийся диск на USB: случайное чтение медленное; простой (отключение диска через
  1 200 с) и приостановка USB могут застопорить или отключить устройство посреди прогона. После заполнения кэша
  прогон читает только клипы замены, так что риск невелик; питание снимается на этапы 2–5 (§6), остальное покрывает
  `--resume`. Отключение кабеля или смена буквы диска — поправить `.env`; кэши индекса привязаны к пути корня и
  строятся заново (≈ 1–2 ч). Пропускная способность `G:` и её влияние на длительность этапа 0, заполнение кэша и
  `train_data_wait_frac` — замеры этапов 0 и 2–3.
- **Пул вдвое больше базлайна.** Обучающий пул ≈ 111 тыс. клипов против 53 864; всё сверх — без меток, от
  пациентов вне манифестов EchoView; val не изменился. С расписанием задачи прогон видит ≈ 31 % пула, пока ворота
  покрытия (§6) не решат иначе. Больший кэш стоит ОЗУ (потолок `N ≈ 16 384`), большая частота замены или больше
  шагов — времени. Расхождение с базлайном и покрытие выбранного расписания раскрыть в заметке.
- **Провенанс.** `git_commit` в `env.txt` — хеш HEAD без пометки незафиксированного дерева: прогон, обученный на
  незафиксированном коде, назовёт коммит, в котором GAN-кода нет. Поэтому код коммитится (по указанию пользователя)
  сразу после этапа 1a, до первого прогона на реальных данных; при отказе в заметке фиксируется
  «незафиксированное рабочее дерево поверх `2712eb3`».
- **Движущаяся цель.** NAS растёт, пока `G:` зеркалируется; срез — то, что дошло до `G:`. Замороженные файлы пула
  и кэш индекса держат все прогоны на одном снимке; удалять или перезаписывать клипы пула на `G:` нельзя (§6).
- **Молчаливое хеширование** этапа 0 — около часа без вывода; это не зависание (судить по CPU и I/O процесса).
- **Многодневная сессия.** Сон машины, перезагрузка, обновление драйвера прерывают прогон: сон отключён (условия
  входа), `last.pt` пишется раз в 500 шагов, `--resume` восстанавливает всё, кроме состава кэша. Прогон, который
  отслеживает только сессия агента, завершается вместе с ней — запуск переживает сессию (§6, «Долгие прогоны»).
- **Воспроизводимость на GPU** приблизительная (`cudnn.benchmark=True`, как в базлайне); точная — в тестах на CPU.
- **Кэш пилота почти статичен:** при 2 048 клипах и `cache_num=10240` в кэше 2 047 клипов, за «эпоху» (127 шагов)
  заменяется один клип — за 3 700 шагов пилот видит ≈ 2 076 клипов. Это следствие параметров пилота в задаче;
  критерий λ сравнивает прогоны между собой, а не с полным обучением.
- **`RunPaths.create`** без `resume` удаляет `checkpoints/` прогона без `COMPLETE` — имена прогонов не повторять.

## 9. Открытые вопросы, сверка со статьёй, непроверенное

Для автора (не блокируют этап 1):

1. **Статья 2.2.4:** «let c be their mean» → среднее `h_0..h_7` (решение §2); в задаче §6 — та же правка.
2. **Три или четыре слагаемых цикла:** в §8 «трёх слагаемых цикла», в §9 «четыре» — логируются все четыре.
3. **Смета проходов энкодера** в §13 без учёта `enc_gen_rounds` (см. §8).
4. Заполняются после прогонов: λ_cyc (этап 4), число обучающих клипов (этап 0), ограничение для EfficientNet-B0
   (вопрос автора).

Рабочие решения, меняемые одной строкой: усреднение skip в D (avg-pool против nearest), ориентация траекторий на
рисунке, способ отбора клипов для рисунка, включение строк VAE всех четырёх энкодеров (сейчас — двух).

**Чего план не проверял** (закрывается указанными этапами):

| Что | Этап |
|---|---|
| Состав данных на `G:` на срезе (доля однокадровых, годных, нечитаемые заголовки) — известен только по локальной копии build-ноутбука | 0 |
| Состав val на срезе: остаётся ли 5 696 клипов (NAS рос во время планирования) | 0 |
| Пропускная способность USB-HDD `G:` и её влияние на длительность этапа 0, заполнение кэша и `train_data_wait_frac` | 0, 2, 3 |
| Реальное покрытие пула (`P`, секунд на клип заполнения `c`, ОЗУ на клип `m`) для таблицы ворот покрытия | 0, 2–4 |
| Время шага на RTX 5090 и доля ожидания данных для обоих путей выборки | 2, 3 |
| `torch.linalg.svd` на CUDA для пакета 9 × 128 | 2 |
| Прогноз длительности полного прогона (≈ 10–11 ч) — пересчёт с RTX 4060 Laptop | 3 |
| Байт-в-байт воспроизводимость таблиц `vae_*` параметризованными ноутбуками | 2b |
| Устойчивость GAN на полных данных | 5 |
| Помогают ли базе VAE дополнительные данные — намеренно не исследуется (указание пользователя, 10.12.2026) | — |
