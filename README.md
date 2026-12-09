# Next-Action Prediction in Age of Empires II

Group project for **AI and Visualization** (JKU Linz, WS 2026) – Group *Vieso*

We train a small transformer to predict a player's next action in Age of Empires II and use visual analytics to understand **when** it fails (Phase I) and **why** (Phase II).

---

## Task

We predict a player's next action (build, research, train) from their previous actions, using an object-centric event log of 1,000 matches. The model outputs a probability distribution over all action types (top-k predictions).

Attack actions and match outcomes are not part of the dataset and are therefore excluded.

## Data

| Source | Description |
|---|---|
| [Zenodo 13365584](https://zenodo.org/records/13365584) | OCEL 2.0 event log of 1,000 AoE2 matches (~2.4M events). We use the SQLite version. |
| [aoe2techtree at commit `9d2f8987b2852695e997cc8ca4bee077108d1fbc`](https://github.com/SiegeEngineers/aoe2techtree/tree/9d2f8987b2852695e997cc8ca4bee077108d1fbc) (2023-12-15) | **Primary game rules**: the tech tree as of the end of the replay period. `data.json`, the English string table and `js/techtree.js` (producers, prerequisite links) are stored in `data/raw/aoe2techtree_2023/`. |
| [aoe2techtree.net/data/data.json](https://aoe2techtree.net/data/data.json) (2026) | **Fallback** for fields the 2023 files lack. `data/raw/data.json` plus the string table and per-civ tree files in `data/raw/aoe2techtree/`. |

data.json and both tech tree snapshots are included. `scripts/00_fetch_techtree.py` downloads them again (the 2023 files from the commit above) and writes a `manifest.json` with SHA-256 hashes into each folder.

## Model

- **Main model:** small causal (decoder-only) transformer, ~0.5–1M parameters, trained from scratch in PyTorch.
  - Input: the last up to 128 actions plus game time
  - Output: probability distribution over ~269 action types
- **Baseline:** trigram (Markov) model with backoff, which only sees the last two actions. Where the transformer beats the baseline, it must be using longer context.

## Analysis plan

### Phase I – Model behaviour (black box)

We compare predictions with the actual next actions and analyse when the model fails, e.g.:

- after age-ups
- for rare actions (unique units)
- for specific openings

Main views:

- **Prefix tree of build orders**, coloured by error rate
- **Session timelines** (correct / wrong predictions over game time)
- **Calibration plots** (confidence vs. actual accuracy)
- Comparison with the trigram baseline

### Phase II – Model internals

To explain the patterns found in Phase I:

- Attention patterns
- Action embeddings (UMAP)
- Probing of hidden states for the current age
- Training checkpoints

## Model, predictions and explorer (Phase I, AI-aided pair)

Built on top of the training export; decisions, results and the column list of `predictions.parquet` are in
[`doc/model.md`](doc/model.md), the AI interaction record in [`ai-interactions/`](ai-interactions/).

```bash
.venv/bin/python scripts/10_train.py          # transformer, checkpoints in models/transformer_v1/ (~12 min CPU)
.venv/bin/python scripts/11_predict.py        # data/processed/predictions.parquet incl. plausibility join
.venv/bin/python scripts/12_explorer_data.py  # explorer/data.js; then open explorer/index.html in a browser
```

First run (test split, repetitions collapsed): transformer top-1 41.9 % / top-5 78.9 %, trigram reference on the same
target 36.7 % / 67.0 %. `models/transformer_v1/` (all checkpoints) and `data/processed/` (incl. `predictions.parquet`) are committed, so Phase II runs without retraining; do not re-run the export or training, a new `vocab.csv` invalidates the checkpoints. `aoe2.db` is not committed (too large); `scripts/run_all.py` rebuilds it, it is only needed for the plausibility join.

## Behaviour clusters and trigram baseline (Phase I, human-only pair)

The human-only pair worked on the same model, the same split and the same target. The clustering was done in
the human-only role but with declared AI support, see
[`ai-interactions/2026-12-09-phase1-strategies.md`](ai-interactions/2026-12-09-phase1-strategies.md).

```bash
.venv/bin/python scripts/trigram_baseline.py     # trigram reference on the same target
jupyter lab notebooks/common_behaviours.ipynb    # session clusters vs. model error
```

| Part | Question | Outputs |
|---|---|---|
| `trigram_baseline.py` | How much of the next action is explained by the last two actions alone? The reference the transformer is measured against; its columns (`tri_*`) are joined into `predictions.parquet`. | `tri_*` columns in `data/processed/predictions.parquet` |
| `common_behaviours.ipynb` | Do sessions fall into recurring opening behaviours (k-means on the decision sequences, silhouette for k), and does the model's error rate differ between those clusters? | `reports/cluster_vs_model.csv`, `reports/cluster_vs_model_ci.png` |

Note: the two cluster outputs are written by the notebook, but are not committed.

## Model internals for Phase II

`scripts/30_extract_internals.py` runs the final checkpoint over the val and test sessions and writes the model
internals both pairs work with. The output is committed, so a pull is enough; re-running takes about 10 s.

```bash
.venv/bin/python scripts/30_extract_internals.py   # data/internals/
```

| File | Contents |
|---|---|
| `index.parquet` | One row per target step (val + test, 42,049 rows): `split`, `session_id`, `step`, `age`, `minute`, `age_prev`, `minute_prev`, … |
| `hidden.npz` | `layer_0` (embedding incl. minute and run length) … `layer_4` (output of block 4), each rows × 128 |
| `attention.npz` | Test only, `layer_0` … `layer_3`, each rows × 4 heads × 128; last axis = steps back (0 = last action seen), `attention_rows` maps to the index |
| `embeddings.npz` | Input embedding and output head of all checkpoints, sorted by training step |

Row *i* of `index.parquet` is row *i* of every array. The windowing is the one of `11_predict.py`, so the test rows
line up with `predictions.parquet` (the script checks this). `age`/`minute` belong to the predicted step,
`age_prev`/`minute_prev` to the last action the model has seen; only the latter are known to the model.

## Checkpoint trajectories (Phase II, AI-aided pair)

When during training does the transformer pull ahead of the trigram, and for which actions? Uses only the saved
checkpoints and the test split, with no retraining; `vocab.csv`, `predictions.parquet` and `split.csv` are
untouched.

```bash
.venv/bin/python scripts/31_checkpoint_curve.py        # reports/checkpoint_curve.csv
.venv/bin/python scripts/32_checkpoint_per_action.py   # data/processed/checkpoint_per_action_rows.parquet
.venv/bin/python scripts/33_plot_checkpoint_curves.py  # figure, from the two gap tables
```

| Script | Question | Outputs |
|---|---|---|
| `31_checkpoint_curve.py` | Top-1, top-5 and mean `p_true` of all 37 step/epoch checkpoints and `best.pt` on the test split, scored with the windowing of `11_predict.py`. | `reports/checkpoint_curve.csv` |
| `32_checkpoint_per_action.py` | The same per row, keeping `true_action` and `true_token`, so the comparison can be broken down by action instead of the three coarse groups. | `data/processed/checkpoint_per_action_rows.parquet` |
| `33_plot_checkpoint_curves.py` | Two-panel figure: overall transformer vs. trigram over the training steps, and the per-token gap. | `figures/phase2_checkpoint_trajectories.png` |

Check: `best.pt` (epoch 24, step 888) reproduces the stored predictions exactly (top-1 41.85 %, top-5 78.87 %,
mean `p_true` 0.2797). The per-token gaps carry bootstrap intervals (400 resamples, seed 0). The averages hide
the effect: at the end of training the transformer is still behind the trigram on the two most frequent tokens,
Villager (-2.4 pp [-3.3, -1.7]) and Farm (-3.1 pp [-4.7, -1.4]).

Note: `reports/checkpoint_gap.csv` and `reports/checkpoint_per_token_gap.csv` are committed results; the step
that derives them from scripts `31` and `32` was run outside the repository. The figure of script `33`
written to the root of `figures/` and is committed as `figures/phase2/phase2_checkpoint_trajectories.png`.

Main results: the transformer passes the trigram after only 64 training steps. It learns the standard opening
first (Lumber Camp lead +25.8 pp by step 128) and the age-up clicks from step 256 on, ending at +36.7 pp for the
Feudal click and +29.5 pp for the Castle click. Fixed routines are learned early and age-up timing late.
AI use for this part: [`ai-interactions/2026-12-05_phase2_checkpoints.md`](ai-interactions/2026-12-05_phase2_checkpoints.md).

## Action embeddings (Phase II, AI-aided pair)

How does the model organise the action vocabulary, and how does that organisation form during training? Reads
`data/internals/embeddings.npz` (input embedding and output head of all 38 checkpoints) and `vocab.csv`.

```bash
jupyter lab notebooks/best-embeddings.ipynb   # UMAP of the action embeddings over all checkpoints
```

| Output | Contents |
|---|---|
| `reports/action_embedding_umap.json` | UMAP coordinates per action and checkpoint |
| `reports/action_embedding.html` | Interactive view of the embedding over the training steps |

## Age probing (Phase II, human-only pair)

Is the current age linearly readable from the hidden states, and does the model know more than the game clock?

```bash
.venv/bin/python scripts/40_probe_age.py      # probe, baselines, Feudal alignment, Phase I link
.venv/bin/python scripts/41_probe_slides.py   # slide versions of both figures
```

| Script | Question | Outputs |
|---|---|---|
| `40_probe_age.py` | Multinomial logistic probe per layer on `age_prev`, trained on val and evaluated on test. Baselines: the game clock (most common age per `minute_prev`) and the majority class. The layer is chosen by session-grouped CV on val, never on test. Plus the alignment around the Feudal Age command and the link to the Phase I error. | `reports/probe_age.csv`, `probe_feudal.csv`, `probe_link.csv`, `probe_age.md`, `figures/phase2/probe_layers.*`, `probe_feudal.*` |
| `41_probe_slides.py` | Slide versions (16:9), every number read back from the reports. | `figures/phase2/probe_layers_slide.*`, `probe_feudal_slide.*` |

95 % CIs from a bootstrap over test sessions (1,000 resamples, seed 42), the same resamples for every method.
Main results: balanced accuracy rises from 87.8 % [85.8, 89.9] in the embedding to 95.1 % [94.1, 96.1] after
block 4, and the best layer beats the clock baseline by 13.9 pp [10.7, 17.1], most clearly in Imperial Age
(recall 91.9 % vs. 58.6 %). Steps where the probe misreads the age carry a 15.3 pp higher top-1 error, but not
inside the Feudal window, so a misread age does not explain the error rise found in Phase I (H2). AI use for
this part: [`ai-interactions/2026-12-08_phase2_probing.md`](ai-interactions/2026-12-08_phase2_probing.md).

## Attention (Phase II, human-only pair)

Three scripts on top of `data/internals/` (run `30_extract_internals.py` first only if `data/internals/` is missing).
Each runs in a few seconds and needs `matplotlib` (in `requirements.txt`).

```bash
.venv/bin/python scripts/42_attention_lookback.py   # how far back the model looks, correct vs. wrong
.venv/bin/python scripts/43_attention_feudal.py     # attention around the Feudal Age click
.venv/bin/python scripts/44_attention_slide.py      # slide figure from the numbers of script 43
```

| Script | Question | Outputs |
|---|---|---|
| `42_attention_lookback.py` | How many actions back until half of the attention is used up ("half distance"), per layer, correct vs. wrong predictions? Only steps with ≥ 32 actions of history, because early steps have little history and are easier. | `figures/phase2/attention_lookback.png`, `reports/attention_lookback.csv` |
| `43_attention_feudal.py` | Around the first Feudal Age command (same anchor as `21_ageup_view.py` and the probe): attention on the click after it happened, attention per action before it, early vs. late age-ups. Compared with the even share (1 / visible positions). | `figures/phase2/attention_feudal.png`, `reports/attention_feudal.csv`, `reports/attention_feudal_actions.csv` |
| `44_attention_slide.py` | Two-panel slide version of script 43 in the style of `41_probe_slides.py`. | `figures/phase2/attention_feudal_slide.png` / `.svg` |

Test split only; attention averaged over the 4 heads; 95 % CIs from a bootstrap over sessions (1,000 resamples).
Main results: half of the attention lies within ~12 actions in layer 1 and ~36 in layer 4, and wrong predictions
look as far back as correct ones (difference ≤ 1.2 actions). One step after the Feudal click the last layer puts
33 % of its attention on the click itself (4.6× its even share, still 3.4× after 10 steps); before the click layer 1
looks at Mill and Loom (2.5× and 2.8×), layer 4 mostly at villagers. AI use for this part:
`ai-interactions/2026-12-08_phase2_attention.md`.

## Repository structure

```
├── ai-interactions/    # AI interaction records, one file per part, Phase I and Phase II
├── data/
│   ├── raw/            # OCEL SQLite from Zenodo (not committed), data.json, tech tree snapshots
│   ├── manual/         # hand-kept mappings, rules and civ group labels (with evidence)
│   ├── processed/      # aoe2.db and the training export (generated, not committed)
│   └── internals/      # hidden states, attention and embeddings of the trained model (committed)
├── doc/                # model.md, setup_prompt.md, agent prompts and answers of the pipeline phases
├── explorer/           # interactive build-order explorer (index.html + generated data.js)
├── figures/
│   ├── phase1/         # figures of the black-box analyses
│   └── phase2/         # figures of the internals analyses
├── models/             # transformer_v1: best.pt and 37 training checkpoints
├── notebooks/          # behaviour clusters (Phase I) and action embeddings (Phase II)
├── presentation/       # final slide deck
├── reports/            # generated reports and result tables of every step
├── scripts/            # numbered by stage, see the table below
├── ai_reflection_midpoint.md
├── ai_reflection_final.md
└── README.md
```

### Who did what, and where the code is

Each part was carried out by one person; the pair roles swapped between the two phases.

| Phase | Part | Pair | Person | Code | AI record |
|---|---|---|---|---|---|
| I | Database and training export | AI-aided | Ralf | `scripts/00`-`08`, `02_schema.sql`, `aoe2_rules.py`, `aoe2_plausibility.py`, `run_all.py` | `phase1_data_pipeline.md` |
| I | Transformer, predictions, explorer | AI-aided | Fabian | `scripts/10`-`12`, `aoe2_model.py`, `aoe2_sequences.py`, `aoe2_trigram.py`, `explorer/` | `2026-11-08_phase1_setup-and-model.md` |
| I | Age-up behaviour (H2) and calibration (H3) | AI-aided | Ralf | `scripts/20`-`25` | `2026-12-06_phase1_h2_h3_ageup_calibration.md` |
| I | Trigram baseline | human-only | Shahab | `scripts/trigram_baseline.py` | - |
| I | Behaviour clusters | human-only | Abdulrahman | `notebooks/common_behaviours.ipynb` | `2026-12-09-phase1-strategies.md` (declared AI use) |
| II | Internals extraction (shared groundwork) | human-only | Fabian | `scripts/30_extract_internals.py` | `2026-12-05_phase2_extraction-script.md` (declared AI use) |
| II | Checkpoint trajectories | AI-aided | Shahab | `scripts/31`-`33` | `2026-12-05_phase2_checkpoints.md` |
| II | Action embeddings | AI-aided | Abdulrahman | `notebooks/best-embeddings.ipynb` | `2026-12-09-phase2-umap.md` |
| II | Age probing | human-only | Ralf | `scripts/40`-`41` | `2026-12-08_phase2_probing.md` (declared AI use) |
| II | Attention | human-only | Fabian | `scripts/42`-`44` | `2026-12-08_phase2_attention.md` (declared AI use) |

Script numbers follow the stages: `00`-`08` database, `10`-`12` model and explorer, `20`-`25` Phase I analyses,
`30` internals extraction, `31`-`33` checkpoints, `40`-`41` probing, `42`-`44` attention. Files named `aoe2_*.py`
are shared modules, not stages.

## Setup

Requirements: Python 3.11+ whose `sqlite3` module ships SQLite 3.38 or newer (check with `python3 -c "import sqlite3; print(sqlite3.sqlite_version)"`), about 2 GB of free disk space, and internet only if the tech tree snapshots are missing. Scripts 00–07 use only the standard library; the training export (08) needs `pyarrow`.

1. Clone the repository and create the environment:
   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```
2. Download `age_of_empires_ocel2.sqlite` (~890 MB) from [Zenodo](https://zenodo.org/records/13365584) and place it at `data/raw/age_of_empires_ocel2.sqlite`. Everything else is in the repository: `data/raw/data.json`, the tech tree snapshots in `data/raw/aoe2techtree_2023/` (primary) and `data/raw/aoe2techtree/` (2026 fallback), and the hand-kept decisions in `data/manual/`.
3. Build everything:
   ```bash
   .venv/bin/python scripts/run_all.py
   ```
   This takes about 80 s and ends with `11 of 11 checks passed` from `07_validate.py`. It runs the steps below in order and stops at the first failure.

   | Step | Script | Purpose | Runtime |
   |---|---|---|---|
   | – | `00_fetch_techtree.py` | Only if `data/raw/aoe2techtree*/` is missing: download the pinned tech tree files | ~1 min |
   | – | `01_explore.py` | Optional: profile the sources, write `reports/exploration.md` (not part of `run_all.py`) | ~45 s |
   | 1 | `03_load_static.py` | Apply `02_schema.sql`, load the game rules, write `reports/static_data.md` | ~15 s |
   | 2 | `04_load_replays.py` | Load matches, players, sessions, events and raw E2O links, write `reports/replay_load.md` | ~40 s |
   | 3 | `05_civ_inference.py` | Narrow down each session's possible civilizations, write `reports/civ_inference.md` | ~2 s |
   | 4 | `06_resources.py` | Starting resources, age over time, resource snapshots, plausibility validation, write `reports/resources.md` | ~15 s |
   | 5 | `07_validate.py` | Summary with pass/fail checks and known limitations, write `reports/validation.md` | ~10 s |
   | 6 | `08_export.py` | Training export (see below) | ~2 s |

   Runtimes are from one laptop run on the full log. All scripts are idempotent and never modify the source files. `03_load_static.py` on its own recreates all tables and so **wipes the replay data**; always rebuild with `run_all.py`. The database is about 730 MB, most of it the raw E2O links (`event_object_link`).

Outputs in `data/processed/` (not committed):

| File | Content |
|---|---|
| `aoe2.db` | One SQLite database with game rules, replay events, civ groups, ages and resource snapshots |
| `decisions.parquet` | One row per player decision (615,296): `session_id`, `match_id`, `seq` (index within the session), `token_id`, `object`, `action`, `time_s`, `minute`, `age`, `age_source`, `civ_group_id`, the four session flags, plus source ids |
| `vocab.csv` | 265 tokens: `token_id` (0-based, by frequency; no PAD/BOS reserved), `game_object_id`, `name`, `type`, `action`, `count` |
| `split.csv` | `train`/`val`/`test` = 800/100/100 matches, split by match (both players in the same split), seed 42 |

The export excludes nothing and collapses nothing: filter on the flag columns and decide on repetitions model-side. 63.9 % of decisions repeat the previous token of the same session (mostly runs of Villager).

> Everyone works with the same `aoe2.db` and export. Do not write your own parsing of the raw data.

## Database decisions

The evidence for each point is in `reports/exploration.md` and `reports/static_data.md`.

- **Rule source.** Game rules come from aoe2techtree at commit `9d2f898` (2023-12-15). The 2026 files are only a fallback for log names that 2023 cannot map (currently none) and a cross-check. Every static row has `source` (`2023`, `2026` or `manual`) and `source_detail`.
- **Unit upgrades** such as Crossbowman exist twice in `game_object`: as a `UNIT` and as the `TECHNOLOGY` that researches it (`upgrades_to` points to the unit). Research events map to the technology.
- **Name mapping** (`name_mapping`, per action) uses the methods `exact`, `normalized` (case and punctuation ignored, e.g. `DoubleBit Axe`) and `manual` (`data/manual/manual_mapping.csv`, each row with evidence). Decisions taken:
  - Queued `Camel Scout` → Camel Rider. A starting Camel Scout (CREATE_INITIAL) stays Camel Scout, a Gurjaras signal.
  - `Scutage` → Hauberk (tech 757), `Heavy Cav Archer` → Heavy Cavalry Archer.
  - The placeholder names `None` and the empty suffix → one `UNKNOWN` game object. The events are kept.
  - Animals and unknown starting objects (`Horse A` etc.) are marked as not being game objects.
- **Ambiguous names map to a generic ID:** the candidate most civs have, then the lowest tree ID. Spearman → 93 (not the Sicilian Donjon spearman 1786), Konnik → 1225 (Castle, not the Krepost version 1254). Pikeman and Halberdier are not ambiguous after this, because the normal and the Donjon versions share one upgrade tech.
- **Town Center**: building a TC (BUILD) → 621, the additional TC (Castle Age; Feudal for Cumans via `data/manual/manual_civ_overrides.csv`, from the 2023 civ help text). The starting TC (CREATE_INITIAL) → 109, the Dark Age TC. Plausibility checks must use the per-civ age in `civilization_object`. On maps without a starting TC, the first TC is built in the Dark Age.
- **Age and producer** vary by civ and are stored per civ in `civilization_object`. `game_object` holds the earliest age and the most common producer. Buildings are produced by the Villager (Fish Trap by the Fishing Ship). Where a civ lacks the usual building, the replacement shown by the tree links is used (Fortified Church for Monastery, Mule Cart for Lumber and Mining Camp, Folwark for Mill).
- **Prerequisites** (`dependency`) come from the links in the 2023 `js/techtree.js`, plus `data/manual/manual_dependencies.csv` for rules the layout does not encode: the age-up building requirements (e.g. Imperial Age needs 2 Castle Age buildings or a Castle). Rows sharing `req_group` are an "n of" group. Alternatives such as Farm after Mill *or* Folwark are 1-of-n groups.
- **Events whose OCEL objects are missing** from the source's `object` table (`UO` IDs, 3 % of events) are kept; `event.object_ref` is a plain text column.
- **Vocabulary.** `in_vocabulary = 1` only for COMMAND of QUEUE and RESEARCH and START of BUILD, without UNKNOWN: 265 game objects. CREATE_INITIAL, SET_GATHER_POINT, GATHER and all simulated START/COMPLETE events have `in_vocabulary = 0`.
- **Time.** `event.time_s` is seconds since the match's first event, in game time (Villager Start→Complete = 25 s = the game's train time). `event.seq` orders events within a second.
- **Main object of an event** (`event.object_ref`): the building or unit created (BUILD, CREATE_INITIAL), the villager (GATHER), or the producing building (QUEUE, RESEARCH, SET_GATHER_POINT). All raw links are kept in `event_object_link`.
- **Suspicious sessions are flagged, never deleted:** `short_match` (match spans < 300 s), `no_commands` (no COMMAND event), `outlier_commands` (more COMMAND events than the 99th percentile, currently > 1204), `has_unmapped_events` (a QUEUE/RESEARCH/BUILD event mapped to UNKNOWN).
- **Civ inference** (Phase 4). Candidates = civs whose `civilization_object` contains every in-vocabulary object the session used (ages ignored), intersected with start signals from `data/manual/start_signals.csv` (6 villagers → Chinese, 4 → Mayans, Llama → Incas, Eagle Scout → Aztecs/Incas/Mayans, Camel Scout → Gurjaras). A start signal counts only if the opponent does not show it too; otherwise it is treated as map-dependent. An empty set goes to the group `none`, and `session.civ_conflict` names the evidence that emptied it.
- **Civ group labels** live in `data/manual/civ_group_labels.csv` (key = sorted civilization IDs). `05_civ_inference.py` only appends rows for new keys and never rewrites existing labels; group ids follow the file order. Delete a row only if you really want that label regenerated. Labels: the civ name (1 civ), names joined by `/` (2-3), a description by shared or missing objects (4-10), `broad (N civs)` (11+).
- **Replacement buildings** are logged under the base name: a Polish Folwark appears as "Mill", an Armenian/Georgian Fortified Church as "Monastery" (verified with sessions that train Obuch or Warrior Priest). `data/manual/replacement_equivalents.csv` makes a logged base name count as *base or replacement* in civ inference and plausibility. Mule Cart is not included: there is no sign that it appears as Lumber or Mining Camp.
- **Resources** (Phase 5, `06_resources.py`, all `estimated = 1`). Costs are deducted at COMMAND for units and research (configurable: `--deduction-phase START`) and at START for buildings. Starting resources are 200/200/100/200 (`--start`), adjusted only for sessions narrowed to one civ (`data/manual/start_resources.csv`, from the 2023 help texts). `resource_snapshot` holds cumulative spending, the minimum gathered (spending beyond the start) and villagers trained so far at every vocabulary event.
- **The current age** (`session_age`) is the earlier of (first `Command Research <Age>` + research time from the 2023 tree) and (first use of an object that needs the age), never `Complete Research`. The source is stored. Object evidence matters: 5-10 % of sessions reach an age without any logged age command. **The Town Center (tree ids 109 and 621) is no age evidence** (`NO_AGE_EVIDENCE_TREE_IDS` in `aoe2_plausibility.py`, used by both `session_age` and the plausibility checker): on maps without a starting TC the first TC is built in the Dark Age, and the Cuman Feudal TC made every session with Cumans among its candidate civs reach Feudal Age at its first TC. Before this rule, 58 sessions were not in the Dark Age at their first decision and 87 switched age more than the research time before their age command (found by `scripts/20_ageup_check.py`); now 0 and 0. `scripts/24_age_metrics.py` prints these counts per split for the current build (for the old numbers, run it on a database built before this rule).
- **Plausibility** (`scripts/aoe2_plausibility.py`): `is_plausible(session_id, time_s, game_object_id)` returns `(ok, reasons)` with the reasons civ, age, prerequisite (incl. groups), producer and spending. Evidence only counts if it happened before `time_s`. The spending check uses an upper bound of 0.5 resources per villager-second (`--max-gather-rate`), calibrated as the smallest value that keeps spending alarms on real decisions under 0.5 %. It is a loose sanity bound, not an income estimate, and catches few implausible actions. Khmer are exempt from building requirements and identified Malay age up 66 % faster (2023 help texts). See `reports/resources.md` for the false-alarm rate on real decisions and the catch rate on random substitutes.

## Known limitations

- **Simulated times.** START and COMPLETE times were produced by the dataset authors, not observed. Each type has one fixed duration, 0 s for many, which is what a lookup table with missing entries would produce. Only the player decisions are reliable times: COMMAND, and START for buildings.
- **Research durations** in the log mostly match no rule version (13 % of research types match the 2023 or 2026 tree), so COMPLETE RESEARCH times are unusable.
- **Likely mislabeled civs.** Celts, Dravidians and Hindustanis (also Romans and Georgians) have no unique unit or tech anywhere in the log. Their events are probably mislabeled or dropped, so these civs cannot be identified.
- **Not in the log:** gathered amounts, unit deaths, damage, attacks and match outcomes. Villager counts are "trained so far", not alive. Gather events are task assignments, not income. Walls are never built in the log.
- **Civ, map and Elo** are not recorded and can only be inferred.
- **Game rules from general knowledge.** The age-up rules in `manual_dependencies.csv` come from general game knowledge, not from the tree files. That the Folwark (Poles) counts toward Feudal Age and the Fortified Church (Armenians, Georgians) toward Imperial Age is an assumption. Mule Cart, Krepost and Donjon are not modeled as age-up buildings.
- **No civ bonuses on costs or times.** Costs and times are the generic values (e.g. no cheaper Archery Range for Cumans, no faster villagers). Only the Cuman Feudal TC is overridden per civ.
- **No population data.** Neither data.json version has population cost or housing, so pop-cap checks are impossible.
- **Missing age commands.** The log lacks the age-up command in many sessions that clearly reached the age (e.g. 91 sessions reach Castle Age without a Castle Age command). The age estimate falls back to object evidence; age-based plausibility can still raise false alarms at the first use of an age-gated object.
- **Town Center is no age evidence** (see "Database decisions"). The price: a legitimate Castle Age TC no longer dates the age-up in sessions without a Castle Age command, so the age switches at the next age-gated object, a few seconds later in the one affected test session (1776: TC at 823 s, Monastery at 827 s, which the plausibility check now flags). Only the *first* TC of a session is exempt from the age check, so a second TC built in the Dark Age is flagged as implausible (test session 209 builds TCs at 436 s and 895 s and reaches Feudal Age at 1301 s).
- **Spending is overestimated** when production was cancelled (not in the log), and income from trade, relics, tributes and the market is unknown. Civ cost bonuses are not modeled.
- **Tree quirk.** The 2023 tree lists the Xolotl Warrior for Aztecs, Incas and Mayans at a Stable they do not have. It is kept as is, with a note in `source_detail`.

## Credits

Dataset: Liss, L., Elbert, N., Flath, C. M., & van der Aalst, W. M. P. (2024). *Object-Centric Event Log for Age of Empires Game Interactions*. Zenodo. https://doi.org/10.5281/zenodo.13365584 (CC BY 4.0)
