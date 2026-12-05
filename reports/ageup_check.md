# Age-up check of predictions.parquet (test split)

## 1. Columns

21,031 rows, 190 sessions, 34 columns.

| Column | dtype | Example (row 0) |
|---|---|---|
| `split` | str | `'test'` |
| `session_id` | int32 | `13` |
| `step` | int64 | `0` |
| `match_id` | int32 | `7` |
| `first_seq` | int32 | `0` |
| `last_seq` | int32 | `1` |
| `start_time_s` | int32 | `0` |
| `minute` | int16 | `0` |
| `age` | int8 | `1` |
| `run_length` | int64 | `2` |
| `true_token` | int16 | `0` |
| `true_object` | str | `'Villager'` |
| `true_action` | str | `'QUEUE'` |
| `top5_tokens` | object | `[0, 3, 25, 19, 78]` |
| `top5_probs` | object | `[0.899, 0.0413, 0.0236, 0.017, 0.0121]` |
| `p_true` | float32 | `0.8989421` |
| `true_rank` | int64 | `1` |
| `entropy` | float32 | `0.5013612` |
| `tri_top5_tokens` | object | `[0, 3, 25, 19, 78]` |
| `tri_top5_probs` | object | `[0.858, 0.0615, 0.0361, 0.0294, 0.0154]` |
| `tri_p_true` | float64 | `0.8575250836120402` |
| `tri_level` | str | `'trigram'` |
| `top1_token` | int64 | `0` |
| `top1_object` | str | `'Villager'` |
| `is_top1` | bool | `True` |
| `is_top5` | bool | `True` |
| `tri_top1_token` | int64 | `0` |
| `tri_is_top1` | bool | `True` |
| `tri_is_top5` | bool | `True` |
| `true_plausible` | bool | `True` |
| `top1_plausible` | bool | `True` |
| `top1_reasons` | str | `''` |
| `top5_n_plausible` | int64 | `5` |
| `checkpoint` | str | `'transformer_v1/best.pt@step888'` |

doc/model.md lists 34 columns. Documented but not in file: none. In file but not documented: none.

## 2. What one row is

One row = one **collapsed run** of identical consecutive decisions (D1) in a test session; the row's `true_*` columns are that run's action, i.e. the target the model predicts from runs `0..step-1`.
- `step` is the 0-based index of the run within the session: consecutive 0..n-1 in every session: **True**.
- `first_seq`/`last_seq` are the `seq` (decision index in decisions.parquet, per session) of the run's first and last decision; `start_time_s`, `minute` and `age` are taken at `first_seq`.
- `run_length` = `last_seq - first_seq + 1` in 100.00% of rows; the next run starts at `last_seq + 1` in 100.00% of cases; `first_seq == 0` at step 0 in 100.00% of sessions. Adjacent rows with the same token (should be 0): 0.
- So `seq` partitions the session without gaps, and `run_length` counts the repetitions the model does *not* predict (it only sees their bucket as an input feature).

## 3. Age-up anchors

Age techs in vocab.csv / predictions.parquet:

| Age (`age` code) | `true_object` | `true_token` | `game_object_id` | `true_action` |
|---|---|---|---|---|
| Feudal Age (2) | `Feudal Age` | 26 | 84 | `RESEARCH` |
| Castle Age (3) | `Castle Age` | 29 | 85 | `RESEARCH` |
| Imperial Age (4) | `Imperial Age` | 60 | 86 | `RESEARCH` |

(Pairs actually seen in test: [(26, 'Feudal Age', 'RESEARCH'), (29, 'Castle Age', 'RESEARCH'), (60, 'Imperial Age', 'RESEARCH')].)

Command anchor: first step whose `true_token` is the age tech. Reached anchor: first step with `age >= X` whose previous step had `age < X` (`>=` so that skipped ages still count; a session that already starts in the age has no reached anchor). Gap = reached − command (positive: the `age` column switches after the command row). 190 test sessions.

| Age | Sessions with command | with reached | reached w/o command | command w/o reached | both | gap steps, median [IQR] | gap s, median [IQR] | gap < 0 |
|---|---|---|---|---|---|---|---|---|
| Feudal Age | 177 | 187 | 10 | 0 | 177 | 4 [3, 5] | 137 [134, 145] | 0 |
| Castle Age | 149 | 155 | 6 | 0 | 149 | 8 [6, 10] | 164 [162, 169] | 0 |
| Imperial Age | 44 | 57 | 17 | 4 | 40 | 13.5 [10, 19] | 197.5 [192.75, 213] | 0 |

- Feudal Age: `age_source` at the switch for the 10 sessions without command: object 10
- Feudal Age: the switch row is a Town Center in 1 sessions [1149]; gap < 0 in [] (switch rows: []).
- Castle Age: `age_source` at the switch for the 6 sessions without command: object 6
- Castle Age: the switch row is a Town Center in 21 sessions [190, 192, 200, 208, 256, 407, 429, 570, 698, 727, 748, 865, 1184, 1386, 1510, 1657, 1700, 1909, 1910, 1929, 1974]; gap < 0 in [] (switch rows: []).
- Imperial Age: `age_source` at the switch for the 17 sessions without command: object 17
- Imperial Age: the switch row is a Town Center in 0 sessions []; gap < 0 in [] (switch rows: []).

Sessions with more than one command row per age (re-issued/cancelled research): Feudal Age 0, Castle Age 0, Imperial Age 0 (non-adjacent repeats; adjacent ones are collapsed into one run). Steps where `age` decreases (should be 0): 0.

Expected gap in seconds ≈ the age research time (the pipeline sets the age to command time + research time), so the gap measures the pipeline's definition rather than player behaviour. Note that command rows are collapsed runs: the age column is read at `first_seq` only. Since the Town Center is no age evidence (README), a TC switch row is a TC built right after the age was reached, not the cause of the switch.

## 4. is_top1 vs. tri_is_top1

Missing values: `is_top1` 0, `is_top5` 0, `tri_top5_tokens` 0, `tri_top5_probs` 0, `tri_top1_token` 0, `tri_p_true` 0, `tri_level` 0, `tri_is_top1` 0, `tri_is_top5` 0. `tri_level` values: {'trigram': 20761, 'bigram': 264, 'unigram': 6}.
`is_top1 == (top1_token == true_token) == (true_rank == 1)`: True; `tri_is_top1 == (tri_top1_token == true_token)` and `tri_top1_token == tri_top5_tokens[0]`: True.
Both flags are defined on all 21,031 rows, so accuracies are comparable row by row: transformer top-1 41.9%, trigram 36.7%.

## Problems found

- Feudal Age: 10 of 187 sessions reach the age without a logged command (README 'Missing age commands'); in 0 of them the switch row is a Town Center.
- Castle Age: 6 of 155 sessions reach the age without a logged command (README 'Missing age commands'); in 0 of them the switch row is a Town Center.
- Imperial Age: 4 sessions issue the command but the session ends [123, 140, 128, 169] s later, before the research could finish (correctly no switch).
- Imperial Age: 17 of 57 sessions reach the age without a logged command (README 'Missing age commands'); in 0 of them the switch row is a Town Center.
