# Phase II · Training checkpoints (AI-aided pair)

Muhammad Shahab Uddin, AI-aided pair in Phase II. Scope: when during training the transformer pulls ahead of the
trigram, and for which actions. Uses only the saved checkpoints and the test split; no retraining, no change to
`vocab.csv`, `predictions.parquet` or `split.csv`.

**Tool.** Claude (Haiku 5.5) in a chat session, with a shell in the working directory. Code run in a scratch
folder outside the repo; the two scripts were then copied into `scripts/` for the record.

**What the AI did.**
- Scored all 37 step/epoch checkpoints and `best.pt` on the test split by importing the repo's own windowing and
  model code (`aoe2_sequences`, `11_predict.py`).
- Compared transformer and trigram per checkpoint, using the trigram columns already stored in `predictions.parquet`.
- Broke the comparison down by action token, not only by the three coarse `true_action` groups (QUEUE, BUILD,
  RESEARCH), because those groups hide the effect.
- Added bootstrap intervals for the final per-token gap (400 resamples, seed 0).

**Checks.**
- `best.pt` (epoch 24, step 888) reproduces the stored predictions exactly: top-1 0.41853, top-5 0.78869,
  mean p_true 0.27971.
- The Feudal Age result (77 % transformer vs 40 % trigram) matches the Phase I H2 numbers, which were computed
  separately.

**What was accepted, changed or rejected.**
- Accepted: the step-level comparison and the per-token breakdown.
- Changed: the first per-action grouping used `true_action` (three categories). That hid the effect, so the
  analysis was redone at token level.
- Rejected: installing PyTorch from the CUDA index, which the sandbox proxy blocked. PyTorch was installed from
  PyPI instead. The model code is unchanged.
- Not used: no per-token result was used in Phase I, which stays human-only.

**Failure patterns.**
- Early checkpoints (steps 0–32) are below the trigram in top-5. The per-token table shows this is real, not noise.
- Actions with fewer than 100 test rows are excluded from the per-token table.
- Single split (190 sessions), single training seed. The crossover steps are provisional until seed variance and
  per-epoch intervals are checked.

**Best practice noted.** Check the grouping level before writing a finding: the coarse action groups alone gave a
misleading picture.

**Open.** Why `best.pt` is epoch 24 when the validation loss is lowest at epoch 22. Check the selection rule in
`scripts/10_train.py` before the slide says "best epoch."
