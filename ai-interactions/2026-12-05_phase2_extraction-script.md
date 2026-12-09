# Phase II · Shared extraction script (exception to the human-only rule)

Fabian Kloibhofer, human-only pair in Phase II. Scope: `scripts/30_extract_internals.py` and
`data/internals/`, the shared groundwork both pairs build on. The attention analysis itself is human-only with support solving errors and complete parts of the code.

**Why this is AI-aided.** Ralf's plan assigns the extraction script to me as shared groundwork. I had it
co-written by Claude (claude-opus-5-5) to save time for the analysis. So it is declared here and in the reflection.

**Requirements (from the team, not from the AI).** Ralf: all layers, all steps, val + test, keyed by the
target step with the windowing of `11_predict.py`, labels age and minute, final checkpoint only.
Everyone else: embeddings per checkpoint (plan).

**What the AI did.** Wrote parts of the script; added `age_prev`/`minute_prev` because the target minute
is not a model input (decision D3), so a fair minute baseline needs the previous one; stored attention by
"distance back" so rows with different history are comparable.

**What I did.** Started writing the script and used Claude for finishing my pseudo-code. Then I went through the script until I could explain every function and rewrote it with my own
comments, ran it locally and compared the outputs with the AI's version (identical, array by array).

**Evidence (my run, 2026-12-05):**

    check: 21,031 test rows match predictions.parquet, max |p_true diff| = 8.9e-07
    check: attention rows sum to 1 (min 1.000, max 1.000, float16)
    data\internals: 42,049 rows (val, test), 5 hidden layers, attention for test, embeddings of 38 checkpoints (7s)

The first check proves that the extracted rows reproduce the stored predictions (same windows, same rows);
the second that the attention rows are complete distributions.

**My decision.** Rewrote and accepted parts of the script; outputs committed so both pairs use identical files.