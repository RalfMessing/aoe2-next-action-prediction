# Phase II · Probing for the current age

Ralf Messing, human-only pair in Phase II. Scope: `scripts/40_probe_age.py`, `scripts/41_probe_slides.py`,
`figures/phase2/probe_*.png`, `reports/probe_*.csv`, `reports/probe_age.md`.

**Why this is AI-aided.** The plan assigns the probing to me in the human-only pair. Probing hidden states was new
to me: I study business informatics and had no prior experience with representation analysis, and the complexity
(extracting aligned hidden states, choosing a label and a fair baseline, avoiding leakage between splits) was more
than I could handle alone in the time left after the midpoint rework. So I did it with AI support: Claude
(claude.ai chat) helped design the method and interpret the results, and a coding agent in PyCharm
wrote and ran the two scripts. This is a deviation from the human-only condition and is declared here and in the
reflection.

**Questions (from the plan and from Phase I).**
1. Does the model know the current age (Phase I open question Q1)?
2. Does it get the age from the actions or just from the game clock (Q2)? Game time is a model input, so a good
   probe alone would not answer this.
3. Does a misread age explain the error jump after the Feudal click (H2)?

**What the AI did.**
- **Claude** proposed the method: a linear probe per layer trained on val and evaluated on test, the label
  `age_prev` (the age at the last step the model has seen), balanced accuracy because Imperial Age is rare, a
  clock-only baseline, the same Feudal-click anchor as H2, and a link to the Phase I errors. It also wrote the
  requirements I sent to Fabian for the extraction script and the prompt for the coding agent.
- **The coding agent** wrote both scripts, ran the checks and the analysis, and drew the figures and slide
  versions.

**What I did.**
- Sent the probe requirements to Fabian and checked that his extraction matched them.
- Ran the prompt and read every result before using it.
- Accepted or changed the agent's own choices (below), picked the slide titles and put the results into the deck.
- Checked the numbers in the report against the CSVs before they went on the slides.

**Choices made by the agent, and my decision.**
- Clock baseline on `minute_prev` instead of `minute`, to match the label: accepted.
- Best layer chosen by grouped 5-fold cross-validation on val, not on test: accepted.
- Logistic regression with C = 1, no tuning: accepted, noted as a limit.

**Evidence (agent run, 2026-12-08; step 0 checks all passed):**

    rows per layer 42,049 = index; val 21,018, test 21,031; test joins 1:1 with predictions.parquet
    balanced accuracy (test): layer 0 87.8 % [85.8, 89.9], layers 1-3 93.6-94.7 %, layer 4 95.1 % [94.1, 96.1]
    clock baseline 81.2 % [77.8, 84.8]; layer 4 vs. clock +13.9 pp [+10.7, +17.1]; Imperial recall 92 % vs. 59 %
    Feudal click, +3: clock 42 %, label 13 %, probe 10 % "Feudal or later" (177 sessions)
    top-1 error where the probe misreads the age: 72.7 % vs. 57.4 % (+15.3 pp [+10.5, +20.1]);
    window +1..+10 after the Feudal click: +3.5 pp [-8.0, +13.5], only 104 misread steps

**Findings.**
- The current age is linearly readable from every layer, best from block 4 (95 %), 14 pp above the clock.
- Around the Feudal click the probe follows the real age, not the clock: the model tracks the age from the actions.
- Overall a misread age goes with more errors, but right after the Feudal click there is no clear difference. So
  the error jump in H2 is not a misread age; it comes from the new options.

**Caveats.** The label is derived by the pipeline (age-up command + fixed research time, or first age-gated object),
so the probe partly learns the pipeline's rule. A probe shows the information is present, not that the model uses
it. One model, one seed. The label switches 4-6 decisions after the click, one step later than the shaded
"age-up in progress" band, because `age_prev` lags `age` by one step.

**My decision.** Accepted the method and the findings. Combined slide with Fabian: "Probing shows the model knows
the age; attention shows where it gets it from."