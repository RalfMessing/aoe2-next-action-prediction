# Phase I · H2 age-up view, drill-down and H3 calibration (AI-aided pair)

Ralf Messing, AI-aided pair in Phase I. Done on 2026-12-05/06, after the midpoint feedback ("sketches and a bar
chart are not sufficient"), still in the Phase I role. Scope: `scripts/20_ageup_check.py` to
`scripts/25_calibration_view.py`, the Town Center fix in `06_resources.py` and `aoe2_plausibility.py`, and the
figures and reports they write. Uses only `predictions.parquet` (test split) and `aoe2.db`; the model is unchanged.

**Tools.** Two AIs with fixed roles, as in the data pipeline:
- **Claude (claude.ai chat):** turned each question into a prompt, reviewed every result and suggested the next
  step and its interpretation.
- **Coding agent in PyCharm** Claude Opus 5.5: wrote and ran the scripts and reported numbers.

I chose the questions, read every result before the next prompt, made the decisions and committed.

## Steps and the important prompts

| # | Prompt (short) | Result | Script |
|---|---|---|---|
| 1 | Check the data before plotting: what one row is, how to find the age-up (command vs. the row where `age` switches), gaps between the two, same rows for both models | Anchors work (Feudal 177, Castle 149, Imperial 44 sessions). The gap is the fixed research time by definition. **Found a bug:** a Town Center counted as age evidence. | `20_ageup_check.py` |
| 2 | Error rate aligned on the age-up command, −20 to +40 decisions, transformer vs. trigram, bootstrap CIs over sessions, one panel per age | Error jumps after every click for both models. After Feudal the transformer’s lead shrinks 13.8 → 7.8 pp; after Castle it grows 2.3 → 6.4 pp. | `21_ageup_view.py` |
| 3 | Fix the Town Center bug, report before/after over all splits, rebuild, check that model accuracies stay the same | Sessions not in Dark Age at the start 58 → 0, early switches 87 → 0, skipped ages 19 → 0. Accuracies unchanged (41.9 % / 36.7 %). | `06_resources.py`, `aoe2_plausibility.py`, `24_age_metrics.py` |
| 4 | Drill-down for the effect window vs. a control window: which actions, for whom, how wrong, the click itself | New-age actions are 29 % of the steps after the Feudal click; errors stay close (78 % in the top 5); the transformer predicts the Feudal click in 77 % of sessions, the trigram in 40 %. | `22_ageup_drilldown.py` |
| 5 | Slide version of the H2 figure: Feudal and Castle only, takeaway title, lead and click hit rate annotated, every number read from the CSVs and printed | Slide figure; the script checks its numbers against the drill-down reports and fails on a mismatch. | `23_ageup_slide.py` |
| 6 | Calibration overall and in three groups (before click, after click, rest), confident errors, then a check of the trigram’s top bin and a slide version | Transformer well calibrated (ECE 0.035), also around the click: confidence −24 pp, accuracy −25 pp. | `25_calibration_view.py` |
| 7 | After merging Fabian’s committed data: rebuild with the fix and prove the model outputs are unchanged | Same rows, predictions and ranks; `p_true` differs by < 1e-6 (float rounding); only `age` (285 rows) and plausibility flags changed. | – |

## How AI suggestions changed the analysis

- **The check before plotting (step 1)** was suggested by Claude and found the Town Center bug. Without it, the
  Phase II age probe would have been trained on wrong labels (46 train sessions started outside the Dark Age).
- **A second alignment on the "age reached" row was dropped.** The agent noted that this row is defined as
  command + fixed research time. I decided the second plot would only shift the same curve.
- **The trigram as a control** turned "errors rise after the age-up" into a separation of the game’s effect
  (both models) from the model’s effect (the change in the lead).
- **The calibration groups (step 6)** were added because the drill-down showed lower confidence after the click.

## Accepted, changed, rejected

- **Accepted:** the command as the anchor; bootstrap over sessions; the agent applying the Town Center fix in two
  places instead of one (beyond the prompt, but correct and flagged); its layout changes on the slide figure
  (labels moved because they overlapped).
- **Changed:** the drill-down windows were chosen after seeing the H2 plot (Feudal +1..+10, Castle +1..+8), and the
  control window was shortened to −10..−1 because few sessions reach further back; the slide title was shortened.
- **Rejected:** the Imperial Age panel for the slides (44 sessions, no clear effect; kept in the full figure); the
  confusion heatmap from the drill-down for the slides (correct but unreadable; replaced by error per action class).
- **Rejected interpretation:** Claude expected the model to be overconfident before the click. The calibration
  view contradicted it (overconfident by only 2.3 pp before the click).

## Failure patterns

- **Numbers in prose.** The agent’s summary for step 2 gave the trigram’s Feudal-click hit rate as 33 %; the figure
  and the CSV said 40 %. I noticed it in the plot. From then on, every script printed the values it used.
- **Plausible but untested interpretations.** The overconfidence expectation above.
- **Scope beyond the prompt.** The Town Center fix touched a second file. Correct here, but only acceptable because
  the agent said so explicitly.
- **Files outside git.** Data files are ignored by git, so pulling a teammate’s committed versions would have
  silently replaced my corrected ones. Claude flagged it; I backed up, rebuilt and compared before pushing.

## Best practices

1. One question per prompt, written as a sentence first.
2. A data check before every plot.
3. Numbers only from generated files; scripts print and cross-check them.
4. A control (the trigram) and a CI over sessions for every claim.
5. Choose windows and panels after looking at the plot, not before.
6. Ask the agent to name every deviation from the prompt.
