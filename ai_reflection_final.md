# AI reflection: final (Phase I and Phase II)

Group Vieso · AoE2 next-action prediction. This updates `ai_reflection_midpoint.md`, which stays in the repo as the Phase I record at the midpoint. Detailed AI interaction records are in `ai-interactions/`.

| Phase | AI-aided pair | Human-only pair |
|---|---|---|
| Phase I | **Ralf Messing (k12312109), Fabian Kloibhofer (k12306719)** | Muhammad Shahab Uddin (k12353348), Abdulrahman Alsabagh (k12407903) |
| Phase II | **Muhammad Shahab Uddin (k12353348), Abdulrahman Alsabagh (k12407903)** | Ralf Messing (k12312109), Fabian Kloibhofer (k12306719) |

## Who used AI for what

| Person | Phase I | AI used in Phase I | Phase II | AI used in Phase II |
|---|---|---|---|---|
| Ralf (AI-aided in I) | Data pipeline; H2 age-up view and drill-down; H3 calibration | Claude (claude.ai) as reviewer, coding agent in PyCharm (Claude Opus 5.5) | Age probe on hidden states (`40_probe_age.py`, `41_probe_slides.py`) | Human-only role, but used AI: Claude proposed the method and a coding agent wrote the scripts |
| Fabian (AI-aided in I) | Transformer, predictions, trigram reference, build-order explorer (H1) | Claude (Cowork) | Shared extraction script; attention analysis (`42`–`44`) | Human-only role, **but AI used**: extraction script co-written with Claude; attention code completed and debugged with Claude, which also checked the findings |
| Muhammad Shahab (human-only in I) | Trigram (Markov) backoff baseline; per-action comparison with the transformer (H4) | None | Training checkpoints (`31`–`33`); embedding age kNN test; deck review and speaking script | Claude (Haiku 5.5 chat with shell) for checkpoints; Claude for the kNN test, deck review and script |
| Abdulrahman (human-only in I) | Action distributions and opening clusters by age (H4) | One conceptual consultation (similarity metrics); no AI code or plots | Action embeddings, UMAP (`notebooks/best-embeddings.ipynb`) | *[Abdulrahman: name the tool and what it did; no record exists yet]* `ai-interactions/2026-12-09-phase2-umap.md` |

## Phase I · AI-aided pair (Ralf, Fabian)

Full details: `ai_reflection_midpoint.md`, `ai-interactions/phase1_data_pipeline.md`, `ai-interactions/2026-11-08_phase1_setup-and-model.md`, `ai-interactions/2026-12-06_phase1_h2_h3_ageup_calibration.md`.

**Episodes**
- *AI suggestion that changed the analysis.* Claude proposed a data check before the first H2 plot. It found that a Town Center was counted as age evidence (58 sessions not starting in the Dark Age). After the fix that count was 0 and model accuracies were unchanged (41.9 % / 36.7 %). Without the check, the Phase II age probe would have trained on wrong labels.
- *Wrong number from prose.* The agent's summary gave the trigram's Feudal-click hit rate as 33 %; the CSV said 40 %. Caught in the plot. From then on every script printed the values it used.
- *Wrong interpretation.* Claude expected overconfidence before the age-up click; the calibration view showed only 2.3 pp.
- *Invented facts and scope creep.* In the pipeline the AI justified a decision with a script that did not exist and kept proposing refinements; Ralf stopped after phase 4.
- *Summaries are not evidence.* The team summary described the committed trigram file as a token-level baseline; opening the file showed that it predicts action types, so it could not be compared with the transformer on the same target. Fabian built a trigram reference on the same target, and the mismatch went back to the human-only pair.

**Claim:** AI made the Phase I breadth possible (pipeline, model, explorer, three views with drill-downs in days), and its errors did not reach the results.
**Confidence:** High for the headline numbers, medium for interpretations.
**Evidence:** Numbers reproduced in two runs and on a second machine; every reported value is read from generated files; trigram control and session bootstrap CIs in every view.
**What would prove us wrong:** A slide or report number that differs from the generated CSVs, or a rerun of the scripts that does not reproduce them.

## Phase I · Human-only pair (Muhammad Shahab, Abdulrahman)

**Scope.** Trigram (Markov) backoff baseline on the shared data export, per-action evaluation against the transformer (H4), and action distributions and opening clusters across game ages.

**Use of GenAI**
- *Code and visualisation.* No AI-generated code or plots. Scripts, statistical aggregations, clustering and projection pipelines (PCA, t-SNE, cosine and Jaccard similarity) and plots were written and debugged by hand with the pandas, scikit-learn, scipy and matplotlib documentation and our AoE2 domain knowledge.
- *Data dependency.* Our baseline and views were evaluated on the shared `aoe2.db` export and compared with `predictions.parquet`. Both were produced by the AI-aided pair, so our results rest on AI-aided inputs.
- *One logged conceptual consultation.* While brainstorming the age-based sequence clustering, Abdulrahman asked an LLM for metric ideas; it suggested cosine and Jaccard similarity. We implemented, tested and diagnosed both ourselves and found empirically that cosine captures unit and building proportions in Ages 2–4 but fails on the uniform Dark Age counts.

**Episodes**
- Single-linkage clustering chained 95 % of sessions into one cluster; diagnosed by hand.
- The `tab20` colormap wrapped colours once there were more than 20 clusters, so different clusters looked identical; found by inspecting the plot.
- Villager and House repeats dominated the similarity; seen only after plotting the projections.

**Workflow and what we would change.** Without AI the first iterations were slower, but we verified every intermediate matrix and domain assumption ourselves. Next time we would fix the target granularity first (e.g. filter repetitive Villager/House actions before computing similarity) instead of discovering the count dominance visually after plotting.

**Claim:** Our Phase I trigram baseline, per-action comparison (H4) and age-based opening clusters were produced without AI-generated code or plots.
**Confidence:** High.
**Evidence:** Commit history of our scripts and notebooks; manual parameter iteration visible in our exploratory outputs; the Phase I/II role split in our final submission plan.
**What would prove us wrong:** A commit or interaction log showing AI-generated code or plot templates merged into our Phase I scripts.

*Note: slide 15 of the deck says the human-only roles used AI for "H4 clustering thresholds and dumbbell plot (Phase I)". This report and the slide must match before submission. [Abdulrahman: confirm which is right]*

## Phase II · AI-aided pair (Muhammad Shahab, Abdulrahman)

Records: `ai-interactions/2026-12-05_phase2_checkpoints.md`, `ai-interactions/2026-12-09-phase2-umap.md`.

**Episodes**
- *Checkpoints, wrong grouping level.* The first per-action comparison used the three coarse `true_action` groups (QUEUE, BUILD, RESEARCH) and hid the effect. Redone per action token: the transformer passes the trigram at step 64, the Lumber Camp opening is learned by step 128, the Feudal click only from step 256; Villager stays a trigram win.
- *Checkpoints, verification first.* Before using any checkpoint, `best.pt` had to reproduce the stored predictions exactly (top-1 0.41853, top-5 0.78869). It did.
- *Embeddings, wrong labels.* The kNN test first took action ages from the repo's `required_age`, which is the earliest age over all civs (Spearman becomes Dark Age). A label check caught it; we switched to the most common age over the 56 civ trees (4 tokens unmatched).
- *Embeddings, control.* 46 % of each action's 10 nearest neighbours share its age, against 35 % by chance (shuffles never above 40 %) and 34 % for the untrained model. A shuffle within building/unit/tech still gives 39 %, so part of the effect is action type.
- *Deck review.* Claude reviewed the deck against the midpoint feedback and drafted the speaking script. It flagged the empty embeddings slide and the undeclared AI use in the human-only attention work. It also caught that `best.pt` is epoch 24 while validation loss is lowest at epoch 22, so we call it the final model, not the best epoch.

**Claim:** The model learns the fixed opening before the timing of age-ups, and its embeddings group actions partly by age.
**Confidence:** Medium.
**Evidence:** 38 checkpoints scored on the test split; per-token gaps with bootstrap intervals; kNN share against permutation and untrained controls.
**What would prove us wrong:** A second training seed or another split with different crossover steps, or the age effect vanishing under a stricter shuffle within action type.

## Phase II · Human-only pair (Ralf, Fabian)

Records: `ai-interactions/2026-12-05_phase2_extraction-script.md`, `ai-interactions/2026-12-08_phase2_attention.md`.

**Honest note.** This pair was not fully AI-free. Fabian had the shared extraction script co-written by Claude (Opus 5.5) and then rewrote it with his own comments, checking his version against the AI's array by array. For the attention analysis he used Claude to complete code, find errors, check findings, and for documentation and GitHub work. Both are declared in the records. Claude was also used for the probing: Claude proposed the method and a coding agent wrote the scripts.

**Role change (Fabian).** In Phase I Claude implemented most of the code while I set the tasks, reviewed every result and decided; model, predictions, trigram reference and the explorer took one working day. AI helped most in implementation and in checking decisions against the data, and least with the environment and tooling (install commands for the wrong Python version, permission issues in a synced folder). In Phase II I reversed the order: I wrote first versions myself and used Claude to complete them, find errors and check findings; for the extraction script I went through the code until I could explain every function and compared my outputs with the AI's array by array. The result was narrower, two static figures and one slide instead of an interactive tool, and slower to reach. I still pulled Claude in for the shared extraction script to save time for the analysis, which is where the human-only rule slipped.

**Episodes**
- The first attention script had a wrong predictions path and leftover lines from script 42; found by comparing with a second run, then identical.
- Comparing all rows made correct predictions look short-sighted, because early steps have little history and are easier. Fixed by keeping only rows with ≥ 32 actions of history.
- Probe: 95 % balanced accuracy on the last layer, against 81 % for a clock-only baseline; aligned on the Feudal click, the probe switches with the label, not the clock.

**Claim:** The model knows the current age from the actions, not the clock, and wrong predictions do not look less far back.
**Confidence:** High for the probe, medium for attention.
**Evidence:** Clock baseline and bootstrap CIs over sessions; extracted rows reproduce `predictions.parquet` (max |p_true diff| 8.9e-07).
**What would prove us wrong:** An intervention showing the model does not use the probed age, or attention patterns that change under head-level analysis (we average over 4 heads).

## Comparison and what we would change

- **AI-aided work was broader; human-only work was narrower but tightly linked.** AI let both AI-aided pairs cover more (Phase I: pipeline to three views; Phase II: all checkpoints and a permutation-tested embedding analysis). The human-only pairs built fewer analyses, each checked by hand.
- **Typical AI failure: plausible but wrong.** Invented facts, a misreported number, a misleading grouping, wrong age labels. Every one was caught by a data check, not by reading the AI's explanation.
- **Under deadline pressure the human-only rule slipped in Phase II.** We declared it instead of hiding it.
- **What we would change:** a data check before every plot; numbers only from generated files; the trigram baseline in every view from day one; and an AI record written the same day as the work, not at the end.
