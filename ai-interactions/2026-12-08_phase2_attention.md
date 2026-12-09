# Phase II · Attention analysis

Fabian Kloibhofer, human-only pair in Phase II. Scope: `scripts/42_attention_lookback.py`,
`scripts/43_attention_feudal.py`, `scripts/44_attention_slide.py`, `figures/phase2/attention_*.png`, `reports/attention_*.csv`.

**Why this is partly AI-aided.** The plan assigns the attention analysis to me in the human-only pair. I wrote
the first versions of both scripts myself. Claude completed parts of the code from my drafts, found errors, ran
its own version of the analysis that I compared mine against, and checked my findings against the data. I also
used it for documentation and GitHub work.

**Questions (from the plan and from Ralf).**
1. How far back does the model look, and does that differ between correct and wrong predictions?
2. Around the Feudal Age click: what does the model use to see the click coming, and does that differ for
   early vs. late age-ups? (Ralf's request for our combined probing + attention slide.)

**What I did. (with some help from claude)**
- Proposed the "half distance" (actions back until 50 % of the attention is used up) as one number per
  prediction and layer, with a bootstrap over sessions for the 95 % CI.
- Spotted the confound in question 1: early steps have little history and are predicted correctly more often,
  so comparing all rows makes correct predictions look short-sighted. Fix: only rows with ≥ 32 actions of
  history; the unfiltered numbers are kept in the report to show the effect.
- For question 2 used Ralf's anchor (first Feudal Age command per test session, token 26, seed 42) and compared
  attention with the "even share" (what a position would get if attention were spread evenly).
- Wrote both scripts, ran them locally and compared the output with the AI's tested run. My first version had
  a few logical errors (a typo in the predictions path, two leftover lines from script 42); after fixing them
  the results are identical.

**Evidence (my run, 2026-12-08):**

    42: 21,031 test predictions, 15,114 with >= 32 actions of history (top-1 there 35.8%, below 57.3%)
        layer 4: half distance correct 34.8, wrong 36.0, diff 1.2 [0.5, 1.9]; unfiltered 23.8 vs 30.6
    43: 177 of 190 test sessions have a Feudal Age click
        A  +1: 33.1% [31.4%, 35.0%] on the click itself, even share 7.2% (x4.6); +10: 14.8% (x3.4)
        B  offset 0, lift layer 1: Mill 2.46, Loom 2.81; layer 4: Villager 1.63
        C  early (<= 7 min, n=115): transformer 0.81, trigram 0.57; late (n=62): 0.69 vs 0.10

**Findings.**
- Deeper layers look further back (half of the attention within ~12 actions in layer 1, ~36 in layer 4);
  wrong predictions look just as far back as correct ones, so errors are not about how far the model looks.
- After the Feudal click the last layer keeps looking at the click itself (33 %, 4.6× its even share);
  before the click layer 1 watches the milestones Mill and Loom, layer 4 villager production.
- Late age-ups are where the transformer's history pays off most (69 % vs. 10 % for the trigram).

**Caveats.** Attention shows where the model looks, not how it uses the information. Loom is often the action
right before the click, so part of its attention may be recency. Feudal clicks come early (median window
position 12), so the history there is short. The early/late split at the median minute (7) is coarse.

**My decision.** Accepted the method and the findings. Combined slide with Ralf: "Probing shows the model knows
the age; attention shows where it gets it from." The difference to Ralf's 42 % vs. 34 % (H2 window) is stated
on my explorer slide (main-line node, val + test, n = 53).