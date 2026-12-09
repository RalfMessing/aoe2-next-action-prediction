# Phase I · Clustering of common strategies

Abdulrahman Alsabagh, human-only pair in Phase I (black box: `decisions.parquet` and `predictions.parquet`, no model
internals). Scope: `notebooks/common_behaviours.ipynb`.

**Why AI was consulted.** This task was assigned to me. The goal was to see where and why the transformer loses the
lead. I searched for possible kNN and hierarchical clustering solutions, consulted the AI about possible distance
measures, and narrowed the choice down to three: Jaccard distance, cosine similarity and Bray-Curtis distance. I also
asked the AI to reproduce plots I had found online, adapted to our domain.

**Reasoning.**
- Famous build orders in the game say what you should have accomplished by a certain point in time. Time itself
  is still not the best thing to focus on: a good player performs the actions very quickly and a weak player needs
  much longer, but both follow the same steps.
- The order of actions does not necessarily matter if the actions do not depend on each other.
- So I describe an opening by how many times each action was performed within a range (for example, 20-22
  villagers trained in this age), not by when or in which order.

**Method (as implemented).**
- Unit of analysis: one session within one age, described by how often it performed each action (a session × action
  count matrix, built separately for each age).
- Sessions with fewer than 5 actions in an age are dropped (single-action sessions otherwise form their own clusters).
- Counts are transformed with log1p, then compared with Bray-Curtis distance, so that very frequent actions
  (villagers, houses, farms) do not dominate.
- Agglomerative hierarchical clustering, average linkage, precomputed distance matrix, cut at a distance
  threshold instead of a fixed number of clusters. [fill in: final threshold per age and how it was chosen]
- Only clusters with at least 5 sessions are reported. [fill in: number of clusters, sessions per cluster and share of
  sessions covered, per age]
- Per cluster and action: the share of the cluster's sessions that perform the action at all, and the typical count
  (interquartile range) among the sessions that do. Actions are ordered by the time of their first occurrence
  (median over the cluster's sessions).

**Important prompts.**
**Important prompts.**

| # | What I asked | What the AI returned | What I did with it |
|---|---|---|---|
| 1 | "can you explain me the difference between jaccard, cosine and braycurtis similarites visually" | An interactive widget: two samples over five features, the three measures side by side, with presets | Used it to see what each measure responds to: Jaccard only presence, cosine only proportions, Bray-Curtis the shared amount. |
| 2 | "so for build order analysis in every age in aoe2 I feel like if we skip the time thing and focus on the steps We can go well with Jaccard and cosine simillarity Idk about the third one" | It depends on the representation: step sets suit Jaccard, counts per age suit Bray-Curtis, cosine answers "same style, different size". None of the three uses order. | Represented each session by action counts per age. |
| 3 | "yeah the thing is we need jaccard but we also need the count of the actions" | Weighted Jaccard (Ruzicka), with the note that it is a rescaled Bray-Curtis | Stayed with Bray-Curtis directly ("okay so we don't need ruzicka then we can stick to bray thing"). |
| 4 | "what if we stick with the threshold and ignore the number of clusters Like we move between 0 to 0.5" | Cutting the dendrogram at a distance threshold, with a sweep over thresholds | Used a distance threshold instead of a fixed number of clusters. |
| 5 | "This doesn't tell anythign about my lovely clusters Clsuters were for startegy so these are teh stesp that follow a startegy A heatmap won't visualize the cluster here" | Strategy cards, a hover scatter ("okay this is boring"), then an icon timeline | Rejected the heatmap and the scatter. The final plot lists each cluster's steps as a sequence. Matplotlib could not render the emoji icons without a suitable font, so the markers are the letters R, B and Q. |


**Choice of distance measure (accepted / discarded).**

| Measure | Decision | Why |
|---|---|---|
| Jaccard distance | Discarded | Worst results. It only records that an action occurs at least once in the set, not how often. |
| Cosine similarity | Discarded | Acceptable results at the beginning, but the plots showed it was not usable. |
| Bray-Curtis distance | Used | It counts multiple occurrences of the same action in the set. |

**How the three measures differ.**

For two sessions with count vectors a and b:

| | Jaccard | Cosine | Bray-Curtis |
|---|---|---|---|
| Uses | which actions occur (presence/absence) | direction of the count vector (the proportions) | the absolute counts |
| Distance | 1 − \|A∩B\| / \|A∪B\| | 1 − a·b / (‖a‖·‖b‖) | Σ\|aᵢ−bᵢ\| / Σ(aᵢ+bᵢ) |
| Same opening, all counts doubled | unchanged | unchanged | changes |
| Effect of a one-off action (e.g. one Barracks) | counts as much as any other action | barely matters next to high-count actions | small, in proportion to its count |

Worked example: A = (4, 2, 0, 1, 3) and B = (8, 4, 0, 2, 6), where B does everything twice as often. Jaccard sees
identical sessions (similarity 1.0). Cosine also sees identical sessions (1.0), because the proportions match.
Bray-Curtis gives a similarity of 0.67 (distance 0.33), because B shares only two thirds of the combined amount.
For a build order, a 20-villager opening and a 10-villager opening with the same mix are different strategies, so
only Bray-Curtis separates them.

Relation to Jaccard: the count-aware version of Jaccard is the weighted Jaccard (Ruzicka) distance, 1 − Σmin / Σmax.
It is a rescaling of Bray-Curtis (Ruzicka = 2·BC / (1 + BC)). Choosing Bray-Curtis therefore keeps Jaccard's idea of
overlap and adds the counts. The two give nearly the same clusters, so I did not use Ruzicka separately.

**Failure patterns.**
- Jaccard looks reasonable on paper but throws away the counts, which are the point of the approach.
- Cosine looked acceptable at first and was only rejected once I plotted the result, so a metric alone was not
  enough to judge a distance measure.
- Cosine is scale-invariant: it cannot tell a 20-villager opening from a 10-villager one with the same proportions.
  High-count actions (villagers, farms, houses) dominate the vector, so one-off buildings such as Barracks, Market or
  Blacksmith barely influence it.
- Choosing the threshold by silhouette score rewarded degenerate solutions. In age 1 the chosen cut gave 4 clusters,
  one of them giant; in age 2 the best threshold sat at the edge of the sweep range (0.5), again with one giant
  cluster. A high silhouette (up to 0.97 in age 1) did not mean meaningful strategies. In age 4 it was only about 0.2.
- Sessions with a single action (only BUILDHouse or only BUILDDock) formed their own clusters because they are
  identical to each other, not because they share a strategy. They are dropped before clustering.
- Edit distance (Levenshtein) on the action sequence, suggested to bring order back in, counts a swap of two steps as
  two edits. Near-identical builds split into about 680 clusters, with only about 15% of the 1969 age-1 sessions in
  clusters of at least 5. It contradicted the requirement that small reorderings should be tolerated, so I rejected it.
- Heatmaps of action shares per cluster showed how much of each action a cluster does, but not the steps that make up a
  strategy. Rejected.

**Best practices.**
- Choose the measure by reasoning about the data (counts matter, time and order do not) rather than by taking the
  first suggestion.
- Compare candidate measures by their plots, not only by numbers.
- Choose the threshold by looking at coverage (the share of sessions in clusters of at least 5) and at the cluster
  sizes, not by silhouette alone. Apply the same rule to every candidate measure before comparing them.
- Transform the counts (log1p) before Bray-Curtis and drop sessions with very few actions.
- Check what each cluster actually does (typical counts per action, one real example session) before trusting it.

**Limitations.**
- Order and timing are ignored on purpose. The clusters describe what players do, not when or how fast, and they cannot
  represent dependent steps (an Archery Range before archers).
- The clusters are built from whole sessions, so they are a description of the data, not an input the model sees.
- Bray-Curtis on counts still weights frequent actions more; log1p reduces this but does not remove it.
- Later ages are more varied and cluster less clearly (silhouette about 0.2 in age 4 under cosine).

**My decision.** Accepted: Bray-Curtis for the clustering of common strategies.