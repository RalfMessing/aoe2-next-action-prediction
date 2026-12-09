# Phase II · Clustering of common strategies

Abdulrahman Alsabagh, HUMAN-PAIR. Scope: `notebooks/common_behaviours.ipynb`.

This task was assigned to me. The goal was to see where and why the transformer loses the lead. I searched for
possible kNN and hierarchical clustering solutions, consulted the AI about possible distance measures, and narrowed
the choice down to three: Jaccard distance, cosine similarity and Bray-Curtis distance.

**Reasoning.**
- Famous build orders in the game say what you should have accomplished by a certain point in time. Time itself
  is still not the best thing to focus on: a good player performs the actions very quickly and a weak player needs
  much longer, but both follow the same steps.
- The order of actions does not necessarily matter if the actions do not depend on each other.
- So I describe an opening by how many times each action was performed within a range (for example, 20-22
  villagers trained in this age), not by when or in which order.

**Choice of distance measure.**
- *Jaccard distance:* worst results. It only records that an action occurs at least once in the set, not how
  often.
- *Cosine similarity:* acceptable results at the beginning, but the plots showed it was not usable.
- *Bray-Curtis distance:* the only option left. I asked the AI about other methods and it suggested it because it
  counts multiple occurrences of the same action in the set. This is the one I used.

**Plots.** I ordered the actions by the mean time of their first occurrence. I searched online for plots that fit
our needs and then asked the AI to reproduce them with something that works in our domain.