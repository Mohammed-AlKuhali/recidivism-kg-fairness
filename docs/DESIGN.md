# Design notes

This document captures the architectural choices made in this repository and the reasoning behind them. It is intentionally short.

## 1. Why a knowledge graph at all?

Most published fairness work on COMPAS treats the data as a flat feature matrix: one row per defendant, columns for age, race, priors, charge degree, decile score. That is fine for benchmarking individual fairness metrics, and it is what every notebook in the literature does.

The reason to lift the same data into a knowledge graph is auditability:

- Every feature contribution becomes a graph traversal that can be expressed as a Cypher query (see `cypher/02_queries.cypher`).
- The structure of the data, for example "this defendant was charged with offences in the same broader category as their prior conviction", is preserved as an edge rather than collapsed into a one-hot column.
- Graph algorithms (community detection, link prediction, PageRank over charges) can be run without re-engineering features.

This matches the way an external auditor or a fairness reviewer thinks about the system. They want to ask "why was this person flagged?" and "which feature relationships are driving the disparate impact?" — both of which are first-class operations on a graph.

## 2. Why FastRP over Node2Vec or GraphSAGE?

- FastRP is in the Neo4j GDS Community Edition. Node2Vec is also there. GraphSAGE requires the Enterprise Edition.
- FastRP is fast (seconds on 6,000 nodes). Useful for iteration.
- FastRP needs no input features beyond the graph topology, which means it is a fair test of whether the *structure* alone is informative.
- The richer alternative (GraphSAGE with node features) is a logical follow-up if and when COMPAS-style data is supplemented with the kind of attribute-rich features OASys carries.

## 3. Why logistic regression over the embeddings?

- Interpretable coefficient inspection.
- Calibrated probabilities out of the box, which matter when the threshold becomes a fairness-policy lever.
- Fast to train and easy to compare against the COMPAS decile baseline.

A gradient-boosted tree (LightGBM, XGBoost) would likely score higher on raw accuracy and AUC. This would be a sensible next step. The choice of logistic regression here is about transparency, not performance.

## 4. Fairness metrics: deliberately reporting all of them

There is no single "correct" fairness metric. Three of the most-cited cannot be jointly satisfied:

- **Demographic parity** (`P(Y_hat = 1)` equal across groups)
- **Equalised odds** (TPR and FPR equal across groups, conditional on the true label)
- **Calibration** (predicted probabilities equal P(Y = 1) across groups)

Kleinberg–Mullainathan–Raghavan (2017) and Chouldechova (2017) proved that whenever base rates differ across groups, at most one of these can hold exactly. Real reoffending data has differing base rates. The implication: an auditor must choose, and the choice belongs with the policy owner (in a UK justice context, that is MoJ / HMPPS), not with the model author.

This repo reports demographic parity difference, equalised odds difference, and per-group selection rates / TPR / FPR side by side. It does not pick a winner.

## 5. What this repo does *not* attempt

- Causal inference. The COMPAS labels are observational and confounded by policing intensity. Counter-factual fairness work (Kusner et al., 2017) would require a causal graph that the dataset does not support.
- Production-grade serving. There is no API, no monitoring, no drift detection. Those are non-trivial pieces of infrastructure that a real platform would need.
- Privacy and data minimisation. A live justice-sector deployment would have to address data protection (UK GDPR, the Data Protection Act 2018, HMPPS internal policies) before any of the modelling here became deployable.

If this repo were a starting point for a real KTP work-stream rather than a portfolio artefact, items 5.1, 5.2, and 5.3 would be the obvious next sprints.
