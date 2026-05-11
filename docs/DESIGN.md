# Design notes

This document captures the architectural choices made in this repository and the reasoning behind them. It is intentionally short.

## 1. Why a knowledge graph at all?

Most published fairness work on COMPAS treats the data as a flat feature matrix: one row per defendant, columns for age, race, priors, charge degree, decile score. That is fine for benchmarking individual fairness metrics, and it is what most published notebooks do.

The reason to lift the same data into a knowledge graph is auditability:

- Every feature contribution becomes a graph traversal that can be expressed as a Cypher query (see `cypher/02_queries.cypher`).
- The structure of the data, for example "this defendant was charged with offences in the same broader category as their prior conviction", is preserved as an edge rather than collapsed into a one-hot column.
- Graph algorithms (community detection, link prediction, PageRank over charges) can be run without re-engineering features.

This matches the way an external auditor or a fairness reviewer thinks about the system. They want to ask "why was this person flagged?" and "which feature relationships are driving the disparate impact?", both of which are first-class operations on a graph.

## 2. Why FastRP over Node2Vec or GraphSAGE?

- FastRP is part of the Neo4j GDS library and runs in seconds on a graph of this size. That short iteration loop matters when developing an audit pattern, not a benchmark score.
- FastRP needs no input features beyond the graph topology, which means it is a fair test of whether the *structure* alone is informative.
- Node2Vec is the obvious alternative and would also work here. It is included in GDS too.
- GraphSAGE is a feature-based GNN. It needs node-level features richer than what the COMPAS dataset provides on its own. If this work were extended to a feature-rich source such as OASys (which carries hundreds of structured assessment fields), GraphSAGE or a similar feature-aware GNN would be a logical next step.

## 3. Why logistic regression over the embeddings (plus raw features)?

- Interpretable coefficients.
- Calibrated probabilities out of the box, which matter when the decision threshold becomes a fairness-policy lever.
- Fast to train and easy to compare against the COMPAS decile cutoff baseline.

A gradient-boosted tree such as LightGBM or XGBoost would likely score higher on raw accuracy and AUC. The choice of logistic regression here is about transparency, not performance.

The classifier consumes the graph embeddings *concatenated with* a small set of raw numerical features (age, priors_count, and the three juvenile-prior counts). The embedding-only model achieved AUC of approximately 0.5 on the held-out set, which is no better than chance. That is by design: the COMPAS graph topology is relatively flat (every defendant shares a Race, Sex, and Age node, and Charge nodes are reused across many defendants), so the embeddings are most useful as a regularisation signal on top of the tabular features rather than as a standalone predictor.

## 4. Fairness metrics: deliberately reporting all of them

There is no single "correct" fairness metric. Three of the most-cited cannot be jointly satisfied:

- **Demographic parity:** `P(Y_hat = 1)` is equal across groups.
- **Equalised odds:** TPR and FPR are equal across groups, conditional on the true label.
- **Calibration:** predicted probabilities equal `P(Y = 1)` within each group.

Kleinberg, Mullainathan, Raghavan (ITCS 2017) and Chouldechova (Big Data 2017) showed that whenever base rates differ across groups, at most one of these can hold exactly. Real reoffending data has differing base rates. The implication: an auditor must choose, and the choice belongs with the policy owner (in a UK justice context that is MoJ or HMPPS), not with the model author.

This repo reports demographic-parity difference, equalised-odds difference, and per-group selection rates, TPR, and FPR side by side. It does not pick a winner.

## 5. What this repo does *not* attempt

- **Causal inference.** The COMPAS labels are observational and confounded by policing intensity. Counterfactual fairness work in the style of Kusner et al. (2017) would require a causal graph that the dataset does not support.
- **Production-grade serving.** There is no API, no monitoring, no drift detection. Those are non-trivial pieces of infrastructure that a real platform would need.
- **Privacy and data minimisation.** A live justice-sector deployment would have to address data protection (UK GDPR, the Data Protection Act 2018, HMPPS internal policies) before any of the modelling here became deployable.

If this repository were a starting point for real work rather than a portfolio artefact, those three items would be the obvious next sprints.
