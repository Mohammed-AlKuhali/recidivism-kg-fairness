# recidivism-kg-fairness

A small open-source demonstration of how a knowledge graph plus an explicit fairness audit can be used to interrogate reoffending-risk predictions. Built on the COMPAS dataset, Neo4j with the Graph Data Science library, and Fairlearn.

This repository is a portfolio artefact rather than a production system. It is built to illustrate one specific architectural pattern: storing reoffending features as an explicit, queryable graph rather than as a flat feature vector, so that disparate impact can be traced to specific edges, and fairness constraints can be made auditable rather than implicit.

---

## Why this exists

Reoffending-risk algorithms make decisions that affect people's lives.

- In the UK, OASys and OGRS3 are still in active use. Statewatch reported in April 2025 that the Ministry of Justice AI system profiles over 1,300 people per day to predict reoffending risk, and that internal HMPPS validation work has previously flagged accuracy disparities by ethnicity. ARNS (Assess Risks, Needs and Strengths) was prototyped from December 2024 as the intended successor to OASys, with rollout planned during 2026.
- In the US, the COMPAS algorithm (Northpointe, now Equivant) was the subject of the canonical ProPublica investigation in 2016. Northpointe and ProPublica were both internally consistent under different fairness definitions. Calibration and equalised false-positive rates are mathematically incompatible whenever base rates differ across groups; see Chouldechova (2017) and Kleinberg, Mullainathan, Raghavan (ITCS 2017).

The choice of which fairness metric to optimise is therefore a **governance decision**, not a purely technical one. The implication for system design is that the choice should be visible, auditable, and changeable, rather than hidden inside model weights.

This repo is one small experiment in that direction.

Sources for the UK numbers and the ARNS timeline are listed at the bottom of this README. All UK-context claims in this section are paraphrased from publicly available secondary reporting and should be checked against primary sources before being used in any operational decision.

---

## What this repo contains

| Path | Purpose |
| --- | --- |
| `src/data_loader.py` | Downloads the ProPublica COMPAS dataset and produces a clean working table. |
| `src/graph_schema.py` | Creates the Neo4j schema (constraints, indexes) from `cypher/01_schema.cypher`. |
| `src/ingest.py` | Ingests defendants, charges, race / age groups, and outcomes into Neo4j as a labelled property graph. |
| `src/analysis.py` | Generates FastRP node embeddings via Neo4j GDS, then trains a logistic-regression classifier in Python over the embeddings combined with the raw numerical features. |
| `src/fairness_audit.py` | Runs a Fairlearn audit across race subgroups: demographic parity, equalised odds, true-positive-rate parity, false-positive-rate parity. Compares against the COMPAS decile score and a deliberately naive priors-based baseline. |
| `src/visualise.py` | Produces audit plots into `results/`. |
| `cypher/` | Schema and example query files. |
| `docs/DESIGN.md` | Architecture and fairness-metric design notes. |
| `docker-compose.yml` | One-command Neo4j 5.x with the Graph Data Science plugin enabled. |

---

## How to run

### 1. Prerequisites
- Docker with Compose v2.
- Python 3.10 or later is preferred. The code is tested to also run on 3.9 in a venv.

### 2. Start Neo4j

```bash
docker compose up -d
# Neo4j browser at http://localhost:7474   (user: neo4j   password: kgfair-demo)
```

### 3. Set up the Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Run the pipeline

```bash
python -m src.data_loader        # downloads ProPublica COMPAS CSV into data/
python -m src.graph_schema       # creates Neo4j constraints + indexes
python -m src.ingest             # ingests COMPAS into Neo4j
python -m src.analysis           # FastRP embeddings + classifier + predictions
python -m src.fairness_audit     # Fairlearn audit across race subgroups
python -m src.visualise          # writes plots to results/
```

On the development laptop this repo was built on, the data-loading, schema, and ingest steps complete in under 15 seconds combined, and the analysis step (FastRP + logistic regression training) is the slowest stage at around a minute. Your runtime will vary with hardware.

---

## Results

End-to-end run on the cleaned ProPublica dataset (6,172 defendants, 1,543 held out for test). Numbers are from a single seeded run (random_state = 42). Reproducing them on your machine should give the same figures.

| Predictor | Accuracy | Overall selection rate | DP difference (robust*) | EO difference (robust*) |
| --- | ---: | ---: | ---: | ---: |
| KG embeddings + logistic regression | **0.697** | 0.451 | 0.292 | 0.290 |
| COMPAS decile ≥ 7 (Northpointe threshold) | 0.658 | 0.266 | 0.285 | 0.290 |
| Priors ≥ 4 (deliberately naive baseline) | 0.649 | 0.286 | 0.294 | 0.273 |

*Robust = computed across subgroups with at least 30 test-set rows (African-American, Caucasian, Hispanic, Other). Asian and Native American test-set subgroups had n ≤ 10 and produced unstable metrics; the per-group numbers are still reported in `results/fairness_audit.csv` but excluded from the headline scalars.

### What the per-group breakdown actually says

False-positive rate by race subgroup, on the held-out test set, computed by Fairlearn (the canonical disparate-impact metric from the ProPublica investigation):

| Predictor | African-American FPR | Caucasian FPR | Ratio |
| --- | ---: | ---: | ---: |
| KG model | 0.363 | 0.204 | 1.78x |
| COMPAS decile ≥ 7 | 0.215 | 0.084 | 2.55x |
| Priors ≥ 4 baseline | 0.247 | 0.114 | 2.16x |

The COMPAS-style decile cutoff produces the lowest absolute false-positive rates, but the *largest relative* disparity between subgroups (2.55x). The KG model is more accurate overall (0.697 vs 0.658) and has a tighter relative FPR disparity (1.78x), but a higher absolute FPR for every subgroup, because its overall selection rate is higher (0.451 vs 0.266). That trade-off, more accurate but a higher absolute false-positive burden, is the operational shape of the Kleinberg / Chouldechova incompatibility result on this data.

### What the audit does not tell you

It does not tell you which predictor is "fairer". That depends on whether the deploying organisation chooses to optimise for:

1. equal *relative* error rates between groups (in which case the KG model looks better),
2. equal *absolute* false-positive burden (in which case the COMPAS decile cutoff looks better, because its overall selection rate is lower), or
3. calibration (which is approximately the same for all three predictors, and which is mathematically incompatible with strict equalised odds when base rates differ across groups; see `docs/DESIGN.md`).

The point of the repo is to make that choice **visible and auditable**, not to make it for you.

See `results/` for the generated plots (`fpr_by_race.png`, `selection_rate_by_race.png`) and the CSV / JSON exports.

---

## Design notes (short version)

- **Why a knowledge graph rather than a feature vector?** The graph carries the *structure* of the data (defendant to charge, defendant to race, defendant to age group, charge category co-occurrence) rather than only its values. This makes feature contributions auditable through graph traversals.
- **Which embedding method?** FastRP (Fast Random Projection). It is in the Neo4j GDS library, runs in seconds on a graph of this size, and is well documented. Node2Vec is also available and would be a reasonable alternative. GraphSAGE needs node-level features richer than what COMPAS provides on its own.
- **Which classifier?** Logistic regression on the standardised embeddings combined with the raw numerical features (priors_count, age, juvenile counts). The classifier is interpretable, calibrated by default, and matches the "explainable to a regulator" constraint the domain demands.
- **Which fairness metric?** All of them. The repo deliberately does not pick a winner. It reports the numbers and leaves the choice to the deploying organisation, because the choice is a governance call rather than a model-author call.

For the longer write-up, see [docs/DESIGN.md](docs/DESIGN.md).

---

## Caveats

This is a teaching and portfolio artefact. The COMPAS dataset has well-documented limitations as a benchmark: selection bias (Broward County, Florida, 2013-2014 only), label noise (recorded charges within two years conflate true reoffending with policing intensity), and jurisdiction mismatch with the UK (OASys / OGRS3 operate on different feature sets). The numbers in `results/` should be read as a demonstration of the auditing approach, not as evidence of any particular fairness conclusion in the real world.

Two further caveats worth stating directly:

- The fairness metrics for the Asian and Native American test-set subgroups are noisy because n is in single digits. They are still reported in `results/fairness_audit.csv` but are excluded from the headline scalars in this README.
- The KG model here uses graph embeddings *combined with* the raw numerical features. The embedding-only model achieved AUC of around 0.5 on the held-out set, which is no better than chance. That is by design: the graph topology in COMPAS is relatively flat (every defendant shares a Race, Sex, and Age node, and charge nodes are reused heavily), so the embeddings are mainly useful as a regularisation signal on top of the tabular features. A richer underlying data source (for example OASys, which has hundreds of structured assessment fields) would likely produce a stronger embedding-only model.

---

## License

MIT. See [LICENSE](LICENSE). Corrections and pull requests welcome.

## References

- Angwin, J., Larson, J., Mattu, S., Kirchner, L. "Machine Bias." ProPublica, May 2016. https://www.propublica.org/article/machine-bias-risk-assessments-in-criminal-sentencing
- Chouldechova, A. "Fair prediction with disparate impact: a study of bias in recidivism prediction instruments." Big Data 5(2), 2017.
- Kleinberg, J., Mullainathan, S., Raghavan, M. "Inherent Trade-offs in the Fair Determination of Risk Scores." ITCS 2017.
- Bird, S. et al. "Fairlearn: A toolkit for assessing and improving fairness in AI." Microsoft, 2020.
- Statewatch. "UK: Over 1,300 people profiled daily by Ministry of Justice AI system to predict reoffending risk." April 2025. https://www.statewatch.org/news/2025/april/uk-over-1-300-people-profiled-daily-by-ministry-of-justice-ai-system-to-predict-re-offending-risk/
- Ministry of Justice. "AI Action Plan for Justice." July 2025. https://www.gov.uk/government/publications/ai-action-plan-for-justice/ai-action-plan-for-justice
