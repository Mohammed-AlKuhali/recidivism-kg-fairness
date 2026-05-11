# recidivism-kg-fairness

A small open-source demonstration of how a knowledge graph plus an explicit fairness audit can be used to interrogate reoffending-risk predictions. Built on the COMPAS dataset, Neo4j with the Graph Data Science library, and Fairlearn.

This repository is a portfolio artefact rather than a production system. It is built to illustrate one specific architectural pattern: storing reoffending features as an explicit, queryable graph rather than as a flat feature vector, so that disparate impact can be traced to specific edges, and fairness constraints can be made auditable rather than implicit.

---

## Why this exists

Reoffending-risk algorithms make decisions that affect people's lives.

- In the UK, OASys / OGRS3 generates around **9,400 reoffending assessments per week**. A 2015 internal Prison and Probation Service review found the tools were **less accurate for Black, Mixed-ethnicity, and younger offenders**, and the validity disparity remains unresolved in the live system. ARNS is expected to replace OASys in 2026.
- In the US, the COMPAS algorithm (Northpointe / Equivant) was the subject of the canonical ProPublica investigation in 2016. Northpointe and ProPublica were both correct, by different fairness metrics. Calibration and equalised false-positive rates are mathematically incompatible (Kleinberg–Mullainathan–Raghavan, 2016; Chouldechova, 2017).

The choice of which fairness metric to optimise is therefore a **governance decision**, not a purely technical one. The implication for system design is that the choice should be visible, auditable, and changeable, rather than hidden inside model weights.

This repo is one small experiment in that direction.

---

## What this repo contains

| Path | Purpose |
| --- | --- |
| `src/data_loader.py` | Downloads the ProPublica COMPAS dataset and produces a clean working table. |
| `src/graph_schema.py` | Creates the Neo4j schema (constraints, indexes) from `cypher/01_schema.cypher`. |
| `src/ingest.py` | Ingests defendants, charges, race / age groups, and outcomes into Neo4j as a labelled property graph. |
| `src/analysis.py` | Generates FastRP node embeddings via Neo4j GDS, trains a logistic-regression classifier in Python, and produces two-year reoffending predictions. |
| `src/fairness_audit.py` | Runs a Fairlearn audit across race subgroups: demographic parity, equalised odds, true-positive-rate parity, false-positive-rate parity. Compares with the COMPAS decile score for reference. |
| `src/visualise.py` | Produces audit plots into `results/`. |
| `cypher/` | Schema and example query files. |
| `docs/DESIGN.md` | Architecture and fairness-metric design notes. |
| `docker-compose.yml` | One-command Neo4j 5.x + GDS container. |

---

## How to run

### 1. Prerequisites
- Docker (Compose v2)
- Python 3.10+ (a 3.9 fallback is provided but 3.10+ is preferred)

### 2. Start Neo4j

```bash
docker compose up -d
# Neo4j browser available at http://localhost:7474  (user: neo4j  /  password: kgfair-demo)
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

End-to-end runtime is approximately 90 seconds on a 2024 MacBook.

---

## Results

End-to-end run on the cleaned ProPublica dataset (6,172 defendants, 1,543 held out for test). Numbers are from a single seeded run (random_state = 42).

| Predictor | Accuracy | Overall selection rate | DP difference (robust*) | EO difference (robust*) |
| --- | ---: | ---: | ---: | ---: |
| KG embeddings + logistic regression | **0.697** | 0.451 | 0.292 | 0.290 |
| COMPAS decile ≥ 7 (Northpointe threshold) | 0.658 | 0.266 | 0.285 | 0.290 |
| Priors ≥ 4 (deliberately naive baseline) | 0.649 | 0.286 | 0.294 | 0.273 |

*Robust = computed across subgroups with at least 30 test-set rows (African-American, Caucasian, Hispanic, Other). Asian and Native American test-set subgroups had n ≤ 10 and produced unstable metrics; the per-group numbers are still reported in `results/fairness_audit.csv` but excluded from the headline scalars.

### What the per-group breakdown actually says

False-positive rate by race subgroup (the canonical disparate-impact metric from the ProPublica investigation):

| Predictor | African-American FPR | Caucasian FPR | Ratio |
| --- | ---: | ---: | ---: |
| KG model | 0.363 | 0.204 | 1.78× |
| COMPAS decile ≥ 7 | 0.215 | 0.084 | 2.55× |
| Priors ≥ 4 baseline | 0.247 | 0.114 | 2.16× |

The COMPAS-style decile cutoff produces the lowest absolute FPRs but the *largest relative* disparity between subgroups (2.55×). The KG model is more accurate (0.697 vs 0.658) and has slightly tighter relative FPR disparity (1.78×) but a higher absolute FPR for every subgroup, because its overall selection rate is higher (0.451 vs 0.266). That trade-off — higher accuracy / smaller relative disparity / larger absolute false-positive rates — is the operational shape of the Kleinberg–Chouldechova result on this data.

### What the audit does not tell you

It does not tell you which predictor is "fairer". That depends on whether the deploying organisation chooses to optimise for:

- equal *relative* error rates between groups (in which case the KG model looks better),
- equal *absolute* false-positive burden (in which case COMPAS looks better because its overall selection rate is lower), or
- calibration (which is approximately the same for all three predictors, and is mathematically incompatible with strict equalised odds when base rates differ — see `docs/DESIGN.md`).

The point of the repo is to make that choice **visible and auditable**, not to make it for you.

See `results/` for the generated plots (`fpr_by_race.png`, `selection_rate_by_race.png`) and CSV / JSON exports.

---

## Design notes (short version)

- **Why a knowledge graph rather than a feature vector?** The KG carries the *structure* of the data (defendant–charge, defendant–prior, charge–category, charge–severity) rather than only its values. This makes feature contributions auditable through graph traversals.
- **Which embedding method?** FastRP (Fast Random Projection). It is in the Neo4j GDS Community Edition, runs in seconds on a graph of this size, and is well documented. Node2Vec would also work; GraphSAGE needs richer features than COMPAS provides.
- **Which classifier?** Logistic regression over the embeddings, with class-balanced weights. Interpretable, calibrated, and matches the "explainable for a regulator" constraint the domain demands.
- **Which fairness metric?** All of them. The repo deliberately does not pick a winner — it surfaces the trade-off and reports the numbers. Choosing the metric is a governance call that belongs with the deploying organisation, not with the model author.

For the longer write-up, see [docs/DESIGN.md](docs/DESIGN.md).

---

## Caveats

This is a teaching / portfolio artefact. The COMPAS dataset has well-documented limitations as a benchmark (selection effects, label noise, jurisdiction mismatch with the UK). The numbers in `results/` should be read as a demonstration of the auditing approach rather than as evidence of any particular fairness conclusion in the real world.

---

## License

MIT — see [LICENSE](LICENSE). Contributions and corrections welcome.

## References

- Angwin, J. et al. "Machine Bias." ProPublica, 2016.
- Chouldechova, A. "Fair prediction with disparate impact." Big Data, 2017.
- Kleinberg, J., Mullainathan, S., Raghavan, M. "Inherent Trade-offs in the Fair Determination of Risk Scores." ITCS, 2017.
- Bird, S. et al. "Fairlearn: A toolkit for assessing and improving fairness in AI." Microsoft, 2020.
- Ministry of Justice. "OASys Manual." (UK).
- Statewatch. "UK: Over 1,300 people profiled daily by Ministry of Justice AI system to predict reoffending risk." April 2025.
