"""Generate FastRP node embeddings via Neo4j GDS, train a classifier in Python,
and produce two-year reoffending predictions.

The pipeline is deliberately small:
  1. Project the relevant subgraph into a GDS in-memory graph.
  2. Run FastRP (Fast Random Projection) to produce node embeddings.
  3. Pull defendant embeddings back into pandas.
  4. Train a logistic regression to predict `two_year_recid`.
  5. Save predictions and the test-set labels for the fairness audit step.

FastRP is in the Neo4j GDS Community Edition, runs in seconds on a graph of
this size, and is well documented. Node2Vec would also work; GraphSAGE would
need richer features than COMPAS provides on its own.
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
from neo4j import GraphDatabase
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    COMPAS_CLEAN,
    EMBEDDING_DIM,
    NEO4J_DATABASE,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    RANDOM_SEED,
    RESULTS_DIR,
    TEST_FRACTION,
)


log = logging.getLogger(__name__)


GRAPH_NAME = "kgfair-recidivism"


PROJECT_CYPHER = f"""
CALL gds.graph.project(
  '{GRAPH_NAME}',
  ['Defendant', 'RaceGroup', 'AgeGroup', 'Sex', 'Charge'],
  ['HAS_RACE', 'HAS_AGE_GROUP', 'HAS_SEX', 'CHARGED_WITH']
)
YIELD graphName, nodeCount, relationshipCount
"""

DROP_CYPHER = f"CALL gds.graph.drop('{GRAPH_NAME}', false) YIELD graphName"

FASTRP_CYPHER = f"""
CALL gds.fastRP.stream(
  '{GRAPH_NAME}',
  {{
    embeddingDimension: {EMBEDDING_DIM},
    iterationWeights: [0.0, 1.0, 1.0, 1.0],
    normalizationStrength: 0.5,
    randomSeed: {RANDOM_SEED}
  }}
)
YIELD nodeId, embedding
WITH gds.util.asNode(nodeId) AS n, embedding
WHERE 'Defendant' IN labels(n)
RETURN n.id AS defendant_id, embedding
"""


def project_and_embed(session) -> pd.DataFrame:
    log.info("Dropping any existing in-memory graph projection…")
    session.run(DROP_CYPHER).consume()

    log.info("Projecting graph into GDS…")
    summary = session.run(PROJECT_CYPHER).single()
    log.info(
        "Projected '%s': %d nodes, %d relationships",
        summary["graphName"],
        summary["nodeCount"],
        summary["relationshipCount"],
    )

    log.info("Running FastRP (dim=%d)…", EMBEDDING_DIM)
    result = session.run(FASTRP_CYPHER).data()
    log.info("Pulled %d defendant embeddings", len(result))

    rows = [
        {"defendant_id": r["defendant_id"], **{f"e{i}": v for i, v in enumerate(r["embedding"])}}
        for r in result
    ]
    embeddings = pd.DataFrame(rows)
    session.run(DROP_CYPHER).consume()
    return embeddings


def train_and_predict(
    embeddings: pd.DataFrame, labels: pd.DataFrame, tabular: pd.DataFrame
) -> pd.DataFrame:
    """Train a logistic regression on graph embeddings combined with the small
    set of raw numerical features that exist on the defendant node.

    Combining the two is a deliberate choice: the embedding captures *structural*
    information (charge-category co-occurrence, race / age / sex co-locations
    in the graph), while the raw numerical features capture *quantitative*
    signals like prior counts. The fairness audit downstream tests the joint
    model, which is the realistic deployable artefact.
    """
    df = embeddings.merge(labels, on="defendant_id", how="inner")
    df = df.merge(tabular, on="defendant_id", how="inner")
    embedding_cols = [c for c in df.columns if c.startswith("e")]
    numeric_cols = ["age", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count"]
    feature_cols = embedding_cols + numeric_cols

    # Drop any rows that ended up with NaNs in the embedding or features
    df = df.dropna(subset=feature_cols + ["two_year_recid"]).reset_index(drop=True)

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_FRACTION,
        random_state=RANDOM_SEED,
        stratify=df["two_year_recid"],
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    model.fit(train_df[feature_cols].values, train_df["two_year_recid"].values)

    test_probs = model.predict_proba(test_df[feature_cols].values)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)

    log.info(
        "Test AUC: %.3f (n_test=%d, baseline rate=%.3f)",
        roc_auc_score(test_df["two_year_recid"].values, test_probs),
        len(test_df),
        test_df["two_year_recid"].mean(),
    )

    out = test_df[["defendant_id", "two_year_recid"]].copy()
    out["kg_prob"] = test_probs
    out["kg_pred"] = test_preds
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    compas = pd.read_csv(COMPAS_CLEAN)
    labels = compas[["id", "two_year_recid", "race", "sex", "age_cat", "decile_score"]].rename(
        columns={"id": "defendant_id"}
    )
    tabular = compas[
        ["id", "age", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count"]
    ].rename(columns={"id": "defendant_id"})

    with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)) as driver:
        with driver.session(database=NEO4J_DATABASE) as session:
            embeddings = project_and_embed(session)

    predictions = train_and_predict(embeddings, labels, tabular)
    full = predictions.merge(
        labels[["defendant_id", "race", "sex", "age_cat", "decile_score"]],
        on="defendant_id",
        how="left",
    )
    out_path = RESULTS_DIR / "predictions.csv"
    full.to_csv(out_path, index=False)
    log.info("Wrote %d test-set predictions → %s", len(full), out_path)


if __name__ == "__main__":
    sys.exit(main())
