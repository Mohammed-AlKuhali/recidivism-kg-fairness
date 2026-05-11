"""Ingest the cleaned COMPAS table into Neo4j as a labelled property graph.

Graph model
-----------
(:Defendant)-[:HAS_RACE]->(:RaceGroup)
(:Defendant)-[:HAS_AGE_GROUP]->(:AgeGroup)
(:Defendant)-[:HAS_SEX]->(:Sex)
(:Defendant)-[:CHARGED_WITH]->(:Charge)

The Defendant node carries the numerical features (priors_count, decile_score,
two_year_recid). The categorical attributes are normalised into their own
nodes so they can be traversed and counted easily.
"""

from __future__ import annotations

import logging
import sys

import pandas as pd
from neo4j import GraphDatabase

from .config import (
    COMPAS_CLEAN,
    NEO4J_DATABASE,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
)


log = logging.getLogger(__name__)


INGEST_CYPHER = """
UNWIND $rows AS row
MERGE (d:Defendant {id: row.id})
SET d.sex_value = row.sex,
    d.age = toInteger(row.age),
    d.priors_count = toInteger(row.priors_count),
    d.juv_fel_count = toInteger(row.juv_fel_count),
    d.juv_misd_count = toInteger(row.juv_misd_count),
    d.juv_other_count = toInteger(row.juv_other_count),
    d.c_charge_degree = row.c_charge_degree,
    d.decile_score = toInteger(row.decile_score),
    d.score_text = row.score_text,
    d.two_year_recid = toInteger(row.two_year_recid)

MERGE (r:RaceGroup {name: row.race})
MERGE (d)-[:HAS_RACE]->(r)

MERGE (a:AgeGroup {band: row.age_cat})
MERGE (d)-[:HAS_AGE_GROUP]->(a)

MERGE (s:Sex {name: row.sex})
MERGE (d)-[:HAS_SEX]->(s)

MERGE (c:Charge {description: row.c_charge_desc})
ON CREATE SET c.degree = row.c_charge_degree
MERGE (d)-[:CHARGED_WITH]->(c);
"""


def ingest(batch_size: int = 500) -> None:
    df = pd.read_csv(COMPAS_CLEAN)
    log.info("Loaded %d rows from %s", len(df), COMPAS_CLEAN)
    rows = df.to_dict(orient="records")
    with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)) as driver:
        with driver.session(database=NEO4J_DATABASE) as session:
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                session.run(INGEST_CYPHER, rows=batch)
                log.info("Ingested rows %d to %d", start, start + len(batch))
            # quick summary
            summary = session.run(
                "MATCH (d:Defendant) RETURN count(d) AS defendants"
            ).single()
            log.info("Total defendants in graph: %d", summary["defendants"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ingest()


if __name__ == "__main__":
    sys.exit(main())
