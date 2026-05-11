"""Apply the Cypher schema (constraints + indexes) from cypher/01_schema.cypher."""

from __future__ import annotations

import logging
import sys

from neo4j import GraphDatabase

from .config import (
    CYPHER_DIR,
    NEO4J_DATABASE,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
)


log = logging.getLogger(__name__)


def apply_schema() -> None:
    schema_file = CYPHER_DIR / "01_schema.cypher"
    statements = [
        s.strip()
        for s in schema_file.read_text().split(";")
        if s.strip() and not s.strip().startswith("//")
    ]
    with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)) as driver:
        with driver.session(database=NEO4J_DATABASE) as session:
            for stmt in statements:
                log.info("Running: %s", stmt.split("\n")[0][:80])
                session.run(stmt)
    log.info("Schema applied (%d statements).", len(statements))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    apply_schema()


if __name__ == "__main__":
    sys.exit(main())
