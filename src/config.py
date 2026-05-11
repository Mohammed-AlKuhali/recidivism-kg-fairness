"""Configuration: defaults for Neo4j connection and data paths."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CYPHER_DIR = PROJECT_ROOT / "cypher"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "kgfair-demo")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")


COMPAS_URL = (
    "https://raw.githubusercontent.com/propublica/compas-analysis/"
    "master/compas-scores-two-years.csv"
)
COMPAS_CSV = DATA_DIR / "compas-scores-two-years.csv"
COMPAS_CLEAN = DATA_DIR / "compas-clean.csv"


RANDOM_SEED = 42
TEST_FRACTION = 0.25
EMBEDDING_DIM = 64
