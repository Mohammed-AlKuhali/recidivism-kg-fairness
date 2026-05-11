// Schema constraints and indexes for the recidivism knowledge graph.
// Run once before ingestion. Idempotent.

CREATE CONSTRAINT defendant_id IF NOT EXISTS
  FOR (d:Defendant) REQUIRE d.id IS UNIQUE;

CREATE CONSTRAINT charge_desc IF NOT EXISTS
  FOR (c:Charge) REQUIRE c.description IS UNIQUE;

CREATE CONSTRAINT race_name IF NOT EXISTS
  FOR (r:RaceGroup) REQUIRE r.name IS UNIQUE;

CREATE CONSTRAINT age_band IF NOT EXISTS
  FOR (a:AgeGroup) REQUIRE a.band IS UNIQUE;

CREATE CONSTRAINT sex_name IF NOT EXISTS
  FOR (s:Sex) REQUIRE s.name IS UNIQUE;

CREATE INDEX defendant_priors IF NOT EXISTS
  FOR (d:Defendant) ON (d.priors_count);

CREATE INDEX defendant_decile IF NOT EXISTS
  FOR (d:Defendant) ON (d.decile_score);
