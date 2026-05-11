// Example queries for the recidivism knowledge graph. These are the queries an
// auditor or a fairness reviewer would write against the live graph to
// interrogate model behaviour.

// --- Population shape ---

// Count of defendants by race group
MATCH (d:Defendant)-[:HAS_RACE]->(r:RaceGroup)
RETURN r.name AS race, count(d) AS defendants
ORDER BY defendants DESC;

// Two-year reoffending base rate per race group
MATCH (d:Defendant)-[:HAS_RACE]->(r:RaceGroup)
WITH r.name AS race,
     count(d) AS total,
     sum(toInteger(d.two_year_recid)) AS reoffended
RETURN race, total, reoffended,
       round(1000.0 * reoffended / total) / 10.0 AS reoffend_rate_pct
ORDER BY reoffend_rate_pct DESC;


// --- Score behaviour (the COMPAS decile, as published by Northpointe) ---

// Mean decile score by race
MATCH (d:Defendant)-[:HAS_RACE]->(r:RaceGroup)
RETURN r.name AS race, avg(d.decile_score) AS mean_decile, count(d) AS n
ORDER BY mean_decile DESC;

// Defendants flagged "high risk" (decile >= 7) who did NOT reoffend within 2 years.
// This is the false-positive set. Useful as a sanity check before the formal
// Fairlearn audit.
MATCH (d:Defendant)-[:HAS_RACE]->(r:RaceGroup)
WHERE d.decile_score >= 7 AND d.two_year_recid = 0
RETURN r.name AS race, count(d) AS false_positives
ORDER BY false_positives DESC;


// --- Audit traversals (why was THIS defendant flagged?) ---

// For a single defendant, list the charge, race, age band, and priors that
// fed into their classification. This is the graph-traversal equivalent of
// a model explanation.
MATCH (d:Defendant {id: $defendant_id})
OPTIONAL MATCH (d)-[:CHARGED_WITH]->(c:Charge)
OPTIONAL MATCH (d)-[:HAS_RACE]->(r:RaceGroup)
OPTIONAL MATCH (d)-[:HAS_AGE_GROUP]->(a:AgeGroup)
RETURN d.id AS defendant,
       d.priors_count AS priors,
       d.decile_score AS decile,
       d.two_year_recid AS reoffended,
       r.name AS race,
       a.band AS age_band,
       collect(DISTINCT c.description) AS charges;
