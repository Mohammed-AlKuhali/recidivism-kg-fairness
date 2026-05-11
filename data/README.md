# data/

This directory holds the COMPAS dataset and any derived intermediate files. Raw CSV downloads are gitignored (see the top-level `.gitignore`); only this README is committed.

## Source

The raw file is fetched by `src/data_loader.py` from:

https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv

Released by ProPublica alongside the 2016 "Machine Bias" investigation.

## Cleaning

`src/data_loader.py` applies the cleaning rules published in ProPublica's own analysis notebook: drop rows outside the -30 to +30 day arrest-to-screening gap, rows where `is_recid` is -1, rows for ordinary traffic charges (`c_charge_degree == 'O'`), and rows with missing `score_text`. After cleaning, the working table contains 6,172 defendants and 14 columns on the run that produced the results in this repo. The cleaned version is written to `data/compas-clean.csv`.

## Why this dataset

The COMPAS two-year reoffending dataset is the canonical benchmark for algorithmic-fairness work on criminal-justice risk scoring. It carries known limitations:

- Selection bias: the sample is Broward County, Florida, 2013 to 2014.
- Label noise: "reoffending" is operationalised as a recorded charge within two years, which conflates true reoffending with policing intensity.
- Jurisdiction mismatch: the UK uses OASys / OGRS3 and is moving to ARNS, which operate on different feature sets and label conventions.

These caveats are repeated in the top-level README. The dataset is appropriate for demonstrating an auditing pattern; it is not appropriate as a basis for policy claims about a real population.
