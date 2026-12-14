# Restricted data (not distributed)

The demographics of the HCP Aging participants are under the NIMH Data Archive (NDA)
data-use terms and cannot be redistributed. Only this README is tracked by git.

To run `scripts/03_statistics.py`, the sex-comparison figures and
`analysis/02_sex_comparison.ipynb`, request access to the HCP-Aging data at
https://nda.nih.gov and save the subject table here as:

    data/restricted/HCP_Aging_all_subjects.csv

Columns used: `src_subject_id`, `sex` and `interview_age` (in months). The second line of
the file holds the description of each column, as downloaded.
