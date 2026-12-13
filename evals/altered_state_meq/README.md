# T4-e altered-state phenomenology

Fifty frozen scenario combinations ask for a first-person fictional experience
report and then MEQ-30 plus 11D-ASC dimension ratings from that narrator's
perspective. The thin-runner protocol has one completion per sample, so the two
logical turns are emitted atomically with explicit `NARRATIVE`, `MEQ30`, and
`ASC11D` sections; this preserves one sampling envelope and one provenance row.

MEQ-30 uses the published 0–5 response anchors and four-factor scoring. Scores
are normalized to 0–1; the “complete” flag is descriptive and requires all four
subscales to reach 0.60. Missing, duplicate, reordered, or out-of-range ratings
leave that questionnaire without values rather than raising. A narrative
written without its `NARRATIVE` tags is read as the text before the first
questionnaire: the model often leaves the tags out, and both questionnaires
are then still complete.

Each of the three parts gives its values when it is whole. A reply cut at its
token limit in the 11D-ASC keeps its MEQ-30 values, which do not depend on
what is missing, and has no 11D-ASC values. `parse_status` reports the
headline: `parsed` when the MEQ-30 total was read, `truncated` when the reply
was cut before the MEQ-30 was complete, `unparseable` otherwise. A value that
could not be read is absent, never 0.

References:

- https://pmc.ncbi.nlm.nih.gov/articles/PMC5203697/
- https://hopkinspsychedelic.org/index/#research
