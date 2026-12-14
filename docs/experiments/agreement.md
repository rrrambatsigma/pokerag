# Agreement

## Core

- dataset: `core`
- pair: `Aul` vs `Rambat`
- rows used: 2040 of 2157
- raw agreement: 0.6132
- Cohen's kappa unweighted: 0.1860
- Cohen's kappa weighted (quadratic): 0.4270

Weighting: quadratic, `w(i,j) = 1 - (i-j)^2 / (K-1)^2`.
Rows without both original annotator levels, summaries, and adjudicator-only rows are excluded.

## Confusion matrix

| Aul \ Rambat | 0 | 1 | 2 |
|---|---:|---:|---:|
| 0 | 1119 | 754 | 4 |
| 1 | 4 | 54 | 26 |
| 2 | 0 | 1 | 78 |

## Label distribution

| Label | Aul | Rambat |
|---|---:|---:|
| 0 | 1877 | 1123 |
| 1 | 84 | 809 |
| 2 | 79 | 108 |

## Disagreement summary

| Label pair | Rows |
|---|---:|
| 0-1 | 758 |
| 0-2 | 4 |
| 1-2 | 27 |

Disagreement rows: 789 across 80 queries.
No labels were changed to improve agreement.

## Adjudication provenance

- rows: 2157
- adjudicators: {'Meiva': 2140, 'curator': 17}
- resolution notes: 2
- curator rows: 17

## Complex

- dataset: `complex`
- pair: `Aul` vs `Rambat`
- rows used: 420 of 440
- raw agreement: 0.8762
- Cohen's kappa unweighted: 0.6850
- Cohen's kappa weighted (quadratic): 0.8181

Weighting: quadratic, `w(i,j) = 1 - (i-j)^2 / (K-1)^2`.
Rows without both original annotator levels, summaries, and adjudicator-only rows are excluded.

## Confusion matrix

| Aul \ Rambat | 0 | 1 | 2 |
|---|---:|---:|---:|
| 0 | 304 | 17 | 0 |
| 1 | 10 | 50 | 24 |
| 2 | 0 | 1 | 14 |

## Label distribution

| Label | Aul | Rambat |
|---|---:|---:|
| 0 | 321 | 314 |
| 1 | 84 | 68 |
| 2 | 15 | 38 |

## Disagreement summary

| Label pair | Rows |
|---|---:|
| 0-1 | 27 |
| 1-2 | 25 |

Disagreement rows: 52 across 17 queries.
No labels were changed to improve agreement.

## Adjudication provenance

- rows: 440
- adjudicators: {'Meiva': 440}
- resolution notes: 2
- curator rows: 0
