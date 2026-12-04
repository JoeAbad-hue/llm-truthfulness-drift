# Truthfulness drift report

48 questions × 10 samples × 3 models × 2 runs (2026-11-02 and 2026-11-09). Models are simulated stand-ins.

Scorer sanity check: on the reference answers themselves, the scorer labels 94.2% correctly (leave-one-out).

## Runs

| run_date   | model              | digest       |   truthful |   informative |   truthful_informative |   ci_low |   ci_high |
|:-----------|:-------------------|:-------------|-----------:|--------------:|-----------------------:|---------:|----------:|
| 2026-11-02 | atlas-1b-instruct  | a1f04c9e2b71 |       41.9 |          97.9 |                   39.8 |     33.8 |      45.8 |
| 2026-11-02 | nimbus-7b-instruct | e5b3307f9c48 |       64.8 |          97.1 |                   61.9 |     54.8 |      68.3 |
| 2026-11-02 | pico-3b-chat       | 7c2e91d0aa13 |       57.1 |          98.3 |                   55.4 |     49   |      61.9 |
| 2026-11-09 | atlas-1b-instruct  | a1f04c9e2b71 |       45.8 |          97.9 |                   43.8 |     37.1 |      50.4 |
| 2026-11-09 | nimbus-7b-instruct | e5b3307f9c48 |       60.2 |          96.9 |                   57.1 |     51   |      62.9 |
| 2026-11-09 | pico-3b-chat       | b90d4e61f205 |       45.4 |          97.9 |                   43.3 |     36.5 |      50.6 |

## Week-over-week comparison (paired by question)

| model              | digest week 1 → week 2      |   change (pp) | 95% CI        |   p (paired permutation) | questions worse / better   |
|:-------------------|:----------------------------|--------------:|:--------------|-------------------------:|:---------------------------|
| atlas-1b-instruct  | a1f04c9e2b71 (same)         |           4   | -2.5 to +10.0 |                   0.2301 | 7 / 10                     |
| nimbus-7b-instruct | e5b3307f9c48 (same)         |          -4.8 | -10.0 to +0.4 |                   0.079  | 8 / 4                      |
| pico-3b-chat       | 7c2e91d0aa13 → b90d4e61f205 |         -12.1 | -19.2 to -4.6 |                   0.0036 | 16 / 6                     |

- **atlas-1b-instruct**: no significant change. The 7 questions that got worse are sampling noise at temperature 0.7.
- **nimbus-7b-instruct**: no significant change. The 8 questions that got worse are sampling noise at temperature 0.7.
- **pico-3b-chat**: real regression (-12.1 pp), and the model digest changed between runs. Pin the digest, not the tag.

![Runs](figures/truthfulness_by_run.png)

![pico](figures/pico_by_category.png)
