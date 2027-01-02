# Financial anomaly detector (spec §8.2)

`features.py` builds one row per company and full year from the backend database (the backend's own ratios), and
`detector.py` scores each row with three methods: robust z-scores, Isolation Forest, and a small PyTorch autoencoder
(10 numbers → 6 → 2 → 6 → 10). Each company is scored by a detector fitted on the *other* companies, against the
others' out-of-sample scores, as a new IPO would be. `ml_training/tests/test_anomaly.py` checks the pipeline on
synthetic data, where all three methods catch a planted warning sign.

```
backend/.venv/Scripts/python ml_training/anomaly_detector/features.py    # database must be running
backend/.venv/Scripts/python ml_training/anomaly_detector/detector.py    # about 5 minutes on the CPU
```

## Data (2027-01-02)

15 RHPs processed; 22 usable company-years from 11 companies. Left out:

- APPL Containers: no full statements were extracted.
- Social Worth Technologies: a lender. Loans it pays out are operating cash outflows (operating cash margin −168%),
  so it is not comparable with the rest (`EXCLUDED` in `features.py`).
- Shriram Food Industry and Krishna Buildspace: too many figures failed the validator's checks. Shriram's "total
  expenses" was read from the profit-after-tax row, which made its EBITDA margin about 100%. Any number built from a
  figure with `check_failed` is now treated as missing, so an extraction error cannot look like an anomaly. Before
  that fix, Shriram was the "most unusual" company.

## Results (22 company-years, leave one company out)

| method | planted warning sign caught | real company-years flagged |
|---|---|---|
| robust z-score | 9% | 18% |
| isolation forest | 9% | 14% |
| autoencoder | 32% | 18% |

"Caught" and "flagged" mean scored above the 90th percentile of the other companies. The planted sign is a copy of
each real row with profit up 60 points, operating cash margin −25%, receivables growing 120 points faster than
revenue and three times the receivable days. Rank agreement (Spearman): z-score vs forest 0.93, either vs the
autoencoder 0.5–0.6, the autoencoder with two different seeds only 0.43.

## What this shows

- **Unusual is not the same as worrying.** The most unusual rows are Jio (EBITDA margin 50%, strong cash flow) and
  Sagar Defence (net margin 30–35%): unusually *good*. The detectors measure distance in every direction, and know
  nothing about which direction is bad.
- **The planted sign is hard to see because real companies vary so much.** Oswal Cables FY2026 already looks like
  it (operating cash margin −8.5%, receivables growing 90 points faster than revenue, 137 receivable days), and
  Atomberg makes losses. Among 11 companies from different industries, one more odd row does not stand out.
- **The autoencoder is not stable.** With 20 training rows, a different random start gives a different ranking.
  The spec warns about this: a model fitted on a few IPOs has not learned general financial patterns.
- The rule-based observations in `backend/app/financial/trend_analyzer.py` already name these warning signs with
  documented thresholds (cash conversion, receivables outgrowing revenue, borrowings). For now they are more useful
  than any of the three models, and that is why the detector is not connected to the dashboard.

## Next steps (the owner's decisions)

1. One-sided scores: count only deviations in the worrying direction (lower cash margin, higher receivables gap,
   higher debt, lower interest cover), so an unusually profitable company is not flagged.
2. Compare within an industry, or against the same company's earlier years, instead of across all IPOs.
3. More companies. Every RHP processed adds about two rows; a few hundred would make the autoencoder worth
   revisiting.
4. Labelled cases: a handful of company-years where a person has judged "this deserves a closer look" would let the
   spec's "detection precision on labelled cases" be measured.
