# CRSP S&P 500 daily constituent data (WRDS web query)

Licensed CRSP data, downloaded under MIT's WRDS subscription. Do not redistribute; the data
file is git-ignored.

## File

| file | original WRDS name | size (bytes) | sha256 |
|---|---|---|---|
| sp500_daily_v2.csv.gz | ohnblteoy5lj6hmg.csv.gz | 244694407 | `7c97834f5cfd9d3d1b1df8ae7c245eddd34a07bbe3399a9d51c50056ff338228` |

## Query

- WRDS query 11838127, product `crsp_a_indexes` (CRSP Annual Update > Index - Version 2 (CIZ)
  > S&P 500 Index Constituents), submitted 2026-10-27 15:56 via the MIT Day Pass account.
- Output: daily CIZ stock records for S&P 500 members (INDNO 1000500) on each day they were
  members, with each stock's membership window (MbrStartDt, MbrEndDt). All 39 query variables
  plus INDNO, MbrStartDt, MbrEndDt (42 columns). gzip-compressed CSV, dates YYYY-MM-DD.
- Equivalent to the daily query in Cortesi et al. (arXiv:2603.02620, Appendix B.3; crsp.dsf
  joined with crsp.msp500list), but in CRSP's v2 (CIZ) format and extended through 2025.

## Contents (checked 2026-10-28)

- 3,281,130 rows; 2000-01-03 to 2025-12-31; 6,539 trading days; 1,107 PERMNOs.
- 2000-2024 subset: 3,155,383 rows (the paper reports 3,155,303).
- No duplicate (PERMNO, date) rows; every row lies inside its membership window.
- Members per day: 498 to 508, median 500.
- DlyRet missing on 111 rows (0.003%).
