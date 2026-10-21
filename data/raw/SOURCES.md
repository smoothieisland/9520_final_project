# Raw data sources

Downloaded 2026-10-20 from the Kenneth R. French Data Library
(https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
Files are unmodified; do not edit them by hand.

| Folder | File | URL |
|---|---|---|
| `ff3/`  | `F-F_Research_Data_Factors_CSV.zip` → `F-F_Research_Data_Factors.csv` | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip |
| `ff25/` | `25_Portfolios_5x5_CSV.zip` → `25_Portfolios_5x5.csv` | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_5x5_CSV.zip |

## Vintage
- Both files: "created using the 202608 CRSP database"; CSV timestamps 2026-09-24.
- Monthly coverage: 1926-07 to 2026-08 (1202 months).
- RF: 1-month T-bill from Ibbotson Associates through 2024-05, ICE BofA US 1-Month
  Treasury Bill Index from 2024-06 (per the file header).

## Layout notes
- Values are percent; dates are YYYYMM. Missing values are coded -99.99 or -999.
- `F-F_Research_Data_Factors.csv`: monthly table (Mkt-RF, SMB, HML, RF) on lines 5-1207,
  annual table after the line "Annual Factors: January-December".
- `25_Portfolios_5x5.csv`: we use "Average Value Weighted Returns -- Monthly"
  (header on line 16, data lines 17-1218; no missing values). Later tables are
  equal-weighted, annual, firm counts, market caps, and BE/ME — ignore them.
- Portfolio returns are raw; subtract RF for excess returns. Mkt-RF is already excess;
  SMB and HML are long-short and are not adjusted.

## SHA-256
```
593f4fbef03181bc0b22ff6292f217689dd1fb79355049ca905d95b262040a66  ff3/F-F_Research_Data_Factors_CSV.zip
d7d7fe37b150b5b15c9c069b3ba101dfe1af568c6d7b5db6e73cd0a6c0c9e5e5  ff3/F-F_Research_Data_Factors.csv
e02edcd282d8993cf3133e71181665f888ecb57c202a99a9cbd6cdf7fc6b8429  ff25/25_Portfolios_5x5_CSV.zip
35bdb8ac2e38d25100e83ef8ef7cb748c500fd96a95c9cf51e92d339847f2e24  ff25/25_Portfolios_5x5.csv
```
