"""Next-day panel with 2025 as the test year (pipeline "test2025" in panel.get).

    python src/volatility.py --path <CRSP csv.gz> --end 2025-12-31 --out data/processed/through_2025
    python src/panel_2025.py          # split dates, row counts, thresholds

Splits by target day: train through 2022, val 2023-2024, test 2025 onward.

  train, val : the paper pipeline's rows, as in the grid (panel.PaperData): the 100 lags and
               the target lie inside the split, and all of them inside [lo, hi], the pooled
               0.1/99.9 percentiles of the training rows' lags and target.
  test       : every row with 100 lags and a target. Lags may reach back into 2024 (they are
               known at decision time) and are capped at [lo, hi] as model inputs; the target
               is floored at lo and has no cap. `filtered()` is the same panel with the
               grid's filter on test as well: rows with a lag or target outside [lo, hi]
               are dropped. That filter uses the target, i.e. the day after the decision.
  features   : log v z-scored per lag with the mean and std of the kept training rows.

On kept train and val rows capping and flooring change nothing, so features and targets
there equal PaperData's (tests/test_panel_2025.py checks this against the pipeline).
"""

import threads  # noqa: F401  (first: caps BLAS threads)

import copy
from pathlib import Path

import numpy as np
import pandas as pd

import panel

DIR = panel.ROOT / "data" / "processed" / "through_2025"
MATRIX_PATH, CLEAN_PATH = DIR / "gk_var_matrix.parquet", DIR / "sp500_daily_clean.parquet"
VAL_START, TEST_START = "2023-01-01", "2025-01-01"


def weighted_percentile(x, counts, q):
    """np.percentile(np.repeat(x, counts), q) without building the repeated array."""
    order = np.argsort(x)
    x, c = x[order], np.cumsum(counts[order])
    pos = q / 100 * (c[-1] - 1)
    i = int(np.floor(pos))
    a, b = x[np.searchsorted(c, [i, min(i + 1, c[-1] - 1)], side="right")]
    return float(a + (b - a) * (pos - i))


class Panel2025(panel.VolData):
    def __init__(self, v, ret, dates, permnos, bounds, lags=panel.LAGS, clip=panel.WINSOR):
        T, N = v.shape
        self.h, self.lags = 1, lags
        self.dates, self.permnos, self.ret = dates, permnos, ret
        self.bounds = dict(zip(panel.SPLITS, bounds))
        present = ~np.isnan(v)

        # indexed by target day t here; the interface indexes by decision day t - 1
        def in_lags(a):
            """Sum of a over the `lags` days before each day (0 where there are too few)."""
            C, out = panel._cumsum0(a.astype(float)), np.zeros((T, N))
            out[lags:] = C[lags:T] - C[:T - lags]
            return out

        complete = present & (in_lags(present) == lags)
        inside = {s: np.zeros((T, 1), dtype=bool) for s in panel.SPLITS}
        for s, (a, b) in self.bounds.items():
            inside[s][a + (0 if s == "test" else lags):b] = True

        tr = complete & inside["train"]
        C = panel._cumsum0(tr.astype(float))
        t = np.arange(T)
        uses = (C[np.minimum(t + lags + 1, T)] - C[t + 1]) * present  # times each value is a training lag
        x, y = v[uses > 0], v[tr]
        n_uses = uses[uses > 0].round().astype(np.int64)
        self.lo = min(weighted_percentile(x, n_uses, clip), float(np.percentile(y, clip)))
        self.hi = max(weighted_percentile(x, n_uses, 100 - clip), float(np.percentile(y, 100 - clip)))
        if self.lo <= 0:
            raise ValueError(f"lower threshold {self.lo} is not positive")
        bad = present & ((v < self.lo) | (v > self.hi))
        kept = complete & (in_lags(bad) == 0) & ~bad

        rows = {"train": kept & inside["train"], "val": kept & inside["val"], "test": complete & inside["test"]}
        self.mask, self.kept = np.zeros((T, N), dtype=bool), np.zeros((T, N), dtype=bool)
        self._days = {}
        for s, r in rows.items():
            self.mask[:-1] |= r[1:]
            self._days[s] = np.flatnonzero(r.any(1)) - 1
        self.kept[:-1] = kept[1:]

        self.vc = np.clip(v, self.lo, self.hi)
        self.logv = np.log(self.vc)
        self.log_target = np.full((T, N), np.nan)
        self.log_target[:-1] = np.log(np.maximum(v[1:], self.lo))
        self.n_floored = int((rows["test"] & (v < self.lo)).sum())
        self.n_above = int((rows["test"] & (v > self.hi)).sum())

        td, j = np.nonzero(rows["train"])
        lag = [self.logv[td - lags + i, j] for i in range(lags)]
        self.x_mean = np.array([a.mean() for a in lag])
        self.x_std = np.array([a.std() for a in lag])

        self._C = panel._cumsum0(np.where(present, self.vc, 0.0))
        self._K = panel._cumsum0(present.astype(float))

    def filtered(self):
        """The same panel with the grid's filter on test rows too (shares all arrays)."""
        out = copy.copy(self)
        out.mask = self.mask & self.kept
        return out

    def days(self, split, frac=1.0, stride=1):
        d = self._days[split]
        if frac < 1:
            d = d[int(round(len(d) * (1 - frac))):]
        return d[::stride]

    def log_lags(self, days):
        """(len(days), stocks, lags) capped log variance, most recent last; NaN if missing."""
        idx = np.asarray(days)[:, None] + np.arange(1 - self.lags, 1)
        return self.logv[idx].transpose(0, 2, 1)

    def features(self, days):
        return np.nan_to_num((self.log_lags(days) - self.x_mean) / self.x_std, nan=0.0)


def split_bounds(dates, val_start=VAL_START, test_start=TEST_START):
    d = pd.DatetimeIndex(dates)
    b, c = d.searchsorted(val_start), d.searchsorted(test_start)
    if c >= len(d):
        raise ValueError(f"no data from {test_start} on: the panel ends {d[-1].date()}")
    return (0, int(b)), (int(b), int(c)), (int(c), len(d))


_CACHE = {}


def get(h=1):
    if h != 1:
        raise ValueError("the test2025 panel forecasts one day ahead only (h = 1)")
    if "panel" not in _CACHE:
        dates, permnos, v, ret = panel.load(MATRIX_PATH, CLEAN_PATH)
        _CACHE["panel"] = Panel2025(v, ret, dates, permnos, split_bounds(dates))
    return _CACHE["panel"]


def describe(d, k=100):
    lines = [f"thresholds on annualized variance: lo {d.lo:.3e}, hi {d.hi:.3f}"]
    for label, p in (("train/val as in the grid, test unfiltered", d), ("test filtered as in the grid", d.filtered())):
        lines.append(label)
        for s in panel.SPLITS if p is d else ("test",):
            days = p.days(s)
            m = p.mask[days]
            first, last = (str(p.dates[i + 1])[:10] for i in (days[0], days[-1]))
            lines.append(f"  {s:5s}: {m.sum():>9,} rows, {len(days):,} target days ({first} to {last}), "
                         f"stocks per day min/median/max {m.sum(1).min()}/{int(np.median(m.sum(1)))}/{m.sum(1).max()}"
                         + (f"  ** {int((m.sum(1) < k).sum())} days below k = {k} **" if (m.sum(1) < k).any() else ""))
    lines.append(f"test targets floored at lo: {d.n_floored}; above hi (kept uncapped): {d.n_above}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe(get()))
