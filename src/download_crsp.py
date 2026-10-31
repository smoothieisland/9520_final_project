"""Download S&P 500 monthly stock data from CRSP via WRDS.

    python src/download_crsp.py --user YOUR_WRDS_USERNAME           # monthly (default)
    python src/download_crsp.py --user YOUR_WRDS_USERNAME --paper   # the paper's daily data
    python src/download_crsp.py --dry-run [--paper]                 # print the SQL only

Writes the query results, unmodified, to data/raw/crsp/ and a provenance file
data/raw/crsp/SOURCES.md (queries, row counts, date coverage, SHA-256 checksums).

Tables (CRSP legacy format, as in Cortesi et al., arXiv:2603.02620, Appendix B.3, which
joins crsp.dsf with crsp.msp500list; we use the monthly file instead of the daily one):
  crsp.msp500list : S&P 500 membership windows (permno, start, ending)
  crsp.msf        : monthly stock file (returns, prices, shares outstanding)
  crsp.msedelist  : delisting returns, which msf.ret does not include
  crsp.msenames   : name history (ticker, company name, share and exchange codes)

--paper instead runs, verbatim, the query in Cortesi et al.'s get_data.ipynb
(github.com/FedericoCortesi/finNN_code, src/data/get_data.ipynb): daily rows of crsp.dsf
for S&P 500 members while they are members, 2000-01-01 to 2024-12-31, written to
sp500_daily.csv. It has no delisting returns and no rows outside membership windows.

In the default monthly pull, stock rows are kept from 13 months before each membership window to 13 months after it,
so models can use 12 months of lagged features and every portfolio formed while a stock
is a member can be paid that stock's next-month return, even if it left the index.

CRSP data are licensed: the CSVs are git-ignored and must not be redistributed. Only
SOURCES.md is committed. The connection uses psycopg2 directly (the `wrds` package
pins an older pandas); credentials come from ~/.pgpass if present, else a prompt.
"""

import argparse
import csv
import datetime as dt
import getpass
import hashlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "crsp"
HOST, PORT, DBNAME = "wrds-pgdata.wharton.upenn.edu", 9737, "wrds"
PAD = "13 months"


def queries(start, end):
    """name -> SQL. Membership windows overlapping [start, end], and stock data for them."""
    members = f"""
        SELECT permno, start, ending
        FROM crsp.msp500list
        WHERE ending >= DATE '{start}' AND start <= DATE '{end}'"""
    in_window = f"""
        EXISTS (
            SELECT 1 FROM crsp.msp500list m
            WHERE m.permno = s.permno
              AND m.ending >= DATE '{start}' AND m.start <= DATE '{end}'
              AND s.date BETWEEN m.start - INTERVAL '{PAD}' AND m.ending + INTERVAL '{PAD}')"""
    permnos = f"SELECT permno FROM ({members}) w"
    return {
        "sp500_membership": members + "\n        ORDER BY permno, start",
        "msf": f"""
        SELECT s.permno, s.date, s.ret, s.retx, s.prc, s.shrout, s.vol, s.cfacpr, s.cfacshr
        FROM crsp.msf s
        WHERE s.date BETWEEN DATE '{start}' - INTERVAL '{PAD}' AND DATE '{end}' + INTERVAL '{PAD}'
          AND {in_window.strip()}
        ORDER BY s.permno, s.date""",
        "msedelist": f"""
        SELECT permno, dlstdt, dlstcd, dlret, dlretx
        FROM crsp.msedelist
        WHERE permno IN ({permnos})
        ORDER BY permno, dlstdt""",
        "msenames": f"""
        SELECT permno, namedt, nameendt, ticker, comnam, shrcd, exchcd, siccd
        FROM crsp.msenames
        WHERE permno IN ({permnos})
        ORDER BY permno, namedt""",
    }


def paper_queries(start, end):
    """The daily query of Cortesi et al. (get_data.ipynb, cell 3), unchanged."""
    return {"sp500_daily": f"""
        SELECT
            s.permno,
            s.date,
            s.ret,
            s.prc AS close,
            s.vol,
            s.openprc AS open,
            s.askhi AS high,
            s.bidlo AS low,
            s.cfacpr
        FROM
            crsp.dsf AS s
        INNER JOIN
            crsp.msp500list AS m ON s.permno = m.permno
        WHERE
            s.date BETWEEN m.start AND m.ending
            AND s.date BETWEEN '{start}' AND '{end}'
        ORDER BY
            s.permno,
            s.date"""}


def connect(user):
    import psycopg2

    kwargs = dict(host=HOST, port=PORT, dbname=DBNAME, user=user, sslmode="require")
    try:
        return psycopg2.connect(**kwargs)  # uses ~/.pgpass if it has an entry
    except psycopg2.OperationalError as e:
        if "password" not in str(e).lower():
            raise
    return psycopg2.connect(**kwargs, password=getpass.getpass(f"WRDS password for {user}: "))


def export(conn, sql, path):
    """Stream a query to CSV (header row, empty field = NULL). Returns the row count."""
    with conn.cursor() as cur, path.open("w", newline="") as f:
        try:
            cur.copy_expert(f"COPY ({sql}) TO STDOUT WITH CSV HEADER", f)
        except Exception:  # COPY not permitted: fall back to fetching rows
            conn.rollback()
            f.seek(0)
            f.truncate()
            cur.execute(sql)
            w = csv.writer(f)
            w.writerow([c.name for c in cur.description])
            while rows := cur.fetchmany(50_000):
                w.writerows(rows)
    with path.open() as f:
        return sum(1 for _ in f) - 1


def column_range(path, column):
    with path.open() as f:
        values = [row[column] for row in csv.DictReader(f) if row[column]]
    return (min(values), max(values)) if values else (None, None)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_sources(out_dir, start, end, user, sql, counts, filename="SOURCES.md"):
    date_col = {"sp500_membership": "start", "msf": "date", "msedelist": "dlstdt",
                "msenames": "namedt", "sp500_daily": "date"}
    lines = [
        "# CRSP S&P 500 data (via WRDS)", "",
        "Licensed CRSP data, downloaded under MIT's WRDS subscription. Do not redistribute;",
        "the CSV files are git-ignored. Regenerate with `python src/download_crsp.py --user <wrds user>`.", "",
        f"- Downloaded: {dt.datetime.now().astimezone().isoformat(timespec='seconds')} by WRDS user `{user}`",
        f"- Server: {HOST}:{PORT}/{DBNAME} (CRSP legacy tables)",
        f"- Requested window: {start} to {end}"
        + ("" if "sp500_daily" in sql else f" (stock rows padded by {PAD} each side of membership)"), "",
        "| file | rows | date range | sha256 |", "|---|---|---|---|",
    ]
    for name, n in counts.items():
        path = out_dir / f"{name}.csv"
        lo, hi = column_range(path, date_col[name])
        lines.append(f"| {path.name} | {n} | {lo} to {hi} | `{sha256(path)}` |")
    lines += ["", "## Queries", ""]
    for name, q in sql.items():
        lines += [f"### {name}", "", "```sql", q.strip(), "```", ""]
    (out_dir / filename).write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", help="WRDS username")
    ap.add_argument("--start", help="first day (default 1963-07-01; 2000-01-01 with --paper)")
    ap.add_argument("--end", default="2024-12-31", help="last day of the window")
    ap.add_argument("--paper", action="store_true", help="the paper's daily query instead")
    ap.add_argument("--out", type=Path, default=RAW_DIR)
    ap.add_argument("--dry-run", action="store_true", help="print the queries and exit")
    args = ap.parse_args()

    start = args.start or ("2000-01-01" if args.paper else "1963-07-01")
    sql = (paper_queries if args.paper else queries)(start, args.end)
    if args.dry_run:
        for name, q in sql.items():
            print(f"-- {name}\n{q.strip()};\n")
        return
    if not args.user:
        ap.error("--user is required (your WRDS username)")

    args.out.mkdir(parents=True, exist_ok=True)
    conn = connect(args.user)
    counts = {}
    try:
        conn.set_session(readonly=True)
        for name, q in sql.items():
            counts[name] = export(conn, q, args.out / f"{name}.csv")
            print(f"{name}: {counts[name]} rows")
    finally:
        conn.close()
    filename = "SOURCES_daily.md" if args.paper else "SOURCES.md"
    write_sources(args.out, start, args.end, args.user, sql, counts, filename)
    print(f"wrote {args.out / filename}")


if __name__ == "__main__":
    main()
