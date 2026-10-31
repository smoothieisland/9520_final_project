import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))
import download_crsp  # noqa: E402


def test_queries_use_legacy_tables_and_window():
    q = download_crsp.queries("1990-01-01", "2020-12-31")
    assert set(q) == {"sp500_membership", "msf", "msedelist", "msenames"}
    assert "crsp.msp500list" in q["sp500_membership"]
    assert "FROM crsp.msf s" in q["msf"] and "EXISTS" in q["msf"]
    assert "crsp.msedelist" in q["msedelist"] and "crsp.msenames" in q["msenames"]
    for sql in q.values():
        assert "1990-01-01" in sql and "2020-12-31" in sql
    assert q["msf"].count("INTERVAL '13 months'") == 4  # study window and membership window


def test_dry_run_needs_no_connection():
    out = subprocess.run([sys.executable, str(SRC / "download_crsp.py"), "--dry-run"],
                         capture_output=True, text=True, check=True).stdout
    assert out.count("-- ") == 4 and "crsp.msf" in out


def test_sources_file_records_counts_ranges_and_checksums():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        files = {"sp500_membership": "permno,start,ending\n1,1990-01-01,2000-01-01\n",
                 "msf": "permno,date,ret\n1,1990-01-31,0.01\n1,1990-02-28,\n",
                 "msedelist": "permno,dlstdt,dlret\n",
                 "msenames": "permno,namedt,ticker\n1,1989-05-01,ABC\n"}
        for name, text in files.items():
            (d / f"{name}.csv").write_text(text)
        counts = {name: text.count("\n") - 1 for name, text in files.items()}
        download_crsp.write_sources(d, "1990-01-01", "2020-12-31", "someone",
                                    download_crsp.queries("1990-01-01", "2020-12-31"), counts)
        md = (d / "SOURCES.md").read_text()
    assert "| msf.csv | 2 | 1990-01-31 to 1990-02-28 |" in md
    assert "| msedelist.csv | 0 | None to None |" in md
    assert md.count("```sql") == 4 and "Do not redistribute" in md


def test_paper_query_matches_cortesi_notebook():
    # get_data.ipynb, cell 3 (github.com/FedericoCortesi/finNN_code): same tables, columns, filters
    q = " ".join(download_crsp.paper_queries("2000-01-01", "2024-12-31")["sp500_daily"].split())
    assert ("SELECT s.permno, s.date, s.ret, s.prc AS close, s.vol, s.openprc AS open, "
            "s.askhi AS high, s.bidlo AS low, s.cfacpr FROM crsp.dsf AS s INNER JOIN "
            "crsp.msp500list AS m ON s.permno = m.permno WHERE s.date BETWEEN m.start AND m.ending "
            "AND s.date BETWEEN '2000-01-01' AND '2024-12-31' ORDER BY s.permno, s.date") == q


def test_sources_file_does_not_touch_data_files():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        text = "permno,date,ret\n1,2000-01-03,0.01\n"
        (d / "sp500_daily.csv").write_text(text)
        download_crsp.write_sources(d, "2000-01-01", "2024-12-31", "someone",
                                    download_crsp.paper_queries("2000-01-01", "2024-12-31"),
                                    {"sp500_daily": 1}, "SOURCES_daily.md")
        assert (d / "sp500_daily.csv").read_text() == text
        assert "| sp500_daily.csv | 1 | 2000-01-03 to 2000-01-03 |" in (d / "SOURCES_daily.md").read_text()
