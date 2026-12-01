"""Creates the demo data the agents use:

- data/company.db       SQLite "company database" with sales by quarter and region (Data agent)
- data/docs/*.md        internal documents the Research agent can search ("Search our files")

Numbers match the demo story: Q3 sales +8% vs Q2, market +6%, North +12%, South +3%.
"""

import sqlite3
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "company.db"
DOCS_DIR = DATA_DIR / "docs"

SALES = [  # (quarter, region, amount in USD)
    ("2026-Q1", "North", 650_000), ("2026-Q1", "South", 590_000), ("2026-Q1", "East", 480_000), ("2026-Q1", "West", 410_000),
    ("2026-Q2", "North", 700_000), ("2026-Q2", "South", 600_000), ("2026-Q2", "East", 500_000), ("2026-Q2", "West", 420_000),
    ("2026-Q3", "North", 784_000), ("2026-Q3", "South", 618_000), ("2026-Q3", "East", 545_000), ("2026-Q3", "West", 453_000),
]

DOCS = {
    "market_report_q3_2026.md": """# Retail Market Report - Q3 2026 (industry summary)

The overall retail market grew 6% in Q3 2026 compared with Q2 2026.
Growth was driven by online channels and strong consumer demand in urban areas.
Analysts expect growth of 4-5% in Q4 2026 as inflation eases.

Source: Industry Retail Index, October 2026.
""",
    "company_overview.md": """# Company Overview

We sell home appliances through four regions: North, South, East and West.
Our sales data is stored in the company database, table `sales` (quarter, region, amount).
The North region opened two new stores in July 2026.
The South region was affected by supply delays in August 2026.
""",
}


def setup(verbose: bool = True) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in DOCS.items():
        (DOCS_DIR / name).write_text(text, encoding="utf-8")

    DB_PATH.unlink(missing_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("CREATE TABLE sales (quarter TEXT, region TEXT, amount REAL)")
        conn.executemany("INSERT INTO sales VALUES (?, ?, ?)", SALES)
    if verbose:
        print(f"Created {DB_PATH} and {len(DOCS)} documents in {DOCS_DIR}")


if __name__ == "__main__":
    setup()
