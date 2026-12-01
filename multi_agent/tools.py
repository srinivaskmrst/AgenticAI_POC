"""Tools the specialist agents can use (the "chips" in the diagram).

Research agent: search_files (our documents)
Data agent:     run_sql (company database, read-only) + calculator
"""

import ast
import operator
import re
import sqlite3

from agents.base import function_tool
from multi_agent.setup_data import DB_PATH, DOCS_DIR


# ---------- Research agent tools ----------
def search_files(query: str) -> str:
    """Keyword search over our internal documents. Returns matching lines with the file name
    (or the whole document if the query names the file)."""
    words = [w for w in re.split(r"[^a-z0-9%]+", query.lower()) if len(w) > 2 and w != "md"]
    hits = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if path.stem.lower() in query.lower():
            hits.append(f"[{path.name}]\n{text}")
            continue
        for line in text.splitlines():
            if line.strip() and any(w in line.lower() for w in words):
                hits.append(f"[{path.name}] {line.strip()}")
    return "\n".join(hits) if hits else "No matching documents found."


# ---------- Data agent tools ----------
def run_sql(query: str) -> str:
    """Runs a read-only SELECT query on the company database."""
    if not query.strip().lower().startswith("select"):
        raise ValueError("Only SELECT queries are allowed.")
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        cur = conn.execute(query)
        cols = [c[0] for c in cur.description]
        rows = cur.fetchall()
    return "\n".join([" | ".join(cols)] + [" | ".join(str(v) for v in r) for r in rows])


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def calculator(expression: str) -> str:
    """Exact arithmetic, e.g. '(2400000 - 2220000) / 2220000 * 100'."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("Only numbers and + - * / ** ( ) are allowed.")
    return str(round(ev(ast.parse(expression, mode="eval").body), 4))


def data_catalog() -> str:
    """What data exists, so the orchestrator plans with real quarter names instead of guessing."""
    quarters = run_sql("SELECT DISTINCT quarter FROM sales ORDER BY quarter").splitlines()[1:]
    docs = ", ".join(p.name for p in sorted(DOCS_DIR.glob("*.md")))
    return (f"Data available:\n- Sales database quarters: {', '.join(quarters)} (latest: {quarters[-1]})\n"
            f"- Internal documents: {docs}")


# ---------- Tool definitions sent to the LLM ----------
SEARCH_FILES_TOOL = function_tool(
    "search_files", "Search our internal company documents and reports by keywords.",
    {"query": "Keywords to search for, e.g. 'market Q3 growth'."})
RUN_SQL_TOOL = function_tool(
    "run_sql", "Run a read-only SQLite SELECT on the company database. "
    "Table: sales(quarter TEXT like '2026-Q3', region TEXT, amount REAL in USD).",
    {"query": "A single SQLite SELECT statement."})
CALCULATOR_TOOL = function_tool(
    "calculator", "Evaluate an arithmetic expression exactly (use for percentages).",
    {"expression": "Arithmetic expression using numbers and + - * / ** ( )."})

HANDLERS = {"search_files": search_files, "run_sql": run_sql, "calculator": calculator}
