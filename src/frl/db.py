"""DuckDB helpers. SQL lives in sql/*.sql; Python only fills paths and runs it."""
import re
from string import Template

import duckdb

from frl.config import DB_PATH, SQL


def connect(path=DB_PATH, read_only=False):
    # No progress bar: it would print widgets into notebooks.
    con = duckdb.connect(str(path), read_only=read_only)
    con.execute("SET enable_progress_bar = false")
    return con


def read_sql(name, **params):
    """Read sql/<name>; fill ${placeholders} such as ${data} only when params are given,
    so a literal $ (e.g. in a regex) in other files is left alone."""
    text = (SQL / name).read_text()
    return Template(text).substitute(params) if params else text


def run_script(con, name, **params):
    con.execute(read_sql(name, **params))


def queries(name, **params):
    """Split a file of '-- name: x' blocks into {x: sql}, keeping file order."""
    parts = re.split(r"^--\s*name:\s*(\w+)\s*$", read_sql(name, **params), flags=re.M)
    return {k: v.strip().rstrip(";") for k, v in zip(parts[1::2], parts[2::2])}
