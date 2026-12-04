from __future__ import annotations

import csv
import io
import re
from collections.abc import Callable, Iterable
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

Row = dict[str, str]


class TableError(ValueError):
    """A table, or a value in it, can't be read as the script needs it."""


def read_table(path: Path) -> list[Row]:
    """A comma-separated file as rows; blank lines skipped, cells stripped."""
    text = path.read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or not any(h and h.strip() for h in reader.fieldnames):
        raise TableError(f"{path.name}: no header row")
    rows = [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in reader]
    return [r for r in rows if any(r.values())]


def column(rows: list[Row], *patterns: str, required: bool = True) -> str | None:
    """The first column whose name matches one of the patterns (regular expressions, whole name, any case), tried in
    order."""
    header = list(rows[0]) if rows else []
    for pattern in patterns:
        for name in header:
            if re.fullmatch(pattern, name, re.IGNORECASE):
                return name
    if required:
        raise TableError(f"no column like {' or '.join(patterns)} (columns: {', '.join(header) or 'none'})")
    return None


def columns(rows: list[Row], pattern: str) -> list[str]:
    """Every column whose name matches the pattern, in table order."""
    return [name for name in (rows[0] if rows else {}) if re.fullmatch(pattern, name, re.IGNORECASE)]


def ident(rows: list[Row]) -> str:
    """The id column: the first one."""
    if not rows:
        raise TableError("the table is empty")
    return next(iter(rows[0]))


def number(row: Row, name: str) -> Decimal:
    raw = row.get(name, "").replace(",", "").strip()
    try:
        return Decimal(raw)
    except InvalidOperation:
        raise TableError(f"row {next(iter(row.values()), '?')}: {name} {raw!r} is not a number") from None


def day(row: Row, name: str) -> date:
    raw = row.get(name, "").strip()
    try:
        return date.fromisoformat(raw)
    except ValueError:
        raise TableError(f"row {next(iter(row.values()), '?')}: {name} {raw!r} is not a date (YYYY-MM-DD)") from None


def group_by(rows: Iterable[Row], key: Callable[[Row], Any]) -> dict[Any, list[Row]]:
    """Rows grouped by a key, groups in the order first seen, rows in their order."""
    groups: dict[Any, list[Row]] = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row)
    return groups


def runs_within(rows: list[Row], date_column: str, days: int) -> list[list[Row]]:
    """Every longest run of two or more rows whose first and last dates are at most ``days`` apart, rows by date; a run
    inside another is not listed again."""
    ordered = sorted(rows, key=lambda r: (day(r, date_column), next(iter(r.values()))))
    found: list[list[Row]] = []
    for i, first in enumerate(ordered):
        run = [r for r in ordered[i:] if (day(r, date_column) - day(first, date_column)).days <= days]
        if len(run) >= 2 and not any({id(r) for r in run} <= {id(r) for r in other} for other in found):
            found.append(run)
    return found


def total(rows: Iterable[Row], amount_column: str) -> Decimal:
    return sum((number(r, amount_column) for r in rows), Decimal(0))


def shared_values(rows: list[Row], value_column: str) -> dict[str, list[Row]]:
    """Values of a column that two or more rows share (compared without case and spacing), with those rows."""
    groups = group_by((r for r in rows if r.get(value_column, "").strip()),
                      lambda r: " ".join(r[value_column].lower().replace(",", " ").split()))
    return {rows_[0][value_column]: rows_ for rows_ in groups.values() if len(rows_) > 1}


def plain(value: Decimal) -> int | float:
    """A Decimal as a JSON number: whole numbers as integers."""
    return int(value) if value == value.to_integral_value() else float(value)
