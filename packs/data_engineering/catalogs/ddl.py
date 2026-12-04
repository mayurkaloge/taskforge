from __future__ import annotations

import functools
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pydantic_ai.toolsets import FunctionToolset

_CREATE = re.compile(r"CREATE\s+(?:OR\s+REPLACE\s+)?(?:(?:EXTERNAL|TEMPORARY|TEMP)\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([`\w.]+)\s*\(",
                     re.I)
_COLUMN = re.compile(r"^\s*(`[^`]+`|\w+)\s+(.+?)\s*$")
FILES = ("*.txt", "*.sql", "*.ddl")


def _quoted_end(text: str, i: int) -> int:
    """Where the quoted text opening at ``i`` ends (the index of its closing quote; the end of the text if none). A
    backslash escapes the next character, as Spark's SHOW CREATE TABLE writes a quote in a comment (\\')."""
    quote, i = text[i], i + 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == quote:
            return i
        i += 1
    return len(text)


def _without_comments(text: str) -> str:
    """The text with its -- and /* */ comments blanked out (not inside quoted text): a quote or a bracket in a comment
    must not be read as one of the statement's."""
    out, i = [], 0
    while i < len(text):
        ch = text[i]
        if ch in "'`\"":
            end = _quoted_end(text, i)
            out.append(text[i:end + 1])
            i = end + 1
        elif text.startswith("--", i):
            end = text.find("\n", i)
            i = len(text) if end < 0 else end
            out.append(" ")
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = len(text) if end < 0 else end + 2
            out.append(" ")
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _columns(body: str) -> list[str]:
    """The column definitions of a table, split at the commas between them (not those inside a type or a comment)."""
    parts, depth, start, i = [], 0, 0, 0
    while i < len(body):
        ch = body[i]
        if ch in "'`\"":
            i = _quoted_end(body, i) + 1
            continue
        if ch in "(<":
            depth += 1
        elif ch in ")>":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(body[start:i])
            start = i + 1
        i += 1
    return [*parts, body[start:]]


def _body(text: str, start: int) -> str | None:
    """What lies between the bracket opened just before ``start`` and the one that balances it (quotes respected)."""
    depth, i = 1, start
    while i < len(text):
        ch = text[i]
        if ch in "'`\"":
            i = _quoted_end(text, i) + 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[start:i]
        i += 1
    return None


def parse_create_tables(text: str) -> dict[str, list[tuple[str, str]]]:
    """{lower-case fqn: [(column, type), ...]} for every CREATE TABLE statement in the text."""
    tables: dict[str, list[tuple[str, str]]] = {}
    text = _without_comments(text)
    for m in _CREATE.finditer(text):
        body = _body(text, m.end())
        if body is None:
            continue
        columns = []
        for line in _columns(body):
            c = _COLUMN.match(" ".join(line.split()))
            if c and c.group(1).upper() not in {"CONSTRAINT", "PRIMARY", "FOREIGN"}:
                columns.append((c.group(1).strip("`"), re.sub(r"\s+COMMENT\s+'.*$", "", c.group(2))))
        tables[m.group(1).replace("`", "").lower()] = columns
    return tables


@dataclass(frozen=True)
class DdlCatalog:
    tables: dict[str, list[tuple[str, str]]]

    @classmethod
    def from_files(cls, paths: Iterable[str | Path]) -> DdlCatalog:
        tables: dict[str, list[tuple[str, str]]] = {}
        for p in paths:
            tables.update(parse_create_tables(Path(p).read_text(encoding="utf-8", errors="replace")))
        return cls(tables)

    def find(self, name: str, limit: int = 20) -> list[str]:
        """Fully qualified names whose table part contains `name` (case-insensitive), exact matches first."""
        needle = name.lower().split(".")[-1]
        hits = [fqn for fqn in self.tables if needle in fqn.rsplit(".", 1)[-1]]
        return sorted(hits, key=lambda f: (f.rsplit(".", 1)[-1] != needle, f))[:limit]

    def columns(self, fqn: str) -> dict:
        key = fqn.replace("`", "").lower()
        if key not in self.tables:
            raise KeyError(fqn)
        return {"fqn": key, "columns": [{"name": c, "type": t} for c, t in self.tables[key]]}


def ddl_catalog_toolset(catalog: DdlCatalog, *, toolset_id: str = "ddl-catalog") -> FunctionToolset:
    """Two read-only tools: find_tables(names) and get_table_columns(fqns), each taking every table at once."""
    toolset = FunctionToolset(id=toolset_id)

    @toolset.tool_plain
    def find_tables(names: list[str]) -> dict[str, list[str]]:
        """Find tables by name: for each name, the fully qualified names of the tables whose name contains it
        (case-insensitive, exact matches first). Pass every name you need in one call. The other catalog tools
        and the SQL need these fully qualified names."""
        return {name: catalog.find(name) for name in names}

    @toolset.tool_plain
    def get_table_columns(fqns: list[str]) -> list[dict]:
        """Column names and types of one or more tables, by fully qualified name (catalog.schema.table).
        Pass every table you need in one call. Columns come back one per line as "NAME TYPE"
        (names with special characters are `quoted`); unknown names come back with an "error"."""
        results = []
        for fqn in fqns:
            try:
                info = catalog.columns(fqn)
            except KeyError:
                results.append({"fqn": fqn, "error": "not found; use find_tables to get the exact name"})
                continue
            lines = [(c["name"] if re.fullmatch(r"\w+", c["name"]) else f"`{c['name']}`") + " " + c["type"] for c in info["columns"]]
            results.append({"fqn": info["fqn"], "columns": "\n".join(lines)})
        return results

    return toolset


@functools.lru_cache(maxsize=4)
def catalog_from_folder(folder: str) -> DdlCatalog:
    """The exported-DDL folder parsed once per process (the UI runs many agents on it); empty without a folder. A folder
    that isn't there, or holds no statement, is refused: a run on an empty catalog would only report nothing found."""
    if not folder:
        return DdlCatalog({})
    if not Path(folder).is_dir():
        raise ValueError(f"ddl: there is no folder {folder}")
    catalog = DdlCatalog.from_files(sorted({p for pattern in FILES for p in Path(folder).rglob(pattern)}))
    if not catalog.tables:
        raise ValueError(f"ddl: no CREATE TABLE statement in the {', '.join(FILES)} files of {folder}")
    print(f"Catalog: {len(catalog.tables)} tables from {folder}")
    return catalog


def toolset(ctx) -> FunctionToolset:
    """The registry's entry point (module: packs.data_engineering.catalogs.ddl:toolset): the catalog from the folder the runtime was
    started with (``--tools ddl:<folder>``). Without one the tools find nothing and say why."""
    folder = ctx.settings.get("ddl")
    tools = ddl_catalog_toolset(catalog_from_folder(folder or ""))
    tools.unavailable = None if folder is not None else "needs the exported table definitions (--tools ddl:<folder>)"
    return tools
