from __future__ import annotations

import ast
import logging
import re
from typing import Any

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp

from agents.runtime import Check, OutputType, ValidationContext, ValidationIssue, decline_field

logging.getLogger("sqlglot").setLevel(logging.ERROR)

WRITES = {"saveAsTable", "insertInto", "save", "overwrite", "overwritePartitions", "write", "writeTo", "writeStream", "foreachBatch",
          "saveAsTextFile", "saveAsPickleFile", "saveAsHadoopFile", "saveAsNewAPIHadoopFile", "saveAsSequenceFile", "saveAsHadoopDataset",
          "saveAsNewAPIHadoopDataset", "to_csv", "to_parquet", "to_excel", "to_json", "to_sql", "to_pickle", "to_feather", "to_hdf", "to_orc",
          "rm", "remove", "unlink", "rmdir", "removedirs", "rmtree", "mv", "cp", "put", "mkdirs", "truncate", "delete", "vacuum",
          "system", "popen", "Popen", "call", "check_call", "check_output"}
INDIRECT = {"exec", "eval", "compile", "getattr", "setattr", "delattr", "__import__", "globals", "vars", "breakpoint"}
MODULES = {"subprocess", "shutil", "importlib"}
CHANGES = ("drop", "truncate", "delete", "insert", "update", "merge", "alter", "create", "replace", "copy", "vacuum", "optimize",
           "msck", "restore", "clone", "convert", "reorg", "fsck", "grant", "revoke")
CHANGE_WORDS = re.compile(r"\b(" + "|".join(CHANGES) + r")\s+(table|into|from|view|schema|database|or\s+replace|if\s+exists)\b", re.IGNORECASE)


class PysparkResult(BaseModel):
    code: str = Field(description="A complete PySpark script; reads sources, builds the result as a DataFrame named `result`")
    open_questions: list[str] = Field(default=[], description="Every assumption a human must confirm")
    out_of_scope: str | None = decline_field()


def parses(output: PysparkResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """The script is valid Python."""
    if not output.code.strip():
        return [ValidationIssue("no_code", "the script is empty")]
    try:
        ast.parse(output.code)
    except SyntaxError as e:
        return [ValidationIssue("syntax_error", f"line {e.lineno}: {e.msg}")]
    return []


def _strings(tree: ast.AST) -> list[str]:
    """Every string the script holds, with pieces joined back: 'DROP' + ' TABLE x', 'DR' 'OP', f'DROP {t}'."""
    out = []

    def text(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = text(node.left), text(node.right)
            return None if left is None or right is None else left + right
        if isinstance(node, ast.JoinedStr):
            return "".join(text(v) if isinstance(v, ast.Constant) else " x " for v in node.values)
        return None

    for node in ast.walk(tree):
        if (t := text(node)) is not None:
            out.append(t)
    return out


def _changes(text: str) -> str | None:
    """What a string would change if run as SQL: the statement's first word, or None for a query or a non-statement."""
    flat = " ".join(text.split())
    try:
        parsed = sqlglot.parse_one(flat, read="spark")
    except Exception:
        parsed = None
    if isinstance(parsed, (exp.DDL, exp.DML, exp.TruncateTable, exp.Grant)):
        return flat.split(" ", 1)[0].lower()
    if isinstance(parsed, exp.Command) and flat.split(" ", 1)[0].lower() in CHANGES:
        return flat.split(" ", 1)[0].lower()
    if m := CHANGE_WORDS.search(flat):
        return m.group(1).lower()
    return None


def read_only(output: PysparkResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """The script reads and transforms only. It looks at what the script names (attributes that write, modules that
    reach the file system or a shell, calls that hide what they do) and at every SQL string it holds, parsed."""
    try:
        tree = ast.parse(output.code)
    except SyntaxError:
        return []
    found = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in WRITES}
    found |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in INDIRECT}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names if a.name.split(".")[0] in MODULES}
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in MODULES:
            found.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
            mode = next((a.value for a in node.args[1:2] if isinstance(a, ast.Constant)), None) or next(
                (k.value.value for k in node.keywords if k.arg == "mode" and isinstance(k.value, ast.Constant)), "")
            if any(ch in str(mode) for ch in "wax+"):
                found.add("open(..., 'w')")
    found |= {f"SQL {word.upper()}" for s in _strings(tree) if (word := _changes(s))}
    return [ValidationIssue("not_read_only", f"the script must only read and transform; remove: {sorted(found)}")] if found else []


PYSPARK = OutputType(
    name="pyspark",
    description="A PySpark script that reads sources and builds a result DataFrame",
    model=PysparkResult,
    builtin=(parses,),
    optional=(Check("read_only", "The script reads and transforms only: no writers, file or shell access, hidden calls, or SQL that changes anything", read_only),),
    files=lambda out: {"output.py": out.code},
)
