import importlib
from types import ModuleType

from . import answer

MODULES = (answer,)


def output_modules() -> list[tuple[str | None, ModuleType]]:
    """(pack, module) for every module holding result types: the core's (pack None), then those of the packs that are on."""
    from agents.runtime.packs import enabled_packs

    return [(None, m) for m in MODULES] + [(p.name, importlib.import_module(ref)) for p in enabled_packs() for ref in p.outputs]


__all__ = ["MODULES", "answer", "output_modules"]
