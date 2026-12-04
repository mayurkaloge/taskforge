import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agents.library.tables import TableError, read_table


def main() -> int:
    job = json.load(sys.stdin)
    try:
        kwargs = dict(job["inputs"])
        for name, path in job["tables"].items():
            kwargs[name] = read_table(Path(path))
        spec = importlib.util.spec_from_file_location("skill_script", job["path"])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = module.run(**kwargs)
    except TableError as e:
        json.dump({"error": str(e)}, sys.stdout)
        return 1
    except Exception as e:
        json.dump({"error": f"{type(e).__name__}: {e}"}, sys.stdout)
        return 1
    json.dump(result, sys.stdout, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
