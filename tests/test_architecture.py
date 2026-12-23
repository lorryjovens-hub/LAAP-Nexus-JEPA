"""Import-layer guards: model/environment modules must not depend on trainer modules."""
import ast
from pathlib import Path

NEXUS = Path(__file__).resolve().parents[1] / "nexus"
TRAINERS = {p.stem for p in NEXUS.glob("*.py") if p.stem.endswith("_train")}


def _imports(path):
    names = set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            names.add(node.module.split(".")[0])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("nexus."):
                    names.add(alias.name.split(".")[1])
    return names


def test_non_trainer_modules_do_not_import_trainers():
    offenders = {}
    for path in sorted(NEXUS.glob("*.py")):
        if path.stem in TRAINERS:
            continue
        bad = _imports(path) & TRAINERS
        if bad:
            offenders[path.name] = sorted(bad)
    assert offenders == {}


def test_compatibility_reexports():
    from nexus.lcad_train import LCAD
    from nexus.nano_train import objective
    from nexus.scale_train import inventory
    from nexus.self_train import SelfNexus

    assert LCAD is not None and objective is not None
    assert SelfNexus is not None and inventory is not None
