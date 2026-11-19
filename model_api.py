"""Thin import bridge to Chenyan's tracked, official notebook.

The notebook is the sole model implementation. Only explicit configuration and
function definitions are loaded; setup, baseline loops and export cells never run.
"""
import ast
import hashlib
import json
import linecache
from pathlib import Path

NOTEBOOK_PATH = Path(__file__).with_name("llm_routing_baselines.ipynb")
CONFIG_NAMES = ("MODEL_IDS", "GENERATION_SETTINGS", "SYSTEM_PROMPT", "TEST_QUESTIONS")
FUNCTION_NAMES = ("format_question", "load_model", "generate_answer", "check_environment")


def _load_notebook_api(path):
    path = Path(path)
    notebook = json.loads(path.read_text(encoding="utf-8"))
    definitions = {}
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        filename = f"{path}:cell_{index}"
        for node in ast.parse(source, filename=filename).body:
            name = None
            if isinstance(node, ast.FunctionDef) and node.name in FUNCTION_NAMES:
                name = node.name
            elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in CONFIG_NAMES:
                    name = target.id
            if name is not None:
                if name in definitions:
                    raise ValueError(f"Duplicate official notebook API definition: {name}")
                definitions[name] = (node, filename, source)
    required = CONFIG_NAMES + FUNCTION_NAMES
    missing = set(required) - definitions.keys()
    if missing:
        raise ValueError(f"Official notebook API changed; missing: {sorted(missing)}")
    namespace = {"__name__": __name__, "__file__": str(path)}
    for name in required:
        node, filename, source = definitions[name]
        if name in CONFIG_NAMES:
            namespace[name] = ast.literal_eval(node.value)
        else:
            linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
            exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return {name: namespace[name] for name in required}


# Missing/incompatible tracked notebook fails explicitly; no local-copy fallback.
globals().update(_load_notebook_api(NOTEBOOK_PATH))
NOTEBOOK_SHA256 = hashlib.sha256(NOTEBOOK_PATH.read_bytes()).hexdigest()
__all__ = list(CONFIG_NAMES + FUNCTION_NAMES) + ["NOTEBOOK_PATH", "NOTEBOOK_SHA256"]
