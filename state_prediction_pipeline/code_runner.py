"""Capability-restricted Python model runner. Not a general hostile-code sandbox."""
from __future__ import annotations

import ast
import builtins
import copy
import json
import math
import subprocess
import sys

ALLOWED_NODES = {
    "Module", "FunctionDef", "arguments", "arg", "Return", "Assign", "AnnAssign", "AugAssign",
    "Expr", "If", "IfExp", "For", "While", "Break", "Continue", "Pass", "Import", "ImportFrom", "alias",
    "Name", "Load", "Store", "Constant", "List", "Tuple", "Dict", "Set", "Subscript", "Slice",
    "Attribute", "Call", "keyword", "BinOp", "UnaryOp", "BoolOp", "Compare", "ListComp", "DictComp",
    "SetComp", "GeneratorExp", "comprehension", "Add", "Sub", "Mult", "Div", "FloorDiv", "Mod", "Pow",
    "UAdd", "USub", "Not", "And", "Or", "Eq", "NotEq", "Lt", "LtE", "Gt", "GtE", "Is", "IsNot",
    "In", "NotIn", "JoinedStr", "FormattedValue", "Raise", "Try", "ExceptHandler",
}
BUILTINS = {name: getattr(builtins, name) for name in (
    "abs", "min", "max", "sum", "len", "range", "enumerate", "zip", "sorted", "reversed",
    "float", "int", "str", "bool", "dict", "list", "tuple", "set", "round", "all", "any",
    "isinstance", "ValueError", "TypeError", "KeyError", "Exception")}


def validate_source(source):
    if len(source) > 60000:
        raise ValueError("Prediction source exceeds 60,000 characters")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if type(node).__name__ not in ALLOWED_NODES:
            raise ValueError(f"Unsupported syntax: {type(node).__name__}")
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name.startswith("_"):
                raise ValueError("Private/dunder access is prohibited")
        if isinstance(node, (ast.FunctionDef, ast.arg)):
            name = node.name if isinstance(node, ast.FunctionDef) else node.arg
            if name.startswith("_"):
                raise ValueError("Private names are prohibited")
        if isinstance(node, ast.Import) and any(a.name not in ("math", "copy") for a in node.names):
            raise ValueError("Only math and copy imports are allowed")
        if isinstance(node, ast.ImportFrom):
            if node.module not in ("math", "copy") or node.level or any(a.name.startswith("_") for a in node.names):
                raise ValueError("Only public math/copy imports are allowed")
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise ValueError("Decorators are prohibited")
    return tree


def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "math" and not level:
        return math
    if name == "copy" and not level:
        return copy
    raise ValueError("Import denied")


def execute(payload):
    tree = validate_source(payload["code"])
    env = {"__builtins__": dict(BUILTINS, __import__=safe_import), "math": math, "copy": copy}
    exec(compile(tree, "<model_generated_predictor>", "exec"), env)
    if not callable(env.get("predict")) or not callable(env.get("readout")):
        raise ValueError("Define both predict and readout")
    state = copy.deepcopy(payload["state"])
    initial = env["readout"](copy.deepcopy(state))
    states = env["predict"](state, copy.deepcopy(payload["action"]), list(payload["query_times_s"]))
    if not isinstance(states, list) or len(states) != len(payload["query_times_s"]):
        raise ValueError("predict must return one state per query time")
    outputs = [env["readout"](copy.deepcopy(s)) for s in states]
    for item in [initial, *outputs]:
        value = item.get("cup_bottom_m") if isinstance(item, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("readout must contain a finite numeric cup_bottom_m")
    result = {"initial_readout": initial, "states": states, "readouts": outputs,
              "heights_m": [r["cup_bottom_m"] for r in outputs]}
    encoded = json.dumps(result, allow_nan=False)
    if len(encoded) > 250000:
        raise ValueError("Prediction output is too large")
    return result


def run_prediction(code, state, action, query_times_s, timeout=8):
    payload = {"code": code, "state": state, "action": action, "query_times_s": query_times_s}
    try:
        proc = subprocess.run([sys.executable, "-I", __file__, "--worker"],
                              input=json.dumps(payload, allow_nan=False), text=True, encoding="utf-8",
                              capture_output=True, timeout=timeout)
        if proc.returncode:
            return {"valid": False, "error": proc.stderr[-1500:] or proc.stdout[-1500:]}
        return {"valid": True, **json.loads(proc.stdout)}
    except (subprocess.TimeoutExpired, ValueError, TypeError) as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


if __name__ == "__main__":
    try:
        print(json.dumps(execute(json.load(sys.stdin)), allow_nan=False))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
