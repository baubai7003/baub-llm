"""Safe mathematical calculator plugin using Python AST."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

PLUGIN_INFO = {
    "id": "calculator",
    "name": "Calculatrice",
    "description": "Effectue des calculs mathématiques précis en toute sécurité.",
    "version": "1.1.0",
}

MAX_EXPR_LENGTH = 500
MAX_EXPONENT = 1000
MAX_BASE_FOR_POW = 1_000_000


def _safe_pow(base: int | float, exp: int | float) -> int | float:
    if isinstance(exp, (int, float)) and abs(exp) > MAX_EXPONENT:
        raise ValueError(f"Exposant trop grand (max ±{MAX_EXPONENT}).")
    if isinstance(base, (int, float)) and abs(base) > MAX_BASE_FOR_POW and abs(exp) > 10:
        raise ValueError("Puissance trop grande pour être calculée en sécurité.")
    return operator.pow(base, exp)


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _safe_pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "pi": math.pi,
    "e": math.e,
}


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS:
        val = _SAFE_FUNCS[node.id]
        if isinstance(val, (int, float)):
            return val
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        fn = _SAFE_FUNCS[node.func.id]
        if callable(fn):
            args = [_eval_node(a) for a in node.args]
            return fn(*args)
    raise ValueError("Expression mathématique non autorisée ou invalide.")


def calculate(arguments: dict[str, Any]) -> str:
    expr = str(arguments.get("expression", "")).strip()
    if not expr:
        return "Erreur : expression vide."
    if len(expr) > MAX_EXPR_LENGTH:
        return f"Erreur : expression trop longue (max {MAX_EXPR_LENGTH} caractères)."

    expr_clean = expr.replace(",", ".").replace("^", "**")
    try:
        tree = ast.parse(expr_clean, mode="eval")
        result = _eval_node(tree)
        return f"{expr} = {result}"
    except ZeroDivisionError:
        return "Erreur : division par zéro."
    except (SyntaxError, ValueError, OverflowError, TypeError) as exc:
        return f"Erreur de calcul : {exc}"


TOOLS = [
    {
        "name": "calculate",
        "description": "Calcule une expression mathématique (ex: '(125 * 48) + 320' ou 'sqrt(144)').",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Expression mathématique à évaluer.",
                }
            },
            "required": ["expression"],
        },
        "handler": calculate,
    }
]
