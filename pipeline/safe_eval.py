"""
pipeline/safe_eval.py — AST-based safe expression evaluator for derived features.

Evaluates simple mathematical expressions using only a whitelist of allowed
AST nodes and functions. Never uses eval(), exec(), or compile().

Provides:
  SafeExprEvaluator          — validate + evaluate expressions over numpy arrays
  _apply_derived_features    — apply a {expr: col_name} dict to a feature matrix
  _extract_feature_deps      — parse which base features an expression depends on
"""

import ast
import numpy as np
from typing import Optional


# ── Whitelist ─────────────────────────────────────────────────────────

ALLOWED_OPS   = {ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub}
# ALLOWED_NODES includes structural nodes AND operator nodes (all returned by ast.walk)
ALLOWED_NODES = {
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant,
    ast.Load,                       # Name load context
    *ALLOWED_OPS,                   # operator singleton nodes
    ast.arguments, ast.arg,         # never appear in eval-mode expressions but be safe
}
ALLOWED_FUNCS = {
    "log":    lambda x: np.log1p(np.maximum(x, 0)),
    "log1p":  lambda x: np.log1p(np.maximum(x, 0)),
    "sqrt":   lambda x: np.sqrt(np.maximum(x, 0)),
    "abs":    np.abs,
    "square": np.square,
    "exp":    lambda x: np.exp(np.clip(x, -50, 50)),
}

MAX_EXPR_LEN  = 200
MAX_AST_NODES = 15


# ── Evaluator ─────────────────────────────────────────────────────────

class SafeExprEvaluator:
    """
    Validates and evaluates simple mathematical expressions over named numpy arrays.

    No eval(), exec(), or compile() — purely AST-walking.

    Allowed operators:  +  -  *  /  **  (unary -)
    Allowed functions:  log  log1p  sqrt  abs  square  exp
    """

    def validate(self, expr_str: str, available_names: set) -> None:
        """
        Validate the expression against the whitelist.
        Raises ValueError if any disallowed construct is found,
        or if any Name identifier is not in available_names or ALLOWED_FUNCS.
        """
        if len(expr_str) > MAX_EXPR_LEN:
            raise ValueError(
                f"Expression too long ({len(expr_str)} chars > {MAX_EXPR_LEN})"
            )

        try:
            tree = ast.parse(expr_str, mode="eval")
        except SyntaxError as e:
            raise ValueError(f"Syntax error in expression: {e}")

        nodes = list(ast.walk(tree))
        if len(nodes) > MAX_AST_NODES:
            raise ValueError(
                f"Expression too complex ({len(nodes)} AST nodes > {MAX_AST_NODES})"
            )

        for node in nodes:
            ntype = type(node)
            if ntype not in ALLOWED_NODES:
                raise ValueError(f"Disallowed AST node: {ntype.__name__}")
            if isinstance(node, ast.BinOp) and type(node.op) not in ALLOWED_OPS:
                raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
            if isinstance(node, ast.UnaryOp) and type(node.op) not in ALLOWED_OPS:
                raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name):
                    raise ValueError(
                        "Only simple function calls allowed (no attribute access)"
                    )
                if node.func.id not in ALLOWED_FUNCS:
                    raise ValueError(f"Disallowed function: {node.func.id!r}")
                if node.keywords:
                    raise ValueError("Keyword arguments not allowed in expressions")
            if isinstance(node, ast.Name):
                # Name must be either a known feature or an allowed function
                if node.id not in available_names and node.id not in ALLOWED_FUNCS:
                    raise ValueError(
                        f"Unknown identifier {node.id!r} — not in feature list"
                    )

    def evaluate(self, expr_str: str, name_to_array: dict) -> np.ndarray:
        """
        Evaluate the expression and return a float64 numpy array.
        name_to_array maps feature names → numpy arrays (all same length).
        """
        tree = ast.parse(expr_str, mode="eval")
        result = self._eval_node(tree.body, name_to_array)
        arr = np.array(result, dtype=np.float64)
        return arr

    # ── Internal walker ───────────────────────────────────────────────

    def _eval_node(self, node, name_to_array: dict):
        if isinstance(node, ast.Constant):
            return float(node.value)

        if isinstance(node, ast.Name):
            if node.id in name_to_array:
                return name_to_array[node.id].astype(np.float64)
            raise ValueError(f"Unknown name: {node.id!r}")

        if isinstance(node, ast.BinOp):
            left  = self._eval_node(node.left,  name_to_array)
            right = self._eval_node(node.right, name_to_array)
            op    = type(node.op)
            if op == ast.Add:  return left + right
            if op == ast.Sub:  return left - right
            if op == ast.Mult: return left * right
            if op == ast.Div:  return left / (right + 1e-9)   # guard div-by-zero
            if op == ast.Pow:
                return np.power(np.abs(left), np.clip(right, -10, 10))
            raise ValueError(f"Unsupported op: {op}")

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand, name_to_array)
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError(f"Unsupported unary op: {type(node.op)}")

        if isinstance(node, ast.Call):
            func_name = node.func.id
            func      = ALLOWED_FUNCS[func_name]
            args      = [self._eval_node(a, name_to_array) for a in node.args]
            return func(*args)

        raise ValueError(f"Unsupported AST node: {type(node).__name__}")


# ── Helpers ───────────────────────────────────────────────────────────

def _apply_derived_features(
    X_raw: np.ndarray,
    feature_names: list,
    derived_features: dict,
) -> tuple:
    """
    Append derived feature columns to X_raw.

    Parameters
    ----------
    X_raw          : shape (n_samples, n_base_features)
    feature_names  : list of n_base_features names (matching X_raw columns)
    derived_features : {expr_str: col_name} dict

    Returns
    -------
    (X_augmented, feats_augmented)
      X_augmented shape: (n_samples, n_base_features + n_derived)
      feats_augmented: list of extended feature names
    """
    if not derived_features:
        return X_raw, list(feature_names)

    evaluator   = SafeExprEvaluator()
    name_to_arr = {fn: X_raw[:, i] for i, fn in enumerate(feature_names)}

    new_cols  = []
    new_names = list(feature_names)

    for expr_str, col_name in derived_features.items():
        try:
            col = evaluator.evaluate(expr_str, name_to_arr)
            col = np.nan_to_num(col, nan=0.0, posinf=1e6, neginf=-1e6)
            new_cols.append(col.reshape(-1, 1))
            new_names.append(col_name)
            # Allow chained expressions (derived col usable in later expressions)
            name_to_arr[col_name] = col
        except Exception:
            pass  # silently skip invalid expressions

    if not new_cols:
        return X_raw, list(feature_names)

    X_aug = np.concatenate([X_raw] + new_cols, axis=1)
    return X_aug, new_names


def _extract_feature_deps(expr_str: str, available_names: set) -> list:
    """
    Return all Name identifiers in expr_str that appear in available_names.
    Used to record which base features a derived expression depends on.
    """
    try:
        tree = ast.parse(expr_str, mode="eval")
        deps = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in available_names:
                deps.add(node.id)
        return sorted(deps)
    except Exception:
        return []
