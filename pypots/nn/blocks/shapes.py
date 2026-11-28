"""Evaluate integer shape expressions without executing Python code."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import ast
import operator

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _integer(node, names, allow_modulo):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in names:
            raise ValueError(f"unknown name {node.id!r}")
        if type(names[node.id]) is not int:
            raise ValueError(f"name {node.id!r} must refer to an integer")
        return names[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_integer(node.operand, names, allow_modulo))
    if isinstance(node, ast.BinOp):
        operation = _BINARY.get(type(node.op))
        if allow_modulo and isinstance(node.op, ast.Mod):
            operation = operator.mod
        if operation is not None:
            return operation(_integer(node.left, names, allow_modulo), _integer(node.right, names, allow_modulo))
    raise ValueError(f"unsupported expression node {type(node).__name__}")


def evaluate(expression: str | int, names: dict[str, int], *, constraint: bool = False) -> int | bool:
    """Resolve an integer, or one comparison with modulo enabled in constraint mode."""
    if type(expression) is int and not constraint:
        return expression
    if not isinstance(expression, str):
        raise TypeError("expected an integer expression")
    try:
        node = ast.parse(expression.strip(), mode="eval").body
        if not constraint:
            return _integer(node, names, False)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            compare = _COMPARE[type(node.ops[0])]
            return compare(_integer(node.left, names, True), _integer(node.comparators[0], names, True))
        raise ValueError("expected a single integer comparison")
    except (SyntaxError, ZeroDivisionError, RecursionError) as error:
        raise ValueError(f"invalid expression {expression!r}: {error}") from error
