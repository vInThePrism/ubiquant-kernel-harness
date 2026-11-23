"""Exact scalar equivalence for straight-line uint32 maps. Arithmetic is modulo 2**32."""
import ast
from collections import Counter
from pathlib import Path
import re

MASK = 2**32 - 1


def expression(text):
    def visit(node):
        if isinstance(node, ast.Name) and node.id in ("x", "y"):
            return {(node.id,): 1}, node.id
        if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= MASK:
            return {(): node.value}, f"{node.value}u"
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            raise ValueError("map IR supports x, y, uint32 literals, +, - and *")
        a, ac = visit(node.left)
        b, bc = visit(node.right)
        coeff = Counter(a)
        if isinstance(node.op, ast.Mult):
            op = "*"
            coeff.clear()
            for u, m in a.items():
                for v, n in b.items():
                    coeff[tuple(sorted(u + v))] += m * n
        else:
            op = "+" if isinstance(node.op, ast.Add) else "-"
            for term, n in b.items():
                coeff[term] += n if op == "+" else -n
        return {k: v & MASK for k, v in coeff.items() if v & MASK}, f"({ac} {op} {bc})"
    if len(text) > 180:
        raise ValueError("map expression too long")
    return visit(ast.parse(text, mode="eval").body)


def verify(source, reference):
    match = re.search(r"(?m)^// @uint32-map (.+)$", source)
    if not match:
        raise ValueError("missing uint32 map")
    poly, code = expression(match[1])
    if poly != expression(reference)[0]:
        raise ValueError("symbolic polynomial mismatch")
    pattern = r"(?m)^(\s*return )[^;\n]+(; // @uint32-result)$"
    lowered, count = re.subn(pattern, lambda m: m[1] + code + m[2], source)
    if count != 1:
        raise ValueError("expected exactly one scalar result site")
    return lowered
