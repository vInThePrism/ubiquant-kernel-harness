"""Source-analysis toolkit shared by verifier rules. Rules import only this module, `re`
and a few pure stdlib modules (the gate enforces it), so agents extend analysis here.

Everything works on `code`: the lowered source with comments blanked out (string literals and
line breaks kept, so asm text stays visible and offsets map back to source lines).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re


@dataclass
class Context:
    source: str                 # lowered translation unit (generated @parameters included)
    lang: str                   # "cuda" | "cute"
    plan: dict | None = None    # parsed @schedule, if any
    code: str = ""
    body_start: int = 0         # offset just after "@end-schedule" (0 when absent)

    def __post_init__(self):
        self.code = strip_comments(self.source) if self.lang == "cuda" else self.source
        m = re.search(r"(?m)^\s*(//|#) @end-schedule\s*$", self.source)
        self.body_start = m.end() if m else 0


@dataclass
class Block:
    header: str                 # e.g. the if-condition text
    start: int                  # offset of the keyword
    open: int                   # offset of "{" (or first char of a braceless statement)
    close: int                  # offset of matching "}" (or the terminating ";")
    kind: str = "if"
    else_blocks: list = field(default_factory=list)

    def body(self, code):
        return code[self.open + 1:self.close]


def strip_comments(src: str) -> str:
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1])
            i = j + 1
        elif src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", src[i:j]))
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def line_of(code: str, pos: int) -> int:
    return code.count("\n", 0, pos) + 1


def _skip_string(code, i):
    q = code[i]
    i += 1
    while i < len(code) and code[i] != q:
        i += 2 if code[i] == "\\" else 1
    return i


def match(code: str, pos: int) -> int:
    """Offset of the bracket matching code[pos] in ( [ { ; -1 if unbalanced."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    opener, closer, depth, i = code[pos], pairs[code[pos]], 0, pos
    while i < len(code):
        ch = code[i]
        if ch in "\"'":
            i = _skip_string(code, i)
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _statement(code, i):
    """Span of the statement starting at i: a braced block or up to the next top-level ';'."""
    while i < len(code) and code[i].isspace():
        i += 1
    if i < len(code) and code[i] == "{":
        return i, match(code, i)
    j = i
    while j < len(code) and code[j] != ";":
        if code[j] in "([{":
            j = match(code, j)
            if j < 0:
                return i, len(code)
        elif code[j] in "\"'":
            j = _skip_string(code, j)
        j += 1
    return i - 1, j


def if_blocks(code: str, condition: str | None = None, start: int = 0):
    """Every `if (...)` whose condition matches `condition` (regex), with its else-chain."""
    for m in re.finditer(r"\bif\s*\(", code[start:]):
        p = start + m.end() - 1
        q = match(code, p)
        if q < 0:
            continue
        cond = code[p + 1:q]
        if condition and not re.search(condition, cond):
            continue
        open_, close = _statement(code, q + 1)
        blk = Block(cond, start + m.start(), open_, close)
        rest = code[close + 1:]
        e = re.match(r"\s*else\b(?!\s*if\b)", rest)
        if e:
            o, c = _statement(code, close + 1 + e.end())
            blk.else_blocks.append(Block("else", close + 1, o, c, kind="else"))
        yield blk


def loops(code: str, start: int = 0):
    for m in re.finditer(r"\b(for|while)\s*\(", code[start:]):
        p = start + m.end() - 1
        q = match(code, p)
        if q < 0:
            continue
        open_, close = _statement(code, q + 1)
        yield Block(code[p + 1:q], start + m.start(), open_, close, kind="loop")


def enclosing_open(code: str, pos: int) -> int:
    """Offset of the innermost unmatched '{' before pos (-1 at file scope)."""
    depth, i = 0, pos - 1
    while i >= 0:
        ch = code[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            if depth == 0:
                return i
            depth -= 1
        i -= 1
    return -1


def scope_header(code: str, open_pos: int) -> str:
    """Text between the previous statement boundary and '{' (e.g. 'for (...)', 'if (...)', a signature)."""
    j = open_pos - 1
    depth = 0
    while j >= 0:
        ch = code[j]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
        elif depth == 0 and ch in ";{}":
            break
        j -= 1
    return code[j + 1:open_pos].strip()


def preceding_in_iteration(code: str, pos: int) -> str:
    """Code from the start of the innermost enclosing loop body (or function body) up to pos.
    Intervening if-blocks are included, so a sync earlier in the same iteration counts."""
    o = enclosing_open(code, pos)
    while o >= 0:
        header = scope_header(code, o)
        if re.match(r"(for|while|do)\b", header) or re.search(r"\)\s*(const\s*)?$", header) and not re.match(r"(if|else|switch)\b", header):
            break
        outer = enclosing_open(code, o)
        if outer < 0:
            break
        o = outer
    return code[max(o, 0):pos]


def pipeline_aliases(code: str) -> list[str]:
    """Names that refer to generated pipeline structs: KH_PIPE_x and `using P = KH_PIPE_x;` aliases."""
    names = set(re.findall(r"\bKH_PIPE_\w+", code))
    names |= set(re.findall(r"\busing\s+(\w+)\s*=\s*KH_PIPE_\w+\s*;", code))
    return sorted(names)
