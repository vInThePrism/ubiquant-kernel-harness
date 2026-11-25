"""把题目页 HTML 转成带 LaTeX 的干净文本：spec/problem.md 是 innerText，KaTeX 公式会被拆成一堆单字符行，
agent 很难读对。这里把每个 KaTeX 公式换回它的 LaTeX 源码（页面里 <annotation encoding="application/x-tex">）。

python -m harness.spec_text problems/<slug>/spec/page.html  → 写 spec/problem_latex.md
"""
from __future__ import annotations

import html
import sys
from html.parser import HTMLParser
from pathlib import Path

BLOCK = {"p", "div", "li", "h1", "h2", "h3", "h4", "tr", "br", "pre", "section", "ul", "ol", "table"}
SKIP = {"script", "style", "svg", "noscript"}


class _P(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.stack, self.katex_depth, self.tex, self.in_tex, self.skip, self.in_main = [], [], 0, "", False, 0, 0
        self.display = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class") or ""
        if tag == "main":
            self.in_main += 1
        if tag in SKIP:
            self.skip += 1
        if self.katex_depth:
            self.katex_depth += 1
            if tag == "annotation" and a.get("encoding") == "application/x-tex":
                self.in_tex = True
            return
        if tag == "span" and ("katex" in cls.split() or "katex-display" in cls.split()):
            self.katex_depth, self.tex, self.display = 1, "", "katex-display" in cls.split()
            return
        if tag in BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP:
            self.skip = max(0, self.skip - 1)
        if tag == "main":
            self.in_main = max(0, self.in_main - 1)
        if self.katex_depth:
            if tag == "annotation":
                self.in_tex = False
            self.katex_depth -= 1
            if self.katex_depth == 0 and self.tex.strip():
                t = self.tex.strip()
                self.out.append(f"\n$$ {t} $$\n" if self.display else f" ${t}$ ")
            return
        if tag in BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if self.katex_depth:
            if self.in_tex:
                self.tex += data
            return
        if not self.skip and self.in_main:
            self.out.append(data)


def convert(page_html: str) -> str:
    p = _P()
    p.feed(page_html)
    text = html.unescape("".join(p.out))
    lines = [" ".join(l.split()) for l in text.splitlines()]
    out, blank = [], 0
    for l in lines:
        blank = blank + 1 if not l else 0
        if blank <= 1:
            out.append(l)
    return "\n".join(out).strip() + "\n"


def write_for(spec_dir: Path) -> Path | None:
    page = spec_dir / "page.html"
    if not page.is_file():
        return None
    out = spec_dir / "problem_latex.md"
    out.write_text(convert(page.read_text(errors="ignore")), encoding="utf-8")
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(write_for(Path(arg).parent if arg.endswith(".html") else Path(arg)))
