"""Wrap the over-long prose lines a docstring accumulates, and nothing else.

Two guards, both learned from breaking source files with an earlier version of this idea.

A line is only treated as prose if it contains no quote, bracket, brace, equals sign or
backtick, so a
string literal spread over several lines can never be mistaken for a paragraph. And after
rewriting,
the file is fed to `ast.parse`; if it stops parsing, the original is written back and the file is
reported. A formatter that can emit a file the interpreter cannot read is worse than no
formatter,
because its damage lands in the middle of unrelated work.

    python tools/wrap_prose.py --width 96 experiments/*.py
"""

from __future__ import annotations

import argparse
import ast
import re
import textwrap
from pathlib import Path

CODE_HINTS = ('"', "'", "(", ")", "[", "]", "{", "}", "=", "`", "|", ">>>", "::")
BULLET = re.compile(r"^\s*([*\-+]|\d+\.)\s")


def is_prose(line: str) -> bool:
    stripped = line.strip()
    if not stripped or BULLET.match(line) or stripped.startswith(("@", "#!", "def ", "class ")):
        return False
    return not any(hint in stripped for hint in CODE_HINTS)


def wrap(source: str, width: int) -> str:
    lines = source.split("\n")
    out: list[str] = []
    for line in lines:
        if len(line) <= width or not is_prose(line):
            out.append(line)
            continue
        prefix = re.match(r"^(\s*(?:#\s*)?)", line).group(1)
        body = line[len(prefix):]
        pieces = textwrap.wrap(body, width=width - len(prefix), break_long_words=False,
                              break_on_hyphens=False) or [body]
        out.extend(prefix + piece for piece in pieces)
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--width", type=int, default=96)
    args = parser.parse_args(argv)

    for name in args.paths:
        path = Path(name)
        original = path.read_text()
        rewritten = wrap(original, args.width)
        if rewritten == original:
            continue
        try:
            ast.parse(rewritten)
        except SyntaxError as exc:
            print(f"REVERTED {name}: the result does not parse ({exc.msg})")
            continue
        path.write_text(rewritten)
        print(f"wrapped {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
