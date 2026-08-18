"""Reflow an over-long implicitly concatenated string literal by moving a word to the next piece.

The naive fix for a long line of prose is to wrap it, and inside a string literal that produces
a
syntax error. The naive fix for a long *string* is to move a word into the next literal of the
concatenation, and that is only safe if the concatenated text comes out identical.

So this tool does exactly that move and then proves it did no harm: it re-parses the file, walks
every
string constant in order, strips all whitespace from the concatenation, and compares it to the
same
digest taken before the edit. If the text changed by so much as a letter, the file is restored.
An
earlier project in this series shipped a formatter without that check and it silently corrupted
three
source files, so the check is the point of the tool rather than a nicety.

    python tools/reflow_strings.py --width 100 src/skewsentinel/findings.py
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

LITERAL = re.compile(r'^(?P<indent>\s*)(?P<quote>")(?P<body>.*)(?P=quote)(?P<tail>,?)$')


def text_digest(source: str) -> str:
    """Every string constant in the module, in order, with all whitespace removed."""
    tree = ast.parse(source)
    pieces = [node.value for node in ast.walk(tree)
              if isinstance(node, ast.Constant) and isinstance(node.value, str)]
    return re.sub(r"\s+", "", "".join(pieces))


def reflow(source: str, width: int) -> tuple[str, int]:
    lines = source.split("\n")
    moved = 0
    for index in range(len(lines) - 1):
        if len(lines[index]) <= width:
            continue
        here = LITERAL.match(lines[index])
        following = LITERAL.match(lines[index + 1])
        if not here or not following or here.group("tail"):
            continue
        words = here.group("body").rstrip().split(" ")
        if len(words) < 2:
            continue
        carried = words.pop()
        lines[index] = f'{here.group("indent")}"{" ".join(words)} "'
        lines[index + 1] = (f'{following.group("indent")}"{carried} {following.group("body")}"'
                            f'{following.group("tail")}')
        moved += 1
    return "\n".join(lines), moved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--width", type=int, default=100)
    parser.add_argument("--passes", type=int, default=6)
    args = parser.parse_args(argv)

    for name in args.paths:
        path = Path(name)
        original = path.read_text()
        try:
            before = text_digest(original)
        except SyntaxError as exc:
            print(f"skip {name}: it does not parse to begin with ({exc.msg})")
            continue
        current, total = original, 0
        for _ in range(args.passes):
            current, moved = reflow(current, args.width)
            total += moved
            if not moved:
                break
        if current == original:
            continue
        try:
            after = text_digest(current)
        except SyntaxError as exc:
            print(f"REVERTED {name}: the result does not parse ({exc.msg})")
            continue
        if after != before:
            print(f"REVERTED {name}: the concatenated text changed")
            continue
        path.write_text(current)
        print(f"{name}: moved {total} word(s), text unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
