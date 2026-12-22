"""Copies the example scripts into the documentation pages that show them, so a page always shows the current code.

A page marks the place with a comment line followed by a code block; the code block is replaced with the file:

    <!-- example-code: examples/cleanrl_ppo.py -->
    ```python
    ...
    ```

Usage: uv run python scripts/sync_example_code.py [--check]
  --check  writes nothing; exits with an error if a page is out of date (what the test checks)
"""

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGES = ROOT / "docs" / "content"
BLOCK = re.compile(r"(<!-- example-code: (?P<path>[\w./-]+) -->\n)```python\n(?:.*?\n)?```\n", re.S)


def render(text: str) -> str:
    """The page with every marked code block replaced by the current file."""
    def code(m: re.Match) -> str:
        src = (ROOT / m["path"]).read_text().rstrip("\n")
        if "```" in src:
            raise ValueError(f"{m['path']} contains ``` and cannot go in a code block")
        return f"{m[1]}```python\n{src}\n```\n"
    return BLOCK.sub(code, text)


def pages() -> list[pathlib.Path]:
    return sorted(p for p in PAGES.rglob("*.md") if "<!-- example-code:" in p.read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    stale = []
    for page in pages():
        text = page.read_text()
        new = render(text)
        if new != text:
            stale.append(page.relative_to(ROOT))
            if not args.check:
                page.write_text(new)
                print("updated", page.relative_to(ROOT))
    if args.check and stale:
        sys.exit(f"out of date: {', '.join(map(str, stale))}: run `uv run python scripts/sync_example_code.py`")
    if not stale:
        print("the example code in the documentation is up to date")


if __name__ == "__main__":
    main()
