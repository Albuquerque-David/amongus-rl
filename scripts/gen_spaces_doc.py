"""Rewrites `docs/content/reference/spaces.md` (a page of the documentation site), the reference (generated from the code) of the observation, the full state and the action space.

Usage: uv run python scripts/gen_spaces_doc.py [--check]
  --check  writes nothing; exits with an error if the file is out of date (what the test checks)
"""

import argparse
import pathlib
import sys

from amongus_rl.spec_doc import render

DOC = pathlib.Path(__file__).resolve().parents[1] / "docs" / "content" / "reference" / "spaces.md"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = render()
    if args.check:
        if not DOC.exists() or DOC.read_text() != text:
            sys.exit("docs/content/reference/spaces.md is out of date: run `uv run python scripts/gen_spaces_doc.py`")
        print("docs/content/reference/spaces.md is up to date")
        return
    DOC.write_text(text)
    print(f"wrote {DOC.relative_to(DOC.parents[3])} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
