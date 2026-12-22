"""The documentation pages that show an example script must show its current code."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sync_example_code", ROOT / "scripts" / "sync_example_code.py")
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)


def test_the_example_code_in_the_documentation_is_up_to_date():
    pages = sync.pages()
    assert pages, "no page shows example code"
    stale = [str(p.relative_to(ROOT)) for p in pages if sync.render(p.read_text()) != p.read_text()]
    assert not stale, f"out of date: {stale}: run `uv run python scripts/sync_example_code.py`"
