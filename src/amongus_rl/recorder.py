"""Match recording in JSON Lines (one file per match) and reading for replay.

Format:
    line 1:   {"kind": "header", "format": 1, "seed": ..., "config": {...}, "mod": {...}}
    line 2:   {"kind": "reset", "state": State}
    line N:   {"kind": "step", "actions": {...}, "state": State}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

FORMAT_VERSION = 1


class MatchRecorder:
    """Writes one `match_<n>_seed<seed>.jsonl` file per match into `directory` (the format is in this module's docstring)."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._count = 0
        self._fh = None

    def start(self, seed: int, config: dict[str, Any], mod_info: dict[str, Any], state: dict[str, Any]) -> Path:
        """Closes the previous match's file (if any), opens a new one with the header and the reset state, and returns its path."""
        self.finish()
        self._count += 1
        path = self.directory / f"match_{self._count:05d}_seed{seed}.jsonl"
        self._fh = path.open("w", encoding="utf-8")
        self._write({"kind": "header", "format": FORMAT_VERSION, "seed": seed, "config": config, "mod": mod_info})
        self._write({"kind": "reset", "state": state})
        return path

    def step(self, actions: dict[str, dict[str, int]], state: dict[str, Any]) -> None:
        """Appends one step (the wire actions and the resulting state); does nothing outside a match."""
        if self._fh is not None:
            self._write({"kind": "step", "actions": actions, "state": state})

    def finish(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def _write(self, record: dict[str, Any]) -> None:
        assert self._fh is not None
        self._fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._fh.flush()


def read_match(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Returns (header, states in order: reset + each step)."""
    header: dict[str, Any] = {}
    states: list[dict[str, Any]] = []
    for record in iter_records(path):
        if record["kind"] == "header":
            header = record
        else:
            states.append(record["state"])
    return header, states


def iter_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Every record of a match file, in order (blank lines are skipped)."""
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)
