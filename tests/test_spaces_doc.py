"""The generated spaces document must be up to date, and what the fake mod emits must be documented in `protocol.py`."""

import pathlib

from amongus_rl import protocol
from amongus_rl.fake_mod import ToyGame
from amongus_rl.spec_doc import render

DOC = pathlib.Path(__file__).resolve().parents[1] / "docs" / "content" / "reference" / "spaces.md"


def test_spaces_doc_is_up_to_date():
    assert DOC.read_text() == render(), "docs/content/reference/spaces.md is out of date: run `uv run python scripts/gen_spaces_doc.py`"


def test_fake_mod_state_fields_are_documented():
    game = ToyGame(n_players=4)
    state = game.state()
    assert set(state) - {"type"} <= set(protocol.STATE_FIELDS), set(state) - set(protocol.STATE_FIELDS)
    for p in state["players"]:
        assert set(p) <= set(protocol.PLAYER_FIELDS), set(p) - set(protocol.PLAYER_FIELDS)
