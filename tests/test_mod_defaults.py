"""Locks the mod defaults: lab shortcuts (which change game rules) must come OFF.

Reads the mod source code (no game needed). If this test fails, a lab shortcut became a default:
fix the default or, if the change is intentional, update this test and the documentation's "Rules and lab shortcuts" page together.
"""

import re
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1] / "mod" / "AmongUsRL" / "Plugin.cs"

# option name -> default value that does NOT change game rules
RULE_PRESERVING = {
    "MinPlayers": "0",
    "DisableGameEnd": "false",
    "SkipCountdown": "false",
    "TimeScale": "1f",
    "UncapFrameRate": "false",
    "IgnoreBanOnLocalServer": "true",   # not a rule: keeps abandoned local lab matches from adding ban points, which also count online
    "MuteAudio": "false",       # the game's audio is on unless asked
    "ExactFastSteps": "true",   # exact steps at any speed: no rule changes, only how the speed is produced
    "AutoVote": "false",        # random votes nobody chose: a lab aid
    "AutoCloseMinigames": "false",  # closing an interface the agent did not close: a lab aid
    "AutoProceed": "true",      # stands in for the room host's click (no rule change); without it a meeting stalls
}


def _defaults() -> dict[str, str]:
    src = PLUGIN.read_text(encoding="utf-8")
    return {m.group(1): m.group(2).strip() for m in re.finditer(r'Config\.Bind\("[^"]+",\s*"(\w+)",\s*([^,]+),', src)}


def test_lab_shortcuts_are_off_by_default():
    defaults = _defaults()
    for name, expected in RULE_PRESERVING.items():
        assert name in defaults, f"option {name} not found in the mod"
        assert defaults[name] == expected, f"{name} should default to {expected!r}, has {defaults[name]!r}"

