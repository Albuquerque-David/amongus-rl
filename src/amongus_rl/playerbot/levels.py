"""Difficulty levels of the PlayerBot. A level never gives the bot more information: it only changes how fast it reacts, how long it remembers and how carefully it decides."""

from __future__ import annotations

from dataclasses import dataclass

STEPS_PER_SECOND = 6   # one environment step = 1/6 s of game time


@dataclass(frozen=True)
class Level:
    """The parameters of one level (durations in environment steps)."""
    name: str
    reaction: int                 # it looks at its goals again every `reaction` steps
    memory: int | None            # how long it remembers what it saw (None = the whole match)
    company: bool                 # crewmate: with its tasks done it stays where other people are (otherwise it walks around alone)
    stalks: bool                  # impostor: goes after whoever is most likely to be alone (otherwise, after the nearest one)
    witnesses: str                # impostor, kills with company around: "sometimes" | "vent" (only with a vent to leave by) | "never"
    vents: bool                   # impostor: leaves by a vent after a kill
    sabotages: tuple[str, ...]    # impostor: the reasons it sabotages for ("hunt", "lure", "slow", "isolate"), see `impostor.SabotagePlan`
    self_report: tuple[str, ...]  # impostor: the reasons for which it may report its own kill ("arrival", "blame"), at most once per match
    vote: str                     # what it votes on: "accused" (whoever the chat accuses most) | "evidence" (what it saw, and the chat) | "alibis" (also alibis and contradictions)
    threshold: float              # suspicion from which it votes for someone instead of skipping
    listen: int                   # how long it reads the chat, once the voting opens, before it votes
    prowls: bool = False          # impostor: ready to kill and with nobody in sight, it goes through the rooms it has not been in for longest (otherwise it goes on with its fake tasks)
    lies: str = "opinion"         # impostor, blaming someone for a body it did not report: "opinion" ("X is suspicious") | "clue" ("I last saw the victim with X")
    risk: float = 0.7             # impostor with witnesses="sometimes": the chance that it kills with one crewmate looking on
    last_chance: bool = False     # crewmate: with three players left it votes for the most suspicious one instead of skipping, because one more kill ends the match


LEVELS: dict[str, Level] = {
    "easy": Level("easy", reaction=6, memory=20 * STEPS_PER_SECOND, company=False, stalks=False, witnesses="sometimes", vents=False, sabotages=("hunt",), self_report=(), vote="accused", threshold=1.0, listen=12),
    "normal": Level("normal", reaction=3, memory=60 * STEPS_PER_SECOND, company=True, stalks=True, witnesses="vent", vents=True, sabotages=("hunt", "lure", "slow"), self_report=("arrival",), vote="evidence",
                    threshold=3.0, listen=45),
    "hard": Level("hard", reaction=1, memory=None, company=True, stalks=True, witnesses="never", vents=True, sabotages=("hunt", "lure", "slow", "isolate"), self_report=("arrival", "blame"), vote="alibis",
                  threshold=3.0, listen=60, prowls=True, lies="clue", last_chance=True),
}


def get_level(level: Level | str) -> Level:
    """The `Level` named `level` (or `level` itself)."""
    if isinstance(level, Level):
        return level
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; the levels are {list(LEVELS)}")
    return LEVELS[level]
