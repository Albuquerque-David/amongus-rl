"""Display names for the players. The environment gives every player a readable name in the game (above the character and in the chat) instead of the game's `Bot1`, `Bot2`...,
and the bots use these names when they talk, so what a bot writes matches what the screen shows. Changing the name goes through the game's own `RpcSetName`; it does not touch the account
or the saved settings. A side effect worth having: screenshots and recordings no longer show the real in-game name of the person running the environment.

`parallel_env(..., player_names="generic")` (the default) uses a preset; `player_names=["Ripley", "Dallas", ...]` uses your own (one per player, at most 10 characters, all different);
`player_names=None` leaves the names the game gave. Presets are in `NAME_PRESETS`: add your own there or pass the list.
"""

from __future__ import annotations

from typing import Sequence

MAX_LENGTH = 10   # the game's limit for a player name

NAME_PRESETS: dict[str, tuple[str, ...]] = {
    "generic": ("Ada", "Ben", "Cleo", "Dan", "Eli", "Faye", "Gus", "Hana", "Ivo", "Jade", "Kai", "Lena", "Milo", "Nora", "Otis"),
    "colors": ("Red", "Blue", "Green", "Pink", "Orange", "Yellow", "Black", "White", "Purple", "Brown", "Cyan", "Lime"),
    "nostromo": ("Ripley", "Dallas", "Kane", "Ash", "Lambert", "Parker", "Brett", "Jones"),   # a nod to the crew of a ship where somebody is not who they seem
}


def resolve_names(spec: "str | Sequence[str] | None", n: int) -> list[str] | None:
    """The `n` names for a `player_names` setting: a preset name, a list, or None (leave the game's names). Raises ValueError for a bad setting."""
    if spec is None:
        return None
    if isinstance(spec, str):
        if spec not in NAME_PRESETS:
            raise ValueError(f"unknown name preset {spec!r}; valid: {sorted(NAME_PRESETS)} (or pass a list of names)")
        names = list(NAME_PRESETS[spec])
        for extra in NAME_PRESETS["generic"]:            # a short preset is completed with generic names
            if len(names) >= n:
                break
            if extra not in names:
                names.append(extra)
    else:
        names = [str(x) for x in spec]
    if len(names) < n:
        raise ValueError(f"player_names has {len(names)} names for {n} players")
    names = names[:n]
    for x in names:
        if not x.strip() or len(x) > MAX_LENGTH:
            raise ValueError(f"player name {x!r} must have 1 to {MAX_LENGTH} characters")
    if len({x.lower() for x in names}) != n:
        raise ValueError("player names must all be different")
    return names
