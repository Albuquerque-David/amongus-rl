"""Match director: takes the game from the main menu to a running match, using only Python commands.

Flow: menu --host_local--> lobby --add_dummies--> full lobby --start--> playing.
The mod answers the operations right away; the director polls the state (`status`) until the expected phase.
"""

from __future__ import annotations

import time
from typing import Any

from .client import ModClient


class DirectorError(RuntimeError):
    """The game did not reach the expected phase or state in time (the message says what was awaited)."""


class StartError(DirectorError):
    """Failed to start the match (room/lobby/start); worth trying again."""


class MatchDirector:
    """Drives the real game (through the mod's `admin` operations) from wherever it is to a running match; used by `parallel_env(auto_start=True)`."""

    def __init__(self, client: ModClient, poll: float = 0.05, settle: float = 3.0, intro_speed: float | None = None, skip_countdown: bool = False):
        self.client = client
        self.poll = poll
        # Game speed to run the match's introduction animation at (the training speed). Creating and starting the room has to be at normal speed (it drops the local connection
        # otherwise), but once the match has started the intro is only an animation: at 8x it takes ~1 s instead of ~9 s. None = leave it at normal speed.
        self.intro_speed = intro_speed
        # Pause (s) between the stages (room ready, fakes created) so the game can finish loading/animating. 0 turns it off.
        self.settle = settle
        # LAB SHORTCUT (opt-in): the lobby's "game starts in 5..." countdown (no gameplay in it) is cut to half a second.
        self.skip_countdown = skip_countdown

    def status(self) -> dict[str, Any]:
        """The game's current state (the `status` operation)."""
        return self.client.admin("status")

    def wait(self, condition, what: str, timeout: float = 60.0) -> dict[str, Any]:
        """Polls the state until `condition(state)` is true; fails with a clear message on timeout."""
        self._release()
        deadline = time.monotonic() + timeout
        state = self.status()
        while not condition(state):
            if time.monotonic() > deadline:
                raise DirectorError(
                    f"timed out waiting for {what} (last phase={state['phase']!r}, players={len(state['players'])})"
                )
            time.sleep(self.poll)
            state = self.status()
        return state

    def _release(self) -> None:
        """Waiting for the game to do something means the game has to RUN: the mod keeps it frozen between steps (no matter how long Python takes), so the wait asks for it."""
        try:
            self.client.admin("release")
        except Exception:  # noqa: BLE001 - an older mod has no such operation (it releases the game on its own after 1 s)
            pass

    def wait_phase(self, phases: set[str] | str, timeout: float = 60.0) -> dict[str, Any]:
        """Waits until the game is in one of `phases`; returns that state."""
        phases = {phases} if isinstance(phases, str) else set(phases)
        return self.wait(lambda s: s["phase"] in phases, f"phase {sorted(phases)}", timeout)

    def ensure_match(self, num_players: int, roles: dict[str, str] | None = None, timeout: float = 90.0,
                     map_id: int | str | None = None, attempts: int = 2) -> dict[str, Any]:
        """Ensures a running match with `num_players` players (1 local + fakes). Idempotent.

        Starting in the real game fails now and then (the room does not load, the lobby ends up with no players): on a failure it leaves the room and tries again."""
        for attempt in range(attempts):
            try:
                return self._ensure_match_once(num_players, roles, timeout, map_id)
            except StartError:  # only a failure to START is retried; a match with a different size than requested is still an error
                if attempt == attempts - 1:
                    raise
                self.leave(timeout)
        raise AssertionError("unreachable")

    def _ensure_match_once(self, num_players: int, roles: dict[str, str] | None, timeout: float, map_id: int | str | None) -> dict[str, Any]:
        state = self.status()
        if state.get("network_mode") == "FreePlay" and state["phase"] in ("playing", "meeting"):
            state = self.leave(timeout)  # Practice/Freeplay is not our mode (no lobby, fixed map): leave and create a Local room
        if state["phase"] == "ended":  # end-of-match screen: "play again" (keeps the room); if it fails, recreate through the menu
            state = self._restart_from_end(timeout)
        if state["phase"] in ("playing", "meeting"):
            return self._finish(state, num_players, roles)
        try:
            if state["phase"] == "menu":
                self._wait_loading_gone(timeout)
                self.client.admin("host_local")
                state = self.wait_phase("lobby", timeout)
            if state["phase"] == "lobby":
                # The phase becomes "lobby" before the local player's character exists; fake players can only be created after that.
                state = self.wait(lambda s: s["phase"] == "lobby" and any(p.get("local") for p in s["players"]),
                                  "the local player to show up in the lobby", timeout)
                time.sleep(self.settle)  # let the room finish loading before touching it
                state = self._fill_lobby(state, num_players, timeout)
                self.client.admin("tidy_lobby")  # the game puts existing players at the lobby entry points and some end up inside furniture: take them out
                time.sleep(self.settle)  # let the fakes "settle" before starting
                if map_id is not None:  # choice of the room's map (host option, in the lobby)
                    self.client.admin("set_map", map=map_id)
                if self.skip_countdown:
                    self._send_config(skip_countdown=True)  # fake/old mod: the countdown just runs
                self.client.admin("start")
                state = self.wait_phase({"playing"}, timeout)
                state = self._wait_intro_over(timeout)
        except StartError:
            raise
        except DirectorError as exc:
            raise StartError(str(exc)) from exc
        return self._finish(state, num_players, roles)

    def _wait_loading_gone(self, timeout: float) -> None:
        """The game's "Loading" screen has a solid collider that PUSHES players out of the map (they spawn on its edges and never enter the room): only create the room after it is gone."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                if not self.client.admin("ui_dump").get("loading_overlay"):
                    return
            except Exception:  # noqa: BLE001 - the fake mod and old mods do not have the operation
                return
            time.sleep(1.0)
        raise DirectorError("the game's Loading screen did not go away in time")

    def _fill_lobby(self, state: dict[str, Any], num_players: int, timeout: float, attempts: int = 4) -> dict[str, Any]:
        """Asks for the missing fake players, with a few attempts (the mod ignores the request if the lobby is not ready yet)."""
        per_try = max(timeout / attempts, 1.0)
        for _ in range(attempts):
            missing = num_players - len(state["players"])
            if missing <= 0:
                return state
            self.client.admin("add_dummies", n=missing)
            try:
                return self.wait(lambda s: len(s["players"]) >= num_players, f"{num_players} players in the lobby", per_try)
            except DirectorError:
                state = self.status()
        raise DirectorError(f"could not create the fake players (lobby with {len(state['players'])} of {num_players})")

    def _wait_intro_over(self, timeout: float) -> dict[str, Any]:
        """Waits for the match introduction (role animation) to end: the local player can move again."""
        if self.intro_speed and self.intro_speed > 1.0:
            self._send_config(time_scale=float(self.intro_speed), uncap_frame_rate=True)  # fake/old mod: the intro just takes its normal time
        return self.wait(
            lambda s: s["phase"] == "playing" and all(p.get("can_move", True) for p in s["players"] if p.get("local")),
            "the end of the introduction (local player able to move)",
            timeout,
        )

    def _finish(self, state: dict[str, Any], num_players: int, roles: dict[str, str] | None) -> dict[str, Any]:
        """Checks the running match suits the environment (a Local room with `num_players` players) and forces the roles if asked."""
        if state.get("network_mode") == "FreePlay":
            raise DirectorError("the open match is Practice (FreePlay), not a Local room: it does not suit the environment")
        if len(state["players"]) != num_players:
            raise DirectorError(f"the match has {len(state['players'])} players, expected {num_players}")
        if roles:
            state = self._force_roles(state, roles)
        return state

    def _force_roles(self, state: dict[str, Any], roles: dict[str, str], attempts: int = 4) -> dict[str, Any]:
        """Forces roles (lab shortcut) and waits for the game to apply them: the RPC can be slow or ignored right after the start."""

        def applied(s: dict[str, Any]) -> bool:
            have = {p["id"]: p.get("role_type") for p in s["players"]}
            return all(have.get(pid) == role for pid, role in roles.items())

        for _ in range(attempts):
            state = self.client.admin("set_roles", roles=roles)
            try:
                return self.wait(applied, f"roles {roles} to be applied", 5.0)
            except DirectorError:
                state = self.status()
        raise DirectorError(f"the game did not apply the roles {roles} (current roles: { {p['id']: p.get('role_type') for p in state['players']} })")

    def _restart_from_end(self, timeout: float) -> dict[str, Any]:
        """On the end-of-match screen: clicks "play again" and waits for the lobby; plan B: leave the room and wait for the menu."""
        self._normal_speed()  # at 5x-10x the "play again" click fails and the game falls to the slow plan B (measured: 45 s of waiting + leaving the room); in the lobby the speed returns to normal
        self.client.admin("play_again")
        try:
            return self.wait_phase("lobby", min(timeout, 45.0))
        except DirectorError:
            return self.leave(timeout)

    def fresh(self, timeout: float = 60.0) -> dict[str, Any]:
        """Prepares a clean restart: end screen -> play again; running match -> leave the room; lobby/menu: nothing to do.

        (Measured: ending a running match with the game's own end call and using "play again" is slower than leaving and creating the room again, 12.3 s against 11.4 s: the lobby takes
        longer to come back; what costs time is the match loading after `start`, the same either way. So a running match is simply left.)"""
        state = self.status()
        if state["phase"] == "ended":
            return self._restart_from_end(timeout)
        if state["phase"] in ("playing", "meeting"):
            return self.leave(timeout)
        return state

    def tasks_report(self) -> dict[str, Any]:
        """Inventory of the players' tasks and the map's consoles (read-only)."""
        return self.client.admin("tasks_report")

    def _normal_speed(self) -> None:
        """Returns the game to normal speed before changing room: creating/starting a room at 10x drops the local connection (the game returns to the menu)."""
        self._send_config(time_scale=1.0, uncap_frame_rate=False)

    def _send_config(self, **config: Any) -> None:
        """Sends run-time settings (speed, countdown...) as a `reset` request whose config holds only these keys. Best effort: a mod that refuses them (the fake one, an older one)
        is simply left as it is."""
        try:
            self.client.request({"type": "reset", "seed": 0, "config": config})
        except Exception:  # noqa: BLE001 - fake/old mod
            pass

    def leave(self, timeout: float = 30.0) -> dict[str, Any]:
        """Leaves the room and returns to the main menu."""
        self._normal_speed()
        self.client.admin("exit_to_menu")
        state = self.wait_phase("menu", timeout)
        time.sleep(self.settle)  # the menu scene was still loading when the phase already said "menu"
        return state
