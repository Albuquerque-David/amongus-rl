"""The mod's pause policy, read from its source (no game needed). The behaviour itself is checked against the real game separately.

Strict mode (the default): after a step the game stays frozen until the next step, however long Python takes. Only the operations in `ReleasingOps` and the explicit `release`
let game time pass between steps. `PauseBetweenSteps = false` (the environment's `realtime=True`) is the opt-in mode where the game never waits.
If one of these tests fails, the environment may stop being a strict step-by-step environment: restore it or update this test together with the documentation ("Time").
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "mod" / "AmongUsRL" / "Plugin.cs").read_text(encoding="utf-8")

QUERIES = {"status", "tasks_report", "map_geometry", "frame", "get_options", "map_consoles", "bodies_dump", "role_dump", "sabotage_log", "ui_dump", "trace_log", "in_wall",
           "screenshot", "assist_config", "demo_label"}


def releasing_ops() -> set[str]:
    body = re.search(r"ReleasingOps\s*=\s*new\(\)\s*\{(.*?)\};", SRC, re.S)
    assert body, "ReleasingOps not found"
    return set(re.findall(r'"([a-z_]+)"', body.group(1)))


def test_strict_pause_is_the_default():
    assert re.search(r'Config\.Bind\("Environment",\s*"PauseBetweenSteps",\s*true', SRC), "the game must wait for the agent by default"


def test_there_is_no_timeout_that_lets_the_game_run_on_its_own_after_a_step():
    assert not re.search(r"unscaledTime\s*-\s*_heldSince\s*>", SRC), "a timeout lets the game run while a slow learner thinks (it used to be 1 s)"
    assert "_holdUntilFirstStep" not in SRC
    assert "if (_held && Server.ClientGone)" in SRC, "the game is only released when Python leaves"


def test_queries_never_release_the_game_but_the_room_and_world_operations_do():
    ops = releasing_ops()
    assert not (ops & QUERIES), f"queries must not release the game: {sorted(ops & QUERIES)}"
    for needed in ("release", "host_local", "play_again", "start", "exit_to_menu", "add_dummies", "set_roles"):
        assert needed in ops, f"the director needs `{needed}` to let the game run"
    assert 'if (op != null && ReleasingOps.Contains(op)) Ticker.Release();' in SRC


def test_reset_freezes_the_game_only_for_a_real_episode_reset():
    assert re.search(r'episodeReset\s*=.*"num_players"', SRC), "a reset that only adjusts the speed (the director's) must not freeze the game"
    assert "if (Rt.Pause && episodeReset" in SRC and "HoldAfterReset()" in SRC


def test_the_last_tick_of_a_step_is_not_lost_by_the_players_that_run_after_the_local_one():
    assert "Time.fixedTime > _heldFixedTime" in SRC and "_heldFixedTime = Time.fixedTime;" in SRC


def test_a_strict_step_covers_the_same_game_time_at_every_speed():
    # frames are short (frame rate uncapped above 1x) and never hold more than one physics tick: a step is exactly N ticks (measured +1 tick at 4x and +3 at 8x before this)
    assert "bool uncap = Rt.Uncap || (Rt.Pause && Rt.TimeScale > 1f);" in SRC
    assert "var wantMax = Rt.Pause && Server.Connected ? Time.fixedDeltaTime : _origMaxDelta;" in SRC
    assert "Time.maximumDeltaTime = wantMax;" in SRC


def test_the_state_reports_the_game_clock_and_the_mode():
    for field in ("game_time = Time.fixedTime", "step_seconds =", "realtime = !Rt.Pause", "time_scale = Rt.TimeScale"):
        assert field in SRC, field
