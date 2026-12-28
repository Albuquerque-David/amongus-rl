"""Game execution modes: the launcher, what the environment sees of the mode, and the Unity screen registry. No game needed."""

import os
import shutil
import socket
import subprocess
import sys
import time

import pytest

from amongus_rl import amongus_v1, launcher
from amongus_rl.fake_mod import FakeModServer

HEADLESS = {"batch_mode": True, "device": "Null", "width": 474, "height": 245}
OFFSCREEN = {"batch_mode": True, "device": "Direct3D11", "width": 640, "height": 360}
WINDOW = {"batch_mode": False, "device": "Direct3D11", "width": 1920, "height": 1080}
SMALL = {"batch_mode": False, "device": "Direct3D11", "width": 640, "height": 360}


def test_modes_and_unity_arguments():
    assert launcher.MODES == ("window", "small", "headless", "offscreen")
    assert launcher.UNITY_ARGS["offscreen"][0] == "-batchmode" and "-nographics" not in launcher.UNITY_ARGS["offscreen"]  # no window, but with the GPU
    assert launcher.UNITY_ARGS["headless"] == ("-batchmode", "-nographics")
    assert launcher.UNITY_ARGS["window"] == ()
    assert "-screen-width" in launcher.UNITY_ARGS["small"] and "640" in launcher.UNITY_ARGS["small"]
    with pytest.raises(ValueError):
        launcher.GameLauncher("virtual")


def test_each_extra_copy_shifts_its_udp_ports_by_a_value_the_mod_accepts():
    assert launcher.GameLauncher("headless").udp_offset == 0
    assert launcher.GameLauncher("headless", instance=3).udp_offset == 30
    for bad in (1, -10, 1000):   # the mod ignores these (mod/AmongUsRL/LocalPorts.cs): the copy would silently keep the game's own ports
        with pytest.raises(ValueError):
            launcher.GameLauncher("headless", instance=1, udp_offset=bad)


@pytest.mark.parametrize("graphics,mode", [(None, "fake"), (HEADLESS, "headless"), (OFFSCREEN, "offscreen"), (WINDOW, "window"), (SMALL, "small")])
def test_env_tells_how_the_game_is_running(graphics, mode):
    server = FakeModServer(graphics=graphics).start()
    try:
        env = amongus_v1.parallel_env(num_players=4, mod_address=("127.0.0.1", server.port), map_view=False)
        env.reset(seed=0)
        assert env.game_mode == mode
        assert env.graphics == (graphics or {})
        env.close()
    finally:
        server.shutdown()


def test_pixels_is_refused_when_the_game_has_no_graphics():
    server = FakeModServer(graphics=HEADLESS).start()
    try:
        env = amongus_v1.parallel_env(num_players=4, mod_address=("127.0.0.1", server.port), map_view=False, pixels=(36, 64))
        with pytest.raises(RuntimeError, match="pixels.*without graphics"):
            env.reset(seed=0)
    finally:
        server.shutdown()
    for graphics in (SMALL, OFFSCREEN):  # with a window or offscreen (GPU without a window), pixels are available
        server = FakeModServer(graphics=graphics).start()
        try:
            env = amongus_v1.parallel_env(num_players=4, mod_address=("127.0.0.1", server.port), map_view=False, pixels=(36, 64))
            env.reset(seed=0)
            env.close()
        finally:
            server.shutdown()


def test_screen_prefs_are_read_written_and_restored(tmp_path, monkeypatch):
    reg = tmp_path / "user.reg"
    reg.write_text('[Software\\\\Innersloth\\\\Among Us] 1\n"Screenmanager Resolution Width_h182942802"=dword:00000780\n"Screenmanager Resolution Height_h2627697771"=dword:00000438\n'
                   '"Screenmanager Fullscreen mode_h3630240806"=dword:00000003\n')
    monkeypatch.setattr(launcher, "_user_reg", lambda appid=launcher.APPID: reg)
    monkeypatch.setattr(launcher, "PREFS_FILE", tmp_path / "prefs.json")
    before = launcher.read_screen_prefs()
    assert before["Screenmanager Resolution Width_h182942802"] == 1920 and before["Screenmanager Resolution Height_h2627697771"] == 1080
    assert before["Screenmanager Resolution Window Width_h2524650974"] is None  # missing key
    launcher._save_prefs_backup()
    launcher.write_screen_prefs({"Screenmanager Resolution Width_h182942802": 640, "Screenmanager Resolution Height_h2627697771": 360})  # what the small window would leave behind
    assert launcher.read_screen_prefs()["Screenmanager Resolution Width_h182942802"] == 640
    launcher._save_prefs_backup()  # a second launch does NOT overwrite the original saved value
    launcher._restore_prefs()
    assert launcher.read_screen_prefs() == before
    assert not (tmp_path / "prefs.json").exists()


# ------------------------------------------------------------------ starting again in the same process (the training's recovery after a game died)

linux_only = pytest.mark.skipif(sys.platform != "linux", reason="Linux: X displays, /proc and abstract sockets")


@linux_only
def test_display_alive_tells_a_running_x_display_from_a_closed_one():
    number = next(n for n in range(4000, 4100) if not launcher.display_alive(f":{n}"))
    server = socket.socket(socket.AF_UNIX)
    server.bind(f"\0/tmp/.X11-unix/X{number}")   # an abstract socket: what an X server also listens on (no file is created)
    server.listen(1)
    try:
        assert launcher.display_alive(f":{number}") and launcher.display_alive(f":{number}.0")
    finally:
        server.close()
    assert not launcher.display_alive(f":{number}")
    assert launcher.display_alive("somehost:0")   # a remote display is not checked


def test_a_screen_that_was_closed_is_not_reused(monkeypatch):
    """The 24 h run's failure: the launcher kept the name of the Xvfb it had started; `kill_game` closed that Xvfb, and every later start gave the game a screen that no
    longer existed, so the game never opened. A new start must open a new screen, as a new process would."""
    alive: set[str] = set()
    started: list[str] = []

    def fake_xvfb(self):
        disp = f":{90 + len(started)}"
        started.append(disp)
        alive.add(disp)
        return disp

    monkeypatch.setattr(launcher, "display_alive", lambda d: d in alive)
    monkeypatch.setattr(launcher.GameLauncher, "_start_xvfb", fake_xvfb)
    monkeypatch.delenv("DISPLAY_HEADLESS", raising=False)
    g = launcher.GameLauncher("headless", port=7790, instance=1)
    assert g._screen() == ":90" and g._screen() == ":90"   # still running: shared, not started again
    alive.clear()                                         # kill_game (or a crash) closed it
    assert g._screen() == ":91" and started == [":90", ":91"]
    shared = launcher.GameLauncher("headless", port=7791, instance=2, display=":91")   # a copy on the screen of another one
    assert shared._screen() == ":91"
    alive.clear()
    with pytest.raises(launcher.LauncherError, match="not running"):   # a screen someone else gave: a clear error instead of a game that never opens
        shared._screen()


def test_stop_forgets_the_screen_it_closed(monkeypatch):
    monkeypatch.setattr(launcher, "kill_game", lambda wait=20.0: True)   # closes the game AND this launcher's Xvfb
    monkeypatch.setattr(launcher, "port_open", lambda port, host="127.0.0.1": False)
    monkeypatch.delenv("DISPLAY_HEADLESS", raising=False)
    g = launcher.GameLauncher("headless")
    g.display = ":90"   # what a start leaves
    assert g.stop() and g.display is None
    given = launcher.GameLauncher("headless", display=":5")
    given.display = ":5"
    assert given.stop() and given.display == ":5"   # a screen someone else runs is kept


@linux_only
def test_a_copy_is_closed_with_all_of_its_wine(tmp_path):
    """A copy with its own prefix leaves nothing running there: a wineserver (or Unity's crash handler) left behind makes the next game started in that prefix hang.
    `kill_game` finds them too. Stand-ins named like Wine's processes are used (small shell scripts: the process takes the script's name), marked as copy 97.
    (Not copies of `sleep`: where coreutils is one multi-call program, a renamed copy exits at once.)"""
    if shutil.which("sh") is None or shutil.which("sleep") is None:
        pytest.skip("no `sh` or `sleep` program")
    procs = []
    for name in ("wineserver", "UnityCrashHandler64", "notwine"):
        exe = tmp_path / name
        exe.write_text("#!/bin/sh\nwhile :; do sleep 1; done\n")
        exe.chmod(0o755)
        procs.append(subprocess.Popen([str(exe)], env={**os.environ, "AMONGUSRL_INSTANCE": "97"}))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]
    try:
        time.sleep(0.3)
        g = launcher.GameLauncher("headless", port=free_port, instance=97)
        wine, crash, other = (p.pid for p in procs)
        assert {wine, crash} <= set(g._copy_pids()) and other not in g._copy_pids()
        assert {wine, crash} <= set(launcher._own_wine_pids()) and other not in launcher._own_wine_pids()
        assert not g._copy_gone()
        assert g._stop_own_copy()
        assert procs[0].wait(5) is not None and procs[1].wait(5) is not None and procs[2].poll() is None
    finally:
        for p in procs:
            p.kill()
            p.wait()


@linux_only
def test_a_copy_closes_the_screen_it_started_once_nobody_else_uses_it(tmp_path, monkeypatch):
    """Each extra copy starts its own Xvfb: left behind, they pile up. A copy that somebody opened on that screen keeps it alive."""
    if shutil.which("sh") is None or shutil.which("sleep") is None:
        pytest.skip("no `sh` or `sleep` program")
    monkeypatch.setattr(launcher, "XVFB_PIDFILE", tmp_path / "xvfb.pid")
    monkeypatch.setattr(launcher, "port_open", lambda port, host="127.0.0.1": False)
    monkeypatch.delenv("DISPLAY_HEADLESS", raising=False)
    exe = tmp_path / "Game.exe"
    exe.write_text("#!/bin/sh\nwhile :; do sleep 1; done\n")
    exe.chmod(0o755)
    screen = subprocess.Popen(["sleep", "60"])
    other = subprocess.Popen([str(exe)], env={**os.environ, "DISPLAY": ":9731"})
    try:
        time.sleep(0.3)
        g = launcher.GameLauncher("headless", port=7797, instance=96)
        g._xvfb, g.display = screen, ":9731"          # what a start leaves
        launcher.XVFB_PIDFILE.write_text(str(screen.pid))
        assert g.stop() and screen.poll() is None and g.display == ":9731"
        other.kill()
        other.wait()
        assert g.stop() and screen.poll() is not None and g.display is None and not launcher.XVFB_PIDFILE.exists()
    finally:
        for p in (screen, other):
            p.kill()
            p.wait()
