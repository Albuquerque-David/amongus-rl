"""Opens and closes the game in each **execution mode**.

The game is the simulator and always runs; what changes is whether it draws and where:

| mode       | does the game draw? | window? | possible observations                                  |
|------------|-----------------|---------|----------------------------------------------------------|
| `window`   | yes             | normal  | all (`pixels`, `ui`, `map`, `obs`...)                  |
| `small`    | yes             | small   | all; 640x360 window, lighter for watching while training |
| `headless` | **no**          | none    | everything but `pixels` (`-batchmode -nographics`; `ui` and the virtual mouse work) |
| `offscreen`| to a texture    | none    | **all, including `pixels`** (`-batchmode`: uses the GPU and presents nothing on a screen) |

For local/private use only. On Linux the game runs through Proton: `window` uses the Steam client (as a person would open it), and `small`/`headless`/`offscreen` call Proton
directly, with Unity's arguments. `headless` and `offscreen` need an X server only for Wine to initialize (nothing is drawn on it): they start their own `Xvfb`, unless `DISPLAY_HEADLESS`
(or `display=`) points to an existing one. On Windows (**untested**, out of scope), `small` and `headless` run `Among Us.exe` with the arguments.

Paths configurable by environment variable: `AMONGUS_DIR` (game folder), `STEAM_DIR` (Steam folder), `AMONGUS_PROTON` (Proton folder), `AMONGUS_APPID` (default 945360).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .client import ModClient, ModError

MODES = ("window", "small", "headless", "offscreen")
APPID = "945360"
SMALL_SIZE = (640, 360)
XVFB_PIDFILE = Path(tempfile.gettempdir()) / "amongus-rl-xvfb.pid"  # the headless mode's Xvfb outlives the process that started it: the pid is kept here for `stop`/`kill_game` to close it
UNITY_ARGS = {
    "window": (),
    "small": ("-screen-width", str(SMALL_SIZE[0]), "-screen-height", str(SMALL_SIZE[1]), "-screen-fullscreen", "0"),
    "headless": ("-batchmode", "-nographics"),
    "offscreen": ("-batchmode", "-screen-width", str(SMALL_SIZE[0]), "-screen-height", str(SMALL_SIZE[1])),  # no window, BUT with the GPU: the game renders to textures (`pixels` exists) and presents nothing on a screen
}


# Unity saves the last-used window size in the Wine registry; `small` would leave 640x360 forever. We keep the previous value and restore it on close.
PREFS_FILE = Path(tempfile.gettempdir()) / "amongus-rl-screen-prefs.json"
SCREEN_KEYS = ("Screenmanager Resolution Width_h182942802", "Screenmanager Resolution Height_h2627697771", "Screenmanager Resolution Window Width_h2524650974",
               "Screenmanager Resolution Window Height_h1684712807", "Screenmanager Fullscreen mode_h3630240806")


class LauncherError(RuntimeError):
    """Could not open the game in the requested mode (the message says what was missing)."""


def _user_reg(appid: str = APPID) -> Path:
    """The Wine registry file of the game's Proton prefix (where Unity keeps its screen settings)."""
    return _steam_dir() / "steamapps" / "compatdata" / appid / "pfx" / "user.reg"


def read_screen_prefs(appid: str = APPID) -> dict[str, int | None]:
    """Current values (dword) of Unity's screen keys in the game's prefix; None if the key does not exist."""
    try:
        text = _user_reg(appid).read_text(errors="replace")
    except (OSError, LauncherError):
        return {}
    out: dict[str, int | None] = {}
    for k in SCREEN_KEYS:
        m = re.search(rf'^"{k}"=dword:([0-9a-f]+)', text, flags=re.M)
        out[k] = int(m.group(1), 16) if m else None
    return out


def write_screen_prefs(values: dict[str, int | None], appid: str = APPID) -> bool:
    """Writes the screen keys (with the game CLOSED: Wine rewrites the registry on exit). Returns whether the file was touched."""
    try:
        path = _user_reg(appid)
        text = path.read_text(errors="replace")
    except (OSError, LauncherError):
        return False
    new = text
    for k, v in values.items():
        if v is None:
            continue
        new = re.sub(rf'^("{k}"=dword:)[0-9a-f]+', lambda m, v=v: f"{m.group(1)}{v:08x}", new, flags=re.M)
    if new != text:
        path.write_text(new)
    return new != text


def _save_prefs_backup() -> None:
    """Keeps the person's screen settings before a mode that changes them (restored by `kill_game`)."""
    if not PREFS_FILE.exists():  # the first saved value wins (a second launch does not overwrite the original)
        PREFS_FILE.write_text(json.dumps(read_screen_prefs()))


def _restore_prefs() -> None:
    """Puts back the screen settings saved by `_save_prefs_backup` (if any) and forgets them."""
    try:
        saved = json.loads(PREFS_FILE.read_text())
    except (OSError, ValueError):
        return
    write_screen_prefs(saved)
    PREFS_FILE.unlink(missing_ok=True)


def _steam_dir() -> Path:
    """The Steam folder: `$STEAM_DIR`, else the usual places on Linux and Windows."""
    for cand in (os.environ.get("STEAM_DIR"), "~/.local/share/Steam", "~/.steam/steam", "C:/Program Files (x86)/Steam"):
        if cand and Path(cand).expanduser().is_dir():
            return Path(cand).expanduser()
    raise LauncherError("could not find the Steam folder (set STEAM_DIR)")


def game_dir() -> Path:
    """The game's folder: `$AMONGUS_DIR`, else Steam's `steamapps/common/Among Us`."""
    if os.environ.get("AMONGUS_DIR"):
        return Path(os.environ["AMONGUS_DIR"]).expanduser()
    return _steam_dir() / "steamapps" / "common" / "Among Us"


def running() -> bool:
    """Whether there is a game process (by process NAME; any other program's command line does not count)."""
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Among Us.exe"], capture_output=True, text=True).stdout
        return "Among Us.exe" in out
    return subprocess.run(["pgrep", "-x", "Among Us.exe"], capture_output=True).returncode == 0


def display_alive(display: str) -> bool:
    """Whether the local X display (`:N`) accepts connections. A display whose server was closed (its socket gone or refusing) is not; a remote one (`host:N`) is not checked."""
    m = re.fullmatch(r":(\d+)(?:\.\d+)?", display.strip())
    if not m:
        return True
    path = f"/tmp/.X11-unix/X{m.group(1)}"
    for addr in (path, "\0" + path):   # the socket file, else the abstract socket of the same name (Linux)
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(1.0)
            try:
                s.connect(addr)
                return True
            except OSError:
                continue
    return False


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    """Whether something accepts TCP connections on `host:port` (the mod, once the game is up)."""
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def kill_game(wait: float = 20.0) -> bool:
    """Closes every copy of the game (and their Wine, the extra copies' private prefixes included) and the launcher's Xvfb, and checks: no game process left. Returns True if it closed."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/IM", "Among Us.exe", "/F"], capture_output=True)
    else:
        subprocess.run(["pkill", "-TERM", "-x", "Among Us.exe"], capture_output=True)
        deadline = time.time() + wait
        while time.time() < deadline and running():
            time.sleep(0.5)
        if running():
            subprocess.run(["pkill", "-KILL", "-x", "Among Us.exe"], capture_output=True)
            time.sleep(1.0)
        _kill_own_wineserver()
    _kill_xvfb()
    if not running():
        _restore_prefs()
    return not running()


def _screen_in_use(display: str | None) -> bool:
    """Is any Windows program (a copy of the game or its Wine) running on this X display?"""
    want = f"DISPLAY={display}".encode()
    for entry in Path("/proc").iterdir():
        try:
            if entry.name.isdigit() and (entry / "comm").read_text().strip().endswith(".exe") and want in (entry / "environ").read_bytes().split(b"\0"):
                return True
        except OSError:
            continue
    return False


def _kill_xvfb() -> None:
    """Closes the Xvfb the headless mode started (only if the saved pid is still an Xvfb)."""
    try:
        pid = int(XVFB_PIDFILE.read_text().strip())
        if Path(f"/proc/{pid}/comm").read_text().strip() == "Xvfb":
            os.kill(pid, signal.SIGTERM)
    except (OSError, ValueError):
        pass
    XVFB_PIDFILE.unlink(missing_ok=True)


def _is_wine_process(entry: Path) -> bool:
    """Whether a `/proc/<pid>` entry is a Wine/Proton process: a Windows program (`*.exe`; Unity's crash handler shows as `UnityCrashHandl`, the name cut at 15 characters),
    the wineserver, Proton's `reaper` or the `proton` script itself. Steam's container infrastructure (srt-bwrap, pv-adverb...) exits by itself when they do."""
    try:
        comm = (entry / "comm").read_text().strip()
        return comm.endswith(".exe") or comm in ("wineserver", "reaper", "UnityCrashHandl") or (comm == "python3" and b"proton" in (entry / "cmdline").read_bytes())
    except OSError:
        return False


def _own_wine_pids(appid: str = APPID) -> list[int]:
    """Wine/Proton processes of THIS game: those of the `compatdata/<appid>` prefix (wineserver, winedevice, steam.exe, reaper, `proton`...) and those of the extra copies
    (`instance` >= 1, marked with `AMONGUSRL_INSTANCE` in their environment, each in its private prefix). Other programs' Wine is left alone."""
    mine = os.getpid()
    out = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == mine:
            continue
        try:
            env = (entry / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        ours = any((f"compatdata/{appid}".encode() in e and (e.startswith(b"WINEPREFIX=") or e.startswith(b"STEAM_COMPAT_DATA_PATH="))) or e.startswith(b"AMONGUSRL_INSTANCE=") for e in env)
        if ours and _is_wine_process(entry):
            out.append(int(entry.name))
    return out


def _kill_own_wineserver(appid: str = APPID) -> None:
    """Closes what is left of this game's Wine/Proton after `Among Us.exe` exited (the wrapper and Wine services used to stay idle for minutes), the extra copies' included:
    a wineserver left running in a prefix makes the next game started there hang."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        pids = _own_wine_pids(appid)
        if not pids:
            return
        for pid in pids:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        time.sleep(1.5)


def _instance_prefix(source: Path, instance: int) -> Path:
    """The private copy of the game's Wine prefix (`compatdata/<appid>`) for copy number `instance`: made once, reused after (and kept between runs)."""
    cache = Path(os.environ.get("AMONGUSRL_CACHE") or "~/.cache/amongus-rl").expanduser()
    dest = cache / f"prefix_{instance}"
    if not (dest / "pfx").exists():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = cache / f"prefix_{instance}.partial"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(source, tmp, symlinks=True)
        tmp.rename(dest)
    return dest


class GameLauncher:
    """Opens the game in a mode and waits for the mod to answer on the main menu. Use as `with GameLauncher("headless") as g:` or `start()`/`stop()`."""

    def __init__(self, mode: str = "window", port: int = 7777, host: str = "127.0.0.1", display: str | None = None, extra_args: tuple[str, ...] = (), appid: str | None = None,
                 exclusive: bool = True, extra_env: dict[str, str] | None = None, instance: int = 0, udp_offset: int | None = None):
        """`exclusive=False` and `instance` (Linux only): several copies of the game at once. Each local room listens on fixed UDP ports, so the mod shifts them for every copy (`udp_offset`).

        `exclusive=True` (default): the one-game-at-a-time behaviour (`start` closes a game that is already open; `stop` closes everything of the game). `exclusive=False`: one of SEVERAL copies
        of the game at once (only in the `small` window mode and the no-window modes): `start` leaves the others alone, the copy listens on `port` (the mod reads `AMONGUSRL_PORT`) and `stop` closes only this copy.
        `instance` (>= 1): this copy runs in its OWN copy of the game's Wine prefix (made on first use under `$AMONGUSRL_CACHE`, default `~/.cache/amongus-rl`, ~0.4 GB each). Needed: two games in the
        same prefix block each other (the second one hangs before loading anything). Implies `exclusive=False`."""
        if mode not in MODES:
            raise ValueError(f"invalid mode: {mode!r}; valid: {MODES}")
        self.mode, self.port, self.host = mode, port, host
        self.given_display = display or os.environ.get("DISPLAY_HEADLESS")   # an X server someone else runs (None: the no-window modes start their own Xvfb)
        self.display = self.given_display   # the screen the game uses (the Xvfb this launcher started, once started)
        self.instance = int(instance)
        self.exclusive = exclusive and self.instance == 0
        self.udp_offset = int(udp_offset) if udp_offset is not None else 10 * self.instance   # shift of the local room's UDP ports for this copy (the mod applies it); 0 = the game's own ports
        if not (self.udp_offset == 0 or 2 <= self.udp_offset < 1000):   # the mod ignores any other value (mod/AmongUsRL/LocalPorts.cs), which would leave this copy on the game's own ports
            raise ValueError(f"udp_offset must be 0 or in [2, 1000) (got {self.udp_offset}; the default is 10 x instance)")
        self.extra_env = dict(extra_env or {})   # added to the game's environment (e.g. a private Wine prefix per copy)
        self.extra_args = tuple(extra_args)
        self.appid = appid or os.environ.get("AMONGUS_APPID", APPID)
        self._proc: subprocess.Popen | None = None
        self._xvfb: subprocess.Popen | None = None
        self.hello: dict[str, Any] | None = None

    @property
    def address(self) -> tuple[str, int]:
        """Where Python reaches the mod: `(host, port)`. Pass it as `mod_address=` of the environment."""
        return (self.host, self.port)

    # ------------------------------------------------------------------ open
    def start(self, timeout: float = 240.0, restart: bool = True, wait_for_mod: bool = True) -> dict[str, Any]:
        """Opens the game and returns the mod's `hello` (includes `graphics`, which says how the game is running). `restart`: if a game is already open, closes it first.
        `wait_for_mod=False`: returns `{}` as soon as the game process is started (for a game without the mod, e.g. BepInEx's first start)."""
        if self.exclusive and running():
            if not restart:
                raise LauncherError("the game is already open (use restart=True to close it first)")
            if not kill_game():
                raise LauncherError("could not close the game that was already open")
        if not self.exclusive and self.mode not in ("headless", "offscreen", "small"):
            raise LauncherError("several copies of the game at once are only supported in the `small` window mode and the no-window modes (headless, offscreen)")
        if not self.exclusive and port_open(self.port, self.host):
            raise LauncherError(f"port {self.port} is already in use")
        if self.mode == "window":
            self._start_window()
        else:
            self._start_direct()
        if not wait_for_mod:
            return {}
        self.hello = self._wait_menu(timeout)
        g = self.hello.get("graphics") or {}
        if self.mode in ("headless", "offscreen") and not g.get("batch_mode"):
            raise LauncherError(f"the game opened but is not in a no-graphics mode (graphics={g})")
        return self.hello

    def _start_window(self) -> None:
        """`window` mode: the game as a person would open it (through the Steam client on Linux)."""
        if sys.platform == "win32":
            self._proc = subprocess.Popen([str(game_dir() / "Among Us.exe"), *self.extra_args], cwd=game_dir())
            return
        steam = shutil.which("steam")
        if steam is None:
            raise LauncherError("the `steam` command is not on the PATH")
        subprocess.Popen([steam, f"steam://rungameid/{self.appid}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    def _free_display(self) -> str:
        """An X display number nobody uses (from :90 up)."""
        for n in range(90, 200):
            if not Path(f"/tmp/.X11-unix/X{n}").exists() and not Path(f"/tmp/.X{n}-lock").exists():
                return f":{n}"
        raise LauncherError("could not find a free display number for Xvfb")

    def _start_xvfb(self) -> str:
        """Starts a private Xvfb for Wine (nothing is drawn on it) and returns its display; its pid goes to `XVFB_PIDFILE` so `kill_game` can close it."""
        if shutil.which("Xvfb") is None:
            raise LauncherError("the headless mode needs `Xvfb` (package `xvfb`; only Wine uses it, nothing is drawn on it)")
        if self._xvfb is not None and self._xvfb.poll() is None:
            self._xvfb.terminate()   # our previous Xvfb no longer answers: replace it
        disp = self._free_display()
        self._xvfb = subprocess.Popen(["Xvfb", disp, "-screen", "0", f"{SMALL_SIZE[0]}x{SMALL_SIZE[1]}x24"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        XVFB_PIDFILE.write_text(str(self._xvfb.pid))
        for _ in range(40):
            if Path(f"/tmp/.X11-unix/X{disp[1:]}").exists():
                return disp
            time.sleep(0.25)
        raise LauncherError("Xvfb did not start")

    def _start_direct(self) -> None:
        """`small`, `headless` and `offscreen` modes: runs the game with Unity's arguments for the mode, through Proton directly on Linux (`Among Us.exe` itself on Windows)."""
        args = (*UNITY_ARGS[self.mode], *self.extra_args)
        if self.mode in ("small", "offscreen"):
            _save_prefs_backup()  # Unity saves the screen size in the Wine registry: keep the person's value and restore it on close
        if sys.platform == "win32":
            self._proc = subprocess.Popen([str(game_dir() / "Among Us.exe"), *args], cwd=game_dir())
            return
        steam = _steam_dir()
        compat = steam / "steamapps" / "compatdata" / self.appid
        proton = Path(os.environ["AMONGUS_PROTON"]).expanduser() if os.environ.get("AMONGUS_PROTON") else next(iter(sorted((steam / "steamapps" / "common").glob("Proton - Experimental"))), None)
        if proton is None or not (Path(proton) / "proton").exists():
            raise LauncherError("could not find Proton (set AMONGUS_PROTON to its folder)")
        env = dict(os.environ)
        env.update(STEAM_COMPAT_CLIENT_INSTALL_PATH=str(steam), STEAM_COMPAT_DATA_PATH=str(compat), SteamAppId=self.appid, SteamGameId=self.appid, WINEDLLOVERRIDES="winhttp=n,b")
        env.pop("WAYLAND_DISPLAY", None)
        env["AMONGUSRL_PORT"] = str(self.port)   # the mod listens here (7777 when unset)
        if self.instance > 0:
            env["AMONGUSRL_INSTANCE"] = str(self.instance)
            env["STEAM_COMPAT_DATA_PATH"] = str(_instance_prefix(compat, self.instance))
        if self.udp_offset:   # every copy's local room would use the same UDP ports: the mod shifts them by this much (mod/AmongUsRL/LocalPorts.cs)
            env["AMONGUSRL_UDP_OFFSET"] = str(self.udp_offset)
        env.update(self.extra_env)
        if self.mode in ("headless", "offscreen"):
            env["DISPLAY"] = self._screen()   # kept in `display`: another copy of the game can share this screen
        elif not env.get("DISPLAY"):
            raise LauncherError("the `small` mode opens a window and needs a DISPLAY (unlocked screen)")
        exe = game_dir() / "Among Us.exe"
        cmd = [str(Path(proton) / "proton"), "run", str(exe), *args]
        slr = steam / "steamapps" / "common" / "SteamLinuxRuntime_4" / "_v2-entry-point"
        if slr.exists():
            cmd = [str(slr), "--verb=run", "--", *cmd]  # the same run container Steam uses
        self._proc = subprocess.Popen(cmd, cwd=game_dir(), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    def _screen(self) -> str:
        """The X display for the no-window modes: the one in use if it still answers, else a new Xvfb. A screen this launcher started can be gone by the next `start`
        (`kill_game` and `stop` close it, or it died): reusing its name would leave Wine waiting for a screen that does not exist and the game would never open."""
        if self.display and display_alive(self.display):
            return self.display
        if self.given_display:
            raise LauncherError(f"the X display {self.given_display} (`display=`/DISPLAY_HEADLESS) is not running")
        self.display = self._start_xvfb()
        return self.display

    def _wait_menu(self, timeout: float) -> dict[str, Any]:
        """Polls the mod until the game sits on a ready main menu (no Loading screen); returns the mod's `hello`."""
        deadline = time.time() + timeout
        last = "waiting for the mod"
        while time.time() < deadline:
            if self._proc is not None and self._proc.poll() is not None and not running():
                raise LauncherError(f"the game closed by itself (code {self._proc.returncode}); in `window`/`small` mode check that the screen is unlocked")
            try:
                client = ModClient(*self.address, timeout=5.0)
                try:
                    hello = client.hello()
                    dump = client.admin("ui_dump")
                finally:
                    client.close()
                if dump.get("phase") == "menu" and dump.get("main_menu") and not dump.get("loading_overlay"):
                    return hello  # without the "Loading" screen: its collider would push players off the map
                last = f"the mod answered, but the game is not on a ready menu yet (phase {dump.get('phase')}, Loading screen: {dump.get('loading_overlay')})"
            except (OSError, ModError) as exc:
                last = f"waiting for the mod ({exc.__class__.__name__})"
            time.sleep(2.0)
        raise LauncherError(f"timed out: {last}. In window mode, a locked screen keeps the game from starting")

    # ------------------------------------------------------------------ close
    def stop(self) -> bool:
        """Closes the game (and the Xvfb this object started) and checks. Returns True if no game process or listener is left."""
        if not self.exclusive:
            return self._stop_own_copy()
        ok = kill_game()  # includes the Xvfb this launcher started
        self._xvfb = None
        self._proc = None
        self.display = self.given_display   # that Xvfb is gone: the next `start` opens a new one
        return ok and not port_open(self.port, self.host)

    def _stop_own_copy(self) -> bool:
        """Closes only the copy of the game that listens on this launcher's port, and the Xvfb this object started once nothing else uses it; the other copies are left alone. A copy with its own prefix
        (`instance` >= 1) is closed with all of its Wine (wineserver and services, Unity's crash handler): left running, they make the next game started in that
        prefix hang. A copy in the game's own prefix closes only its Windows programs (that prefix's Wine may serve other copies)."""
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for pid in self._copy_pids():
                try:
                    os.kill(pid, sig)
                except OSError:
                    pass
            for _ in range(20):
                if self._copy_gone():
                    self._close_own_screen()
                    return True
                time.sleep(0.5)
        return self._copy_gone()

    def _close_own_screen(self) -> None:
        """Closes the Xvfb this object started, unless another copy of the game was opened on it (`display=`)."""
        if self._xvfb is None or _screen_in_use(self.display):
            return
        self._xvfb.terminate()
        try:
            self._xvfb.wait(5)
        except subprocess.TimeoutExpired:
            self._xvfb.kill()
        try:
            if XVFB_PIDFILE.read_text().strip() == str(self._xvfb.pid):
                XVFB_PIDFILE.unlink()
        except OSError:
            pass
        self._xvfb, self.display = None, self.given_display   # the next `start` opens a new one

    def _copy_pids(self) -> list[int]:
        """The processes `_stop_own_copy` closes: those carrying this copy's mark in their environment (`AMONGUSRL_INSTANCE`, or `AMONGUSRL_PORT` for a copy in the game's prefix)."""
        want = f"AMONGUSRL_INSTANCE={self.instance}".encode() if self.instance > 0 else f"AMONGUSRL_PORT={self.port}".encode()
        out = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit() or int(entry.name) == os.getpid():
                continue
            try:
                if want not in (entry / "environ").read_bytes().split(b"\0"):
                    continue
                comm = (entry / "comm").read_text().strip()
            except OSError:
                continue
            if comm.endswith(".exe") or comm == "UnityCrashHandl" or (self.instance > 0 and _is_wine_process(entry)):
                out.append(int(entry.name))
        return out

    def _copy_gone(self) -> bool:
        """Nothing listens on this copy's port any more and, for a copy with its own prefix, none of its Wine is left."""
        return not port_open(self.port, self.host) and (self.instance == 0 or not self._copy_pids())

    def __enter__(self) -> GameLauncher:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
