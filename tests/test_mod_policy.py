"""Compliance with Innersloth's mod policy: the mod code must keep the visible stamp and the official-server lock.

Reads the mod source code (no game needed). If this test fails, a safeguard was removed or weakened: restore it, or, if the change is
intentional, update this test together with the documentation's "Responsible use" page.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "mod" / "AmongUsRL" / "Plugin.cs").read_text(encoding="utf-8")


def test_the_games_own_mod_stamp_is_always_shown():
    """The mod policy's stamp is the game's own (`ModManager.ShowModStamp()`): always on, with no option to turn it off, and the mod locks itself without it."""
    assert "ShowModStamp()" in SRC and "class OfficialStamp" in SRC and "OfficialStamp.Ensure();" in SRC
    assert "OfficialStamp.Failed" in SRC, "without the game's stamp the mod cannot operate"
    assert not re.search(r'Config\.Bind\("[^"]*",\s*"\w*(ModStamp|OfficialStamp)\w*"', SRC), "the game's stamp must have no option"


def test_optional_text_stamp_is_off_by_default_and_keeps_the_notice():
    """Our own text stamp is optional (for screen recordings): off by default, and its default text keeps the non-affiliation notice."""
    assert "class StampBehaviour : MonoBehaviour" in SRC and "public void OnGUI()" in SRC
    assert re.search(r'Config\.Bind\("Stamp",\s*"Text",\s*"[^"]*not affiliated[^"]*"', SRC), "the text stamp needs a default text with a non-affiliation notice"
    assert re.search(r'Config\.Bind\("Stamp",\s*"ShowText",\s*false,', SRC)
    assert "Plugin.ShowStampText.Value || locked" in SRC, "the LOCKED notice is drawn whatever ShowText says"


def test_mod_refuses_to_operate_without_stamp_or_on_official_servers():
    assert "class Safety" in SRC and "NetworkModes.OnlineGame" in SRC
    assert "Stamp.Tried && !Stamp.Ok" in SRC, "without the stamp the mod cannot operate"
    assert "if (HandleLock()) return;" in SRC, "the pump must respect the lock"
    assert "if (!Safety.Allowed) return;" in SRC, "player control must respect the lock"
    assert "when in doubt, block" in SRC


def test_safety_allows_only_local_and_private_hosts():
    body = SRC[SRC.index("internal static bool HostAllowed"):]
    body = body[: body.index("\n    }\n")]
    assert '"localhost"' in body and "IPAddress.TryParse(host" in body, "private ranges only for IP addresses, never for names"
    for octets in ("b[0] == 127", "b[0] == 10", "b[0] == 192 && b[1] == 168", "b[0] == 172 && b[1] >= 16 && b[1] <= 31"):
        assert octets in body
    assert ".among.us" not in SRC.lower().split("class safety")[1], "official hosts must never be in the allowed list"


def test_ban_penalty_protection_is_on_by_default_and_only_acts_on_a_loopback_server():
    """On by default: abandoned local lab matches must not add ban points, which are stored on the computer and also count online. It never acts elsewhere."""
    m = re.search(r'Config\.Bind\("Safety",\s*"IgnoreBanOnLocalServer",\s*(\w+),', SRC)
    assert m and m.group(1) == "true"
    body = SRC[SRC.index("internal static class LocalServer"):]
    body = body[: body.index("\n}\n")]
    assert "Safety.RegionHostsPublic()" in body and "IPAddress.IsLoopback(ip)" in body, "every host of the region must be this computer"
    assert "if (hosts.Count == 0) return false;" in body and "catch { return false; }" in body, "when in doubt the protection must not act"
    for patch in ("class IsBannedPatch", "class BanPointsPatch"):
        code = SRC[SRC.index(patch):][:400]
        assert "LocalServer.Active()" in code, f"{patch} must only act on a loopback server"


def test_assisted_tasks_are_off_by_default_in_the_mod():
    assert 'public static string Level = "human";' in SRC, "task assistance must start off (human)"
    assert "AssistTasks.Disable();" in SRC, "when Python disconnects the assistance must turn off"


def test_mod_never_touches_the_hud_singleton_directly():
    """`HudManager.Instance` creates an empty HudManager when none exists (menu/lobby), which throws NullReferenceException on every frame.
    The mod uses `Acts.Hud()`, which only returns the HUD if it already exists."""
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[1] / "mod" / "AmongUsRL"
    offenders = []
    for path in root.glob("*.cs"):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("//")[0]
            if re.search(r"\bHudManager\.Instance\b", code):
                offenders.append(f"{path.name}:{n}")
    assert not offenders, f"use Acts.Hud() instead of HudManager.Instance: {offenders}"


def test_the_bridge_refuses_browsers_and_endless_garbage():
    """A web page can reach 127.0.0.1: an HTTP request line or header closes the connection, and so do too many invalid lines in a row."""
    assert "if (LooksLikeHttp(line))" in SRC and "MaxInvalidLines" in SRC
    body = SRC[SRC.index("internal static bool LooksLikeHttp"):][:600]
    for marker in ('"GET "', '"POST "', '"OPTIONS "', '" HTTP/1."', '"Origin:"'):
        assert marker in body


def test_screenshots_only_go_to_the_mods_own_folder():
    body = SRC[SRC.index('case "screenshot":'):][:900]
    assert "GetFileName" in body and '"screenshots"' in body and "BepInExRootPath" in body
    assert '"Z:" + path' not in body, "the client must not choose where the file goes"
