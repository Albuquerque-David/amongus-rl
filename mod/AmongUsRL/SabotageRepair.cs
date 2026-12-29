// Repairing sabotages (lights, communications, reactor, oxygen) through the game's own system updates.
//
// A person repairs a sabotage by operating a minigame at a console; the minigame ends up sending `ShipStatus.RpcUpdateSystem(<system>, <byte>)` to the host, which applies
// `UpdateSystem(<system>, <player>, <byte>)`. The dummy players have no screen and no client, so the mod does for them what the minigame would have sent, and the assisted level does the same
// for the local player after the configured time. Nothing here changes a rule: it is the same update the minigame sends, at the cost of the same time.
using System;
using System.Collections.Generic;
using System.Text.Json;
using UnityEngine;

namespace AmongUsRL;

internal static class SabotageRepair
{
    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    // ---- what is repaired and how -------------------------------------------------------------------------------------------------------------------------------------
    // Measured in the real game (Skeld, `sabotage_probe`): the byte the minigames send to the host through `RpcUpdateSystem` / `UpdateSystem`.
    //   lights   (Electrical, SwitchSystem): each switch is a bit; sending the switch index (0..4) flips it; fixed when ActualSwitches == ExpectedSwitches.
    //   comms    (Comms, HudOverrideSystemType): sending 0 fixes it.
    //   reactor  (Reactor, ReactorSystemType): AddUserOp | consoleId; it needs TWO different players on the two consoles at the same time (RemoveUserOp | consoleId when one leaves).
    //   oxygen   (LifeSupp, LifeSuppSystemType): AddUserOp | consoleId for each of the two consoles (the system clears itself on its next tick).
    internal static readonly string[] Kinds = { "lights", "comms", "reactor", "oxygen" };

    private static SystemTypes SystemOf(string kind) => kind switch { "lights" => SystemTypes.Electrical, "comms" => SystemTypes.Comms, "reactor" => SystemTypes.Reactor, _ => SystemTypes.LifeSupp };
    private static TaskTypes TaskOf(string kind) => kind switch { "lights" => TaskTypes.FixLights, "comms" => TaskTypes.FixComms, "reactor" => TaskTypes.ResetReactor, _ => TaskTypes.RestoreOxy };

    /// <summary>The repair kind a task type belongs to ("lights", "comms", "reactor", "oxygen"), or null if it is not a sabotage repair.</summary>
    internal static string? KindOfTask(TaskTypes t) => t == TaskTypes.FixLights ? "lights" : t == TaskTypes.FixComms ? "comms" : t == TaskTypes.ResetReactor ? "reactor" : t == TaskTypes.RestoreOxy ? "oxygen" : null;

    private static bool IsActive(ShipStatus ship, string kind)
    {
        var sys = SystemOf(kind);
        if (!Try(() => ship.Systems.ContainsKey(sys))) return false;
        var s = ship.Systems[sys];
        return kind switch
        {
            "lights" => Try(() => (bool?)s.TryCast<SwitchSystem>()!.IsActive) ?? false,
            "comms" => Try(() => (bool?)s.TryCast<HudOverrideSystemType>()!.IsActive) ?? false,
            "reactor" => Try(() => (bool?)s.TryCast<ReactorSystemType>()!.IsActive) ?? false,
            _ => Try(() => (bool?)s.TryCast<LifeSuppSystemType>()!.IsActive) ?? false,
        };
    }

    /// <summary>The sabotage in progress that a crewmate can repair at a console ("lights", "comms", "reactor", "oxygen"), or null.</summary>
    internal static string? Active()
    {
        var ship = ShipStatus.Instance;
        if (ship == null || ship.Systems == null) return null;
        foreach (var kind in Kinds) if (IsActive(ship, kind)) return kind;
        return null;
    }

    /// <summary>The repair console of `kind` that the player is within reach of (usable distance, and the "from below only" rule), the nearest one. The game's own `Console.CanUse` needs the sabotage
    /// task in the player's list, which only the local player has; the reach rules are the same.</summary>
    internal static global::Console? ConsoleInReach(PlayerControl pc, string kind)
    {
        var ship = ShipStatus.Instance;
        if (ship == null || ship.AllConsoles == null) return null;
        var want = TaskOf(kind);
        var pos = pc.GetTruePosition();
        global::Console? best = null;
        float bestD = float.MaxValue;
        foreach (var c in ship.AllConsoles)
        {
            if (c == null) continue;
            try
            {
                bool match = false;
                if (c.TaskTypes != null) foreach (var t in c.TaskTypes) if (t == want) { match = true; break; }
                if (!match) continue;
                var cp = (Vector2)c.transform.position;
                var d = Vector2.Distance(pos, cp);
                if (d > c.UsableDistance || (c.onlyFromBelow && pos.y >= cp.y) || d >= bestD) continue;
                best = c; bestD = d;
            }
            catch { }
        }
        return best;
    }

    private static void Send(ShipStatus ship, SystemTypes sys, PlayerControl pc, byte b)
    {
        if (pc.AmOwner) ship.RpcUpdateSystem(sys, b);   // the local player: the same call the minigame makes
        else ship.UpdateSystem(sys, pc, b);              // a dummy has no client: the host applies the update on its behalf
    }

    /// <summary>Sends what the repair minigame of this console would send. Returns false if there was nothing to do.</summary>
    internal static bool Apply(string kind, int consoleId, PlayerControl pc)
    {
        var ship = ShipStatus.Instance;
        if (ship == null || ship.Systems == null || !IsActive(ship, kind)) return false;
        switch (kind)
        {
            case "lights":
                {
                    var sw = ship.Systems[SystemTypes.Electrical].TryCast<SwitchSystem>();
                    if (sw == null) return false;
                    int diff = sw.ExpectedSwitches ^ sw.ActualSwitches;
                    for (int i = 0; i < SwitchSystem.NumSwitches; i++) if ((diff >> i & 1) != 0) Send(ship, SystemTypes.Electrical, pc, (byte)i);
                    return true;
                }
            case "comms": Send(ship, SystemTypes.Comms, pc, 0); return true;
            case "reactor": Send(ship, SystemTypes.Reactor, pc, (byte)(ReactorSystemType.AddUserOp | consoleId)); return true;
            case "oxygen": Send(ship, SystemTypes.LifeSupp, pc, (byte)(LifeSuppSystemType.AddUserOp | consoleId)); return true;
        }
        return false;
    }

    /// <summary>The player leaves a console it was holding (only the reactor holds: both consoles must be in use at the same time).</summary>
    internal static void Release(string kind, int consoleId, PlayerControl pc)
    {
        var ship = ShipStatus.Instance;
        if (ship == null || kind != "reactor") return;
        try { Send(ship, SystemTypes.Reactor, pc, (byte)(ReactorSystemType.RemoveUserOp | consoleId)); } catch { }
    }

    // ---- lab diagnostic -----------------------------------------------------------------------------------------------------------------------------------------------
    /// <summary>LAB DIAGNOSTIC (tests only): reads the sabotage systems and, if asked, sends one raw system update, to measure what the game expects.
    /// `{"system": "Electrical", "byte": 3, "player": "local"|"player_N"}` sends it (as the local player through the Rpc, as a dummy through the host's own `UpdateSystem`).</summary>
    internal static object Probe(JsonElement msg)
    {
        var ship = ShipStatus.Instance;
        if (ship == null || ship.Systems == null) return new { type = "sabotage_probe", error = "no ship" };
        object? sent = null;
        if (msg.TryGetProperty("system", out var sysEl))
        {
            var sys = Enum.Parse<SystemTypes>(sysEl.GetString() ?? "");
            var b = (byte)msg.GetProperty("byte").GetInt32();
            var who = msg.TryGetProperty("player", out var pw) ? pw.GetString() ?? "local" : "local";
            var pc = Ticker.FindPlayer(who);
            if (pc == null) return new { type = "sabotage_probe", error = $"no player {who}" };
            if (who == "local") ship.RpcUpdateSystem(sys, b); else ship.UpdateSystem(sys, pc, b);
            sent = new { system = sys.ToString(), @byte = b, player = who };
        }
        // `{"click_doors": "Cafeteria"}`: what a click on that room's doors does in the open sabotage map (`MapRoom.SabotageDoors`).
        var overlay = Try(() => MapBehaviour.Instance != null ? MapBehaviour.Instance.infectedOverlay : null);
        if (msg.TryGetProperty("click_doors", out var roomEl) && overlay != null && overlay.rooms != null)
            foreach (var r in overlay.rooms) if (r != null && r.room.ToString() == roomEl.GetString()) { r.SabotageDoors(); sent = new { clicked = r.room.ToString() }; }
        var doorTimers = new Dictionary<string, float>();
        foreach (var room in Acts.DoorRooms()) doorTimers[room.ToString()] = Acts.DoorTimer(room);
        var doors = new
        {
            timers = doorTimers, closed = Acts.DoorsClosed(), sabotage_timer = DummyActs.SabotageTimerValue(), any_active = Acts.SabotageActive(), overlay = overlay != null,
            can_use_doors = overlay != null && Try(() => overlay.CanUseDoors), can_use_sabotage = overlay != null && Try(() => overlay.CanUseSabotage),
            doors_preventing = overlay != null && Try(() => overlay.DoorsPreventingSabotage),
        };
        var systems = new Dictionary<string, object?>();
        foreach (var (name, sys) in new[] { ("lights", SystemTypes.Electrical), ("comms", SystemTypes.Comms), ("reactor", SystemTypes.Reactor), ("oxygen", SystemTypes.LifeSupp) })
        {
            if (!Try(() => ship.Systems.ContainsKey(sys))) continue;
            var s = ship.Systems[sys];
            switch (name)
            {
                case "lights":
                    { var x = Try(() => s.TryCast<SwitchSystem>()); if (x != null) systems[name] = new { active = x.IsActive, expected = (int)x.ExpectedSwitches, actual = (int)x.ActualSwitches, num_switches = SwitchSystem.NumSwitches, level = x.Level }; break; }
                case "comms":
                    { var x = Try(() => s.TryCast<HudOverrideSystemType>()); if (x != null) systems[name] = new { active = x.IsActive, damage_bit = (int)HudOverrideSystemType.DamageBit, task_mask = (int)HudOverrideSystemType.TaskMask }; break; }
                case "reactor":
                    {
                        var x = Try(() => s.TryCast<ReactorSystemType>());
                        if (x != null) systems[name] = new
                        {
                            active = x.IsActive, countdown = x.Countdown, user_count = x.UserCount, required = (int)ReactorSystemType.RequiredUserCount, console_mask = (int)ReactorSystemType.ConsoleIdMask,
                            add_user_op = (int)ReactorSystemType.AddUserOp, remove_user_op = (int)ReactorSystemType.RemoveUserOp, clear_countdown = (int)ReactorSystemType.ClearCountdown, start_countdown = (int)ReactorSystemType.StartCountdown,
                            console0_complete = Try(() => x.GetConsoleComplete(0)), console1_complete = Try(() => x.GetConsoleComplete(1)),
                        };
                        break;
                    }
                case "oxygen":
                    {
                        var x = Try(() => s.TryCast<LifeSuppSystemType>());
                        if (x != null) systems[name] = new
                        {
                            active = x.IsActive, countdown = x.Countdown, user_count = x.UserCount, required = (int)LifeSuppSystemType.RequiredUserCount, console_mask = (int)LifeSuppSystemType.ConsoleIdMask,
                            add_user_op = (int)LifeSuppSystemType.AddUserOp, clear_countdown = (int)LifeSuppSystemType.ClearCountdown, start_countdown = (int)LifeSuppSystemType.StartCountdown,
                            console0_complete = Try(() => x.GetConsoleComplete(0)), console1_complete = Try(() => x.GetConsoleComplete(1)),
                        };
                        break;
                    }
            }
        }
        return new { type = "sabotage_probe", doors, sent, systems };
    }
}
