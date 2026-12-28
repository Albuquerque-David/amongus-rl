// Information the game shows the players that goes into the environment's observation (`amongus_v1`). READ-ONLY: meeting (who voted, vote count, who was ejected), sabotage
// (which is active, countdown, closed doors) and ability cooldowns. The mod does not change the game; it only reports what a player would see.
using System;
using System.Collections.Generic;
using System.Globalization;
using AmongUs.GameOptions;
using HarmonyLib;
using UnityEngine;

namespace AmongUsRL;

/// <summary>Meeting: its state, who voted (the vote "sticker" is public) and, AFTER the countdown, the votes. The game only reveals who voted for whom if the "Anonymous Votes" option is off;
/// when on, it shows only the count. The ejection (and, with "Confirm Impostor", whether it was an impostor) is also public. The last meeting's result stays until the next one starts.</summary>
internal static class MeetingInfo
{
    private static object? _last;
    private static bool _wasActive;

    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    internal static void Reset() { _last = null; _wasActive = false; }

    // The option the game USES in the meeting (`LogicOptions.GetAnonymousVotes`), with the current options' one as a fallback.
    internal static bool Anonymous() => Try(() => GameManager.Instance.LogicOptions.GetAnonymousVotes()) || Try(() => GameOptionsManager.Instance.CurrentGameOptions.GetBool(BoolOptionNames.AnonymousVotes));
    private static bool ConfirmImpostor() => Try(() => GameOptionsManager.Instance.CurrentGameOptions.GetBool(BoolOptionNames.ConfirmImpostor));

    /// <summary>Hook on `MeetingHud.VotingComplete`: stores the result as the game shows it on the screen.</summary>
    internal static void OnVotingComplete(Il2CppInterop.Runtime.InteropTypes.Arrays.Il2CppStructArray<MeetingHud.VoterState> states, NetworkedPlayerInfo? exiled, bool tie)
    {
        try
        {
            bool anon = Anonymous();
            var counts = new Dictionary<int, int>();
            int skips = 0;
            var voters = new List<object>();
            foreach (var s in states)
            {
                if (s.SkippedVote) { skips++; if (!anon) voters.Add(new { voter = (int)s.VoterId, target = -1 }); continue; }
                int t = (int)s.VotedForId;
                if (t >= 0 && t < 200) { counts[t] = counts.TryGetValue(t, out var n) ? n + 1 : 1; if (!anon) voters.Add(new { voter = (int)s.VoterId, target = t }); }
            }
            var votes = new List<object>();
            foreach (var kv in counts) votes.Add(new { target = kv.Key, n = kv.Value });
            bool confirm = ConfirmImpostor();
            _last = new
            {
                votes, skips, voters = anon ? null : voters, anonymous = anon, tie,
                exiled = exiled != null ? (int)exiled.PlayerId : -1,
                exiled_was_impostor = confirm && exiled != null ? (bool?)(exiled.Role != null && exiled.Role.IsImpostor) : null,
            };
            Plugin.Instance.Log.LogInfo($"[meeting] result: votes {System.Text.Json.JsonSerializer.Serialize(votes)} skips {skips} tie {tie} ejected {(exiled != null ? exiled.PlayerId : -1)} anonymous {anon}");
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[meeting] could not read the result: {e.Message}"); }
    }

    /// <summary>The state's `meeting` field: null outside a meeting and with no stored result.</summary>
    internal static object? Current()
    {
        var m = MeetingHud.Instance;
        bool active = m != null;
        if (active && !_wasActive) _last = null; // a new meeting erases the previous one's result
        _wasActive = active;
        if (!active && _last == null) return null;
        var players = new List<object>();
        int reporter = -1;
        string state = "none";
        if (m != null)
        {
            state = Try(() => m.state.ToString()) ?? "none";
            foreach (var ps in m.playerStates)
            {
                if (ps == null) continue;
                int id = (int)ps.PlayerId;
                if (Try(() => ps.DidReport)) reporter = id;
                players.Add(new { id, dead = Try(() => ps.AmDead), voted = Try(() => ps.DidVote) });
            }
        }
        return new { active, state, reporter, body = RewardFacts.Body, anonymous = Anonymous(), players, results = _last }; // body: hidden information (rewards and debug only)
    }
}

[HarmonyPatch(typeof(MeetingHud), nameof(MeetingHud.VotingComplete))]
internal static class MeetingVotingCompletePatch
{
    public static void Postfix(Il2CppInterop.Runtime.InteropTypes.Arrays.Il2CppStructArray<MeetingHud.VoterState> __0, NetworkedPlayerInfo __1, bool __2) => MeetingInfo.OnVotingComplete(__0, __1, __2);
}

/// <summary>Sabotage: which one is active (lights, communications, reactor, oxygen, helicopter, seismic, mushrooms), the countdown of those that have one (reactor, oxygen, helicopter), the sabotage system's cooldown
/// and the closed doors (per `door_N` slot). It is the alert shown on the game's screen.</summary>
internal static class SabotageInfo
{
    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    private static readonly (string name, SystemTypes sys)[] Kinds =
    {
        ("lights", SystemTypes.Electrical), ("comms", SystemTypes.Comms), ("reactor", SystemTypes.Reactor), ("oxygen", SystemTypes.LifeSupp),
        ("heli", SystemTypes.HeliSabotage), ("seismic", SystemTypes.Laboratory), ("mushroom", SystemTypes.MushroomMixupSabotage),
    };

    /// <summary>The active system sabotage's name (null: none), with its countdown (-1: it has none).</summary>
    internal static string? ActiveKind() => Active(out _);

    private static string? Active(out float countdown)
    {
        countdown = -1f;
        var ship = ShipStatus.Instance;
        if (ship == null || ship.Systems == null) return null;
        string? kind = null;
        foreach (var (name, sys) in Kinds)
        {
            if (!Try(() => ship.Systems.ContainsKey(sys))) continue;
            var s = ship.Systems[sys];
            bool active = false;
            float cd = -1f;
            switch (name)
            {
                case "lights": { var x = Try(() => s.TryCast<SwitchSystem>()); if (x != null) active = x.IsActive; break; }
                case "comms": { var x = Try(() => s.TryCast<HudOverrideSystemType>()); if (x != null) active = x.IsActive; break; }
                case "reactor": case "seismic": { var x = Try(() => s.TryCast<ReactorSystemType>()); if (x != null) { active = x.IsActive; cd = x.Countdown; } break; }
                case "oxygen": { var x = Try(() => s.TryCast<LifeSuppSystemType>()); if (x != null) { active = x.IsActive; cd = x.Countdown; } break; }
                case "heli": { var x = Try(() => s.TryCast<HeliSabotageSystem>()); if (x != null) { active = x.IsActive; cd = x.Countdown; } break; }
                case "mushroom": { var x = Try(() => s.TryCast<MushroomMixupSabotageSystem>()); if (x != null) active = x.IsActive; break; }
            }
            if (active) { kind = name; countdown = cd; break; }
        }
        return kind;
    }

    /// <summary>The closed door's light blocker (`PlainDoor.shadowCollider`) as [min x, min y, max x, max y]; null when the door has none or it is off.</summary>
    private static float[]? ShadowBox(OpenableDoor door)
    {
        var c = Try(() => door.TryCast<PlainDoor>()?.shadowCollider);
        if (c == null || !Try(() => c.enabled)) return null;
        var b = c.bounds;
        return new[] { b.min.x, b.min.y, b.max.x, b.max.y };
    }

    internal static object? Info()
    {
        var ship = ShipStatus.Instance;
        if (ship == null || ship.Systems == null) return null;
        string? kind = Active(out float countdown);
        var doors = new List<int>();
        var closed = new List<object>();
        try
        {
            var rooms = Acts.DoorRooms();
            foreach (var d in ship.AllDoors)
            {
                if (d.IsOpen) continue;
                int slot = rooms.IndexOf(d.Room);
                if (slot < 0) continue;
                if (!doors.Contains(slot)) doors.Add(slot);
                var at = d.transform.position;
                // Where each closed door is (the environment tells a crewmate only about the ones it sees) and the box of the collider the game turns on to block the light.
                closed.Add(new { slot, pos = new[] { at.x, at.y }, shadow = ShadowBox(d) });
            }
        }
        catch { }
        return new
        {
            active = kind != null, kind, countdown, timer = DummyActs.SabotageTimerValue(), timer_full = Cooldowns.SabotageFull(), doors_closed = doors, doors = closed,
            by = RewardFacts.SabotageBy(kind != null), // who started it (hidden information: rewards and debug only, never the observation)
        };
    }
}

/// <summary>Cooldowns (seconds left) of the player's abilities. Local player: the number the HUD button shows. Dummies: the kill by the game's timer, the ability by the room's cooldown
/// (DummyActs) and the sabotage by the game's system.</summary>
internal static class Cooldowns
{
    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    private static float Rem(ActionButton? b)
    {
        try
        {
            if (b == null || !b.isActiveAndEnabled || !b.isCoolingDown) return 0f;
            var txt = b.cooldownTimerText != null ? b.cooldownTimerText.text : "";
            return float.TryParse(txt, NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : 0f;
        }
        catch { return 0f; }
    }

    // The game's own room options (seconds); 0 when it cannot be read (the environment then falls back to the largest value it has seen: no invented constant).
    private static float Option(FloatOptionNames name) => Math.Max(0f, Try(() => GameOptionsManager.Instance.CurrentGameOptions.GetFloat(name)));

    /// <summary>Full duration of the sabotage system's cooldown, from the game's own field.</summary>
    internal static float SabotageFull() => Math.Max(0f, Try(() => SabotageSystemType.SpecialSabDelay));

    /// <summary>Full duration (seconds) of each cooldown of `For`, from the room's options, so the environment can show a fraction on a fixed scale. The ability button also counts down a running
    /// effect (shapeshifted, invisible, tracking, in a vent), so its scale is the longer of the role's cooldown and duration. `ability2` has no option we know of: 0.</summary>
    internal static object Full(PlayerControl pc)
    {
        float ability = Try(() => pc.Data.RoleType) switch
        {
            RoleTypes.Shapeshifter => Math.Max(Option(FloatOptionNames.ShapeshifterCooldown), Option(FloatOptionNames.ShapeshifterDuration)),
            RoleTypes.Phantom => Math.Max(Option(FloatOptionNames.PhantomCooldown), Option(FloatOptionNames.PhantomDuration)),
            RoleTypes.Tracker => Math.Max(Option(FloatOptionNames.TrackerCooldown), Option(FloatOptionNames.TrackerDuration)),
            RoleTypes.Engineer => Math.Max(Option(FloatOptionNames.EngineerCooldown), Option(FloatOptionNames.EngineerInVentMaxTime)),
            RoleTypes.Scientist => Math.Max(Option(FloatOptionNames.ScientistCooldown), Option(FloatOptionNames.ScientistBatteryCharge)),
            RoleTypes.GuardianAngel => Option(FloatOptionNames.GuardianAngelCooldown),
            RoleTypes.SpiritGuide => Option(FloatOptionNames.SpiritGuideCooldownSeconds),
            _ => 0f,
        };
        return new { kill = Option(FloatOptionNames.KillCooldown), ability, ability2 = 0f, sabotage = SabotageFull() };
    }

    internal static object For(PlayerControl pc)
    {
        float kill = 0f, ab = 0f, ab2 = 0f, sab = 0f;
        var local = PlayerControl.LocalPlayer;
        bool imp = Try(() => pc.Data.Role.IsImpostor);
        if (local != null && pc.PlayerId == local.PlayerId)
        {
            var hud = Acts.Hud();
            if (hud != null) { kill = Rem(hud.KillButton); ab = Rem(hud.AbilityButton); ab2 = Rem(hud.SecondaryAbilityButton); sab = Rem(hud.SabotageButton); }
        }
        else
        {
            if (imp && !Try(() => pc.Data.IsDead)) kill = Math.Max(0f, Try(() => pc.killTimer));
            ab = DummyActs.AbilityRemaining(pc);
        }
        if (imp && !Try(() => pc.Data.IsDead)) sab = Math.Max(sab, DummyActs.SabotageTimerValue());
        return new { kill, ability = ab, ability2 = ab2, sabotage = sab };
    }
}

/// <summary>The game's own map, as the player sees it after pressing the map button: the "you are here" point and the task icons. READ from the map's objects
/// (`MapBehaviour.HerePoint` and `MapTaskOverlay.data`, the icons the game is drawing) and converted to world coordinates with the scale the game itself uses
/// (`ShipStatus.MapScale`, mirrored when the ship is). Only the local player has a HUD map; with the map closed there is nothing (null).</summary>
internal static class MapOverlay
{
    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    internal static object? For(PlayerControl pc)
    {
        if (PlayerControl.LocalPlayer == null || pc.PlayerId != PlayerControl.LocalPlayer.PlayerId) return null;
        var map = MapBehaviour.Instance;
        var ship = ShipStatus.Instance;
        if (map == null || ship == null || !Try(() => map.IsOpen)) return null;
        float scale = Try(() => ship.MapScale);
        if (scale <= 0f) return null;
        float sx = Mathf.Sign(Try(() => ship.transform.localScale.x));
        if (sx == 0f) sx = 1f;
        float[] World(Vector3 local) => new[] { local.x * sx * scale, local.y * scale };
        float[]? here = null;
        var hp = Try(() => map.HerePoint);
        if (hp != null && Try(() => hp.gameObject.activeInHierarchy)) here = World(hp.transform.localPosition);
        var tasks = new List<float[]>();
        var overlay = Try(() => map.taskOverlay);
        if (overlay != null && Try(() => overlay.gameObject.activeInHierarchy) && overlay.data != null)
            foreach (var icon in overlay.data.Values)
                if (icon != null && Try(() => icon.gameObject.activeInHierarchy)) tasks.Add(World(icon.transform.localPosition));
        return new { here, tasks };
    }
}
