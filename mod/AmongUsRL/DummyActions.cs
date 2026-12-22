// Dummy players' actions: vent, sabotage, role abilities and the Spirit Guide message.
//
// The dummies are normal game players, only without a network client (no HUD, mouse or popups). So the mod does for them what the client would do, ALWAYS through the game's own paths:
//   - vent: `PlayerPhysics.RpcEnterVent/RpcExitVent`; who can use the vent and from what distance is up to the game (`Vent.CanUse`).
//   - ability: the role's entry point (`RoleBehaviour.UseAbility`) or the game's command (`CmdCheckShapeshift`); cooldown, target and role are read from the game (`IsCoolingDown`, `FindClosestTarget`).
//   - sabotage: the host's `ShipStatus.UpdateSystem(Sabotage, <player>, <target system>)`, what the host does with a player's request from the game's sabotage map (arguments measured by the `SabotageLog` hook), and `RpcCloseDoorsOfType` for the doors.
//   - Spirit Guide: the game discards messages to whoever has no client (`ClientId: -1`); the mod delivers through the dummy's inbox (SpiritFeed) or, if the target is the local player, through the game's feed.
// Menu choices (target, sabotage, neighbouring vent, images) only count with assistance on, as for the local player. What the game does not allow stays unavailable (can = false).
using System;
using System.Collections.Generic;
using System.Text.Json;
using AmongUs.GameOptions;
using HarmonyLib;
using UnityEngine;

namespace AmongUsRL;

internal static class DummyActs
{
    private static readonly Dictionary<byte, int> VentOf = new();

    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    // Cooldown of the dummies' abilities: the game does not make the roles count down the cooldown of whoever has no HUD, so the mod counts with the ROOM's value (game options).
    private static readonly Dictionary<byte, float> AbilityUntil = new();

    internal static void Reset() { VentOf.Clear(); AbilityUntil.Clear(); }

    private static float CooldownOf(RoleTypes rt)
    {
        var name = rt switch
        {
            RoleTypes.Shapeshifter => FloatOptionNames.ShapeshifterCooldown, RoleTypes.Phantom => FloatOptionNames.PhantomCooldown,
            RoleTypes.GuardianAngel => FloatOptionNames.GuardianAngelCooldown, RoleTypes.Tracker => FloatOptionNames.TrackerCooldown,
            RoleTypes.SpiritGuide => FloatOptionNames.SpiritGuideCooldownSeconds, _ => FloatOptionNames.KillCooldown,
        };
        return Try(() => GameOptionsManager.Instance.CurrentGameOptions.GetFloat(name));
    }

    internal static float AbilityRemaining(PlayerControl pc) => AbilityUntil.TryGetValue(pc.PlayerId, out var until) ? Math.Max(0f, until - Time.time) : 0f;

    private static bool Ready(PlayerControl pc) => !AbilityUntil.TryGetValue(pc.PlayerId, out var until) || Time.time >= until;
    private static void StartCooldown(PlayerControl pc) => AbilityUntil[pc.PlayerId] = Time.time + CooldownOf(pc.Data.RoleType);

    // ---------------------------------------------------------------- vent
    private static IEnumerable<Vent> Vents()
    {
        var s = ShipStatus.Instance;
        if (s == null || s.AllVents == null) yield break;
        foreach (var v in s.AllVents) if (v != null) yield return v;
    }

    private static Vent? VentById(int id) { foreach (var v in Vents()) if (v.Id == id) return v; return null; }

    private static Vent? NearestUsableVent(PlayerControl pc)
    {
        Vent? best = null;
        float bd = float.MaxValue;
        foreach (var v in Vents())
        {
            try
            {
                bool can = false, could = false;
                var d = v.CanUse(pc.Data, out can, out could);
                if (can && d < bd) { bd = d; best = v; }
            }
            catch { }
        }
        return best;
    }

    private static Vent? CurrentVent(PlayerControl pc)
    {
        if (VentOf.TryGetValue(pc.PlayerId, out var id)) { var v = VentById(id); if (v != null) return v; }
        Vent? best = null;
        float bd = 1.5f;
        var p = pc.GetTruePosition();
        foreach (var v in Vents()) { var d = Vector2.Distance(p, (Vector2)v.transform.position); if (d < bd) { bd = d; best = v; } }
        return best;
    }

    private static List<string> VentNeighbors(PlayerControl pc)
    {
        var l = new List<string>();
        var v = CurrentVent(pc);
        if (v == null) return l;
        if (v.Left != null) l.Add("left");
        if (v.Center != null) l.Add("center");
        if (v.Right != null) l.Add("right");
        return l;
    }

    private static void ToggleVent(PlayerControl pc)
    {
        if (Try(() => pc.inVent))
        {
            var cur = CurrentVent(pc);
            if (cur == null) { Acts.WarnOnce("dv-cur", "dummy: inside a vent I could not find"); return; }
            pc.MyPhysics.RpcExitVent(cur.Id);
            VentOf.Remove(pc.PlayerId);
            Plugin.Instance.Log.LogInfo($"[dummies] player_{pc.PlayerId} leaves vent {cur.Id}");
        }
        else
        {
            var v = NearestUsableVent(pc);
            if (v == null) return;
            pc.MyPhysics.RpcEnterVent(v.Id);
            VentOf[pc.PlayerId] = v.Id;
            Plugin.Instance.Log.LogInfo($"[dummies] player_{pc.PlayerId} enters vent {v.Id}");
        }
    }

    private static void VentTo(PlayerControl pc, string dir)
    {
        if (!Try(() => pc.inVent)) return;
        var cur = CurrentVent(pc);
        if (cur == null) return;
        var next = dir == "left" ? cur.Left : dir == "center" ? cur.Center : dir == "right" ? cur.Right : null;
        if (next == null) return;
        pc.MyPhysics.RpcExitVent(cur.Id);
        pc.MyPhysics.RpcEnterVent(next.Id);
        VentOf[pc.PlayerId] = next.Id;
        Plugin.Instance.Log.LogInfo($"[dummies] player_{pc.PlayerId} vent {cur.Id} -> {next.Id} ({dir})");
    }

    // ---------------------------------------------------------------- sabotage
    // How the game's sabotage map sabotages (measured on the Skeld with the SabotageLog hook): `RpcUpdateSystem(SystemTypes.Sabotage, (byte)<target system>)`; the game's sabotage system
    // triggers the rest (lights: Electrical; communications: Comms; reactor: Reactor; oxygen: LifeSupp). The argument is the value of the SystemTypes enum itself, not a constant of ours.
    // Validated on the Skeld (lights, communications, reactor, oxygen); the same mechanism applies to the others (helicopter, seismic, mushrooms), to be validated on the other maps.
    internal static readonly Dictionary<string, SystemTypes> SabotageTargets = new()
    {
        ["lights"] = SystemTypes.Electrical, ["comms"] = SystemTypes.Comms, ["reactor"] = SystemTypes.Reactor, ["oxygen"] = SystemTypes.LifeSupp,
        ["heli"] = SystemTypes.HeliSabotage, ["seismic"] = SystemTypes.Laboratory, ["mushroom"] = SystemTypes.MushroomMixupSabotage,
    };

    private static float SabotageTimer()
    {
        try
        {
            var ship = ShipStatus.Instance;
            if (ship == null || !ship.Systems.TryGetValue(SystemTypes.Sabotage, out var sys)) return 0f;
            var s = sys.TryCast<SabotageSystemType>();
            return s != null ? s.Timer : 0f;
        }
        catch { return 0f; }
    }

    internal static float SabotageTimerValue() => SabotageTimer();

    private static bool SabotageAllowed(PlayerControl pc)
    {
        var info = pc.Data;
        if (info == null || info.IsDead || info.Role == null || !info.Role.IsImpostor) return false;
        if (Acts.SabotageActive() || Acts.DoorsClosed() > 0) return false; // the game blocks in these cases (as for the local player)
        return SabotageTimer() <= 0.01f;                                   // shared sabotage cooldown
    }

    private static List<string> Sabotages()
    {
        var l = new List<string>();
        foreach (var n in Acts.AvailableSabotages()) l.Add(n);
        return l;
    }

    private static void Sabotage(PlayerControl pc, string name)
    {
        if (!SabotageAllowed(pc) || !Sabotages().Contains(name)) return;
        if (name.StartsWith("door_") && int.TryParse(name.AsSpan(5), out var slot))
        {
            var rooms = Acts.DoorRooms();
            if (slot < rooms.Count) ShipStatus.Instance.RpcCloseDoorsOfType(rooms[slot]);
        }
        else if (SabotageTargets.TryGetValue(name, out var sys)) ShipStatus.Instance.UpdateSystem(SystemTypes.Sabotage, pc, (byte)sys); // what the host does with a player's sabotage request (RpcUpdateSystem would send it as the local player)
        Plugin.Instance.Log.LogInfo($"[dummies] player_{pc.PlayerId} sabotages: {name}");
    }

    // ---------------------------------------------------------------- abilities
    private static List<string> LivingOthers(PlayerControl pc)
    {
        var ids = new List<string>();
        foreach (var o in PlayerControl.AllPlayerControls) if (o != null && o.PlayerId != pc.PlayerId && o.Data != null && !o.Data.IsDead) ids.Add($"player_{o.PlayerId}");
        return ids;
    }

    /// <summary>A dummy's Tracker target: the role's `FindClosestTarget` returns empty for whoever has no HUD (measured), so we choose with the same rules as the game:
    /// a player valid for the role (`IsValidTarget`), within the ability's reach (`GetAbilityDistance`) and with no wall in between; the nearest.</summary>
    private static PlayerControl? TrackerTarget(PlayerControl pc, TrackerRole tr)
    {
        PlayerControl? best = null;
        float bd = Try(() => tr.GetAbilityDistance());
        var me = pc.GetTruePosition();
        foreach (var o in PlayerControl.AllPlayerControls)
        {
            if (o == null || o.PlayerId == pc.PlayerId || o.Data == null || o.Data.IsDead) continue;
            if (!Try(() => tr.IsValidTarget(o.Data))) continue;
            var d = Vector2.Distance(me, o.GetTruePosition());
            if (d <= bd && !Try(() => PhysicsHelpers.AnythingBetween(me, o.GetTruePosition(), Constants.ShipAndObjectsMask, false))) { bd = d; best = o; }
        }
        return best;
    }

    private static bool Shifted(PlayerControl pc) => Try(() => pc.shapeshiftTargetPlayerId) is int sid && sid >= 0 && Try(() => pc.shapeshifting);

    /// <summary>Fills in what is valid NOW for a dummy (becomes the mask): vent, sabotage, ability and Spirit Guide image sending. All read from the game.</summary>
    internal static void FillCan(PlayerControl pc, Dictionary<string, object> can)
    {
        var info = pc.Data;
        var role = info?.Role;
        if (info == null || role == null || MeetingHud.Instance != null || ShipStatus.Instance == null) return;
        bool dead = info.IsDead, semantic = AssistTasks.Active;
        var rt = info.RoleType;

        if (!dead && Try(() => role.CanVent))
        {
            bool inVent = Try(() => pc.inVent);
            can["vent"] = inVent || NearestUsableVent(pc) != null;
            if (semantic && inVent) can["vent_to"] = VentNeighbors(pc);
        }
        if (SabotageAllowed(pc))
        {
            if (semantic) can["sabotages"] = Sabotages();   // dummies have no HUD: only the assisted menu choice sabotages, never the button
        }
        switch (rt)
        {
            case RoleTypes.Scientist:
                // Vitals with no screen (RoleViews.cs): `ability` opens and closes them, `close` closes them; while open the dummy stands still and cannot start a task.
                can["ability"] = DummyVitals.IsOpen(pc) || DummyVitals.CanOpen(pc);
                if (DummyVitals.IsOpen(pc)) { can["close"] = true; can["use"] = false; }
                break;
            case RoleTypes.Phantom:
            {
                var ph = Try(() => role.TryCast<PhantomRole>());
                can["ability"] = !dead && ph != null && (ph.IsInvisible || Ready(pc)); // the role's cooldown does not count for whoever has no HUD: the room's applies (CooldownOf)
                break;
            }
            case RoleTypes.GuardianAngel:
            {
                var ga = Try(() => role.TryCast<GuardianAngelRole>());
                can["ability"] = dead && ga != null && !ga.IsCoolingDown && Ready(pc) && Try(() => ga.FindClosestTarget()) != null;
                break;
            }
            case RoleTypes.Tracker:
            {
                var tr = Try(() => role.TryCast<TrackerRole>());
                can["ability"] = !dead && tr != null && Ready(pc) && TrackerTarget(pc, tr) != null;
                break;
            }
            case RoleTypes.Shapeshifter:
                // On the local player the button opens the portrait menu; with no menu, the dummy needs the semantic choice (target) or is shapeshifted and goes back to normal.
                if (!dead && (Shifted(pc) || (semantic && Ready(pc))))
                {
                    can["ability"] = true;
                    if (semantic && !Shifted(pc)) can["targets"] = LivingOthers(pc);
                }
                break;
            case RoleTypes.SpiritGuide:
            {
                var sg = Try(() => role.TryCast<SpiritGuideRole>());
                var near = sg != null && dead && !sg.IsCoolingDown && Ready(pc) ? Try(() => sg.FindClosestTarget()) : null;
                if (semantic && near != null) { can["spirit"] = true; can["targets"] = new List<string> { $"player_{near.PlayerId}" }; }
                break;
            }
        }
    }

    /// <summary>DIAGNOSTICS (read-only): what the player's role says about ability, target and cooldown.</summary>
    internal static object Dump(PlayerControl pc)
    {
        var role = pc.Data?.Role;
        var tr = Try(() => role?.TryCast<TrackerRole>());
        return new
        {
            type = "role_dump", player = $"player_{pc.PlayerId}", role = Try(() => pc.Data.RoleType.ToString()), dead = Try(() => pc.Data.IsDead),
            closest = Try(() => { var c = role?.FindClosestTarget(); return c != null ? (int)c.PlayerId : -1; }),
            judge = Try(() => { var j = role?.TryCast<JudgeRole>(); return j == null ? null : (object)new { min_nonce = (int)JudgeRole.MINIMUM_OVERRULE_NONCE, max_nonce = (int)JudgeRole.MAXIMUM_OVERRULE_NONCE, overruled = (int)j.OverruledPlayerId, nonce = (int)j.OverruleNonce, already = j.HasAlreadyOverruledThisMeeting, has_use = j.HasAnOverruleUse, blocked_by_tasks = j.IsBlockedByTasks(), tasks_remaining = j.TasksRemaining(), task_requirement = j.taskRequirementProportion, initial_tasks = j.initialTaskCount }; }),
            detective = Try(() => { var d = role?.TryCast<DetectiveRole>(); return d == null ? null : (object)new { cooling = d.IsCoolingDown, cooldown_left = d.cooldownSecondsRemaining, interrogate_cooldown = d.interrogateCooldown, closest = d.FindClosestTarget() != null ? (int)d.FindClosestTarget().PlayerId : -1, ability_distance = d.GetAbilityDistance(), closest_body = role.FindClosestBody() != null,
                notes_pages = Try(() => d.notesPageInfos.Count), notes_index = Try(() => d.currentNotesIndex), dead_players = Try(() => d.deadPlayers.Count), current_target = Try(() => d.currentTarget != null ? (int)d.currentTarget.PlayerId : -1),
                ability_info = Try(() => d.abilityInfo != null), meeting_ability_info = Try(() => d.meetingAbilityInfo != null) }; }),
            viper = Try(() => { var v = role?.TryCast<ViperRole>(); return v == null ? null : (object)new { dissolve_max_time = v.dissolveMaxTime }; }),
            scientist = Try(() => { var s = role?.TryCast<ScientistRole>(); return s == null ? null : (object)new { charge = s.currentCharge, battery = s.RoleBatteryCharge, cooldown_option = s.RoleCooldownValue, own_minigame = s.minigame != null, dummy_vitals_open = DummyVitals.IsOpen(pc) }; }),
            pet = new { id = Try(() => pc.Data.DefaultOutfit.PetId), has = Pets.HasPet(pc), can_pet = Try(() => pc.CanPet()), petting = Pets.Petting(pc) },
            tracker = tr == null ? null : new
            {
                cooling = Try(() => tr.IsCoolingDown), delayed = Try(() => tr.IsDelayed), cooldown_left = Try(() => tr.cooldownSecondsRemaining), ability_distance = Try(() => tr.GetAbilityDistance()),
                current_target = Try(() => tr.currentTarget != null ? (int)tr.currentTarget.PlayerId : -1), tracking_active = Try(() => tr.isTrackingActive),
            },
            targets = Targets(pc),
            tracker_options = new { delay = Try(() => GameOptionsManager.Instance.CurrentGameOptions.GetFloat(FloatOptionNames.TrackerDelay)), duration = Try(() => GameOptionsManager.Instance.CurrentGameOptions.GetFloat(FloatOptionNames.TrackerDuration)), cooldown = Try(() => GameOptionsManager.Instance.CurrentGameOptions.GetFloat(FloatOptionNames.TrackerCooldown)) },
            hud = Try(() => { var h = Acts.Hud(); return h == null ? null : (object)new { ability = Btn(h.AbilityButton), ability2 = Btn(h.SecondaryAbilityButton), admin = Btn(h.AdminButton), use = Btn(h.UseButton), pet = Btn(h.PetButton) }; }),
            ready = Ready(pc), pos = new[] { pc.GetTruePosition().x, pc.GetTruePosition().y },
        };
    }

    private static object? Btn(ActionButton? b) => b == null ? null : new { active = b.isActiveAndEnabled, label = Try(() => b.buttonLabelText != null ? b.buttonLabelText.text : null), can_interact = Try(() => b.CanInteract()), cooling = Try(() => b.isCoolingDown) };

    private static object? Btn(AdminButton? b) => b == null ? null : new { active = b.isActiveAndEnabled, useable = Try(() => b.useable) };

    internal static object MapConsoles()
    {
        var l = new List<object>();
        foreach (var m in UnityEngine.Object.FindObjectsOfType<MapConsole>()) l.Add(new { name = m.gameObject.name, pos = new[] { m.transform.position.x, m.transform.position.y }, usable_distance = Try(() => m.UsableDistance) });
        return new { type = "map_consoles", consoles = l };
    }

    /// <summary>DIAGNOSTICS (read-only): the scene's bodies and whether they are visible/active (the Viper's dissolve).</summary>
    internal static object Bodies()
    {
        var l = new List<object>();
        foreach (var b in UnityEngine.Object.FindObjectsOfType<DeadBody>())
        {
            var rs = new List<object>();
            try { foreach (var r in b.bodyRenderers) rs.Add(new { enabled = r.enabled, alpha = r.color.a }); } catch { }
            l.Add(new { parent = (int)b.ParentId, reported = b.Reported, active = b.gameObject.activeInHierarchy, collider = Try(() => b.myCollider.enabled), renderers = rs, blood = Try(() => b.bloodSplatter != null && b.bloodSplatter.enabled), pos = new[] { b.transform.position.x, b.transform.position.y } });
        }
        return new { type = "bodies_dump", bodies = l };
    }

    private static List<object> Targets(PlayerControl pc)
    {
        var l = new List<object>();
        var role = pc.Data?.Role;
        foreach (var o in PlayerControl.AllPlayerControls)
        {
            if (o == null || o.PlayerId == pc.PlayerId || o.Data == null) continue;
            var d = Vector2.Distance(pc.GetTruePosition(), o.GetTruePosition());
            if (d > 3f) continue;
            l.Add(new
            {
                id = (int)o.PlayerId, dist = d, valid = Try(() => role != null && role.IsValidTarget(o.Data)), dead = o.Data.IsDead, role = o.Data.RoleType.ToString(),
                in_vent = Try(() => o.inVent), visible = Try(() => o.Visible), wall = Try(() => PhysicsHelpers.AnythingBetween(pc.GetTruePosition(), o.GetTruePosition(), Constants.ShipAndObjectsMask, false)),
            });
        }
        return l;
    }

    internal static void Apply(PlayerControl pc, JsonElement a, HashSet<string> pressed)
    {
        if (MeetingHud.Instance != null || ShipStatus.Instance == null || pc.Data == null) return;
        var can = Acts.NewCan();
        FillCan(pc, can);
        try
        {
            if (pressed.Contains("vent") && (bool)can["vent"]) ToggleVent(pc);
            if (AssistTasks.Active)
            {
                if (a.TryGetProperty("vent_to", out var vt) && vt.ValueKind == JsonValueKind.String) VentTo(pc, vt.GetString() ?? "");
                if (a.TryGetProperty("sabotage", out var sb) && sb.ValueKind == JsonValueKind.String) Sabotage(pc, sb.GetString() ?? "");
            }
            string target = a.TryGetProperty("target", out var t) && t.ValueKind == JsonValueKind.String ? t.GetString() ?? "" : "";
            if (pressed.Contains("close") && (bool)can["close"]) DummyVitals.Close(pc);
            else if (pressed.Contains("ability") && (bool)can["ability"]) Ability(pc, target);
            if (AssistTasks.Active && a.TryGetProperty("images", out var im) && im.ValueKind == JsonValueKind.Array && (bool)can["spirit"]) SendSpirit(pc, im);
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[dummies] action of player_{pc.PlayerId} failed: {e.Message}"); }
    }

    private static void Ability(PlayerControl pc, string target)
    {
        var role = pc.Data.Role;
        switch (pc.Data.RoleType)
        {
            case RoleTypes.Phantom:
            {
                var ph = role.TryCast<PhantomRole>()!;
                // The game's own commands (what the button calls): `CmdCheckVanish(room duration)` and `CmdCheckAppear`. The role of whoever has no HUD does not count the cooldown.
                if (ph.IsInvisible || pc.shouldAppearInvisible) pc.CmdCheckAppear(true);
                else
                {
                    pc.CmdCheckVanish(Try(() => GameOptionsManager.Instance.CurrentGameOptions.GetFloat(FloatOptionNames.PhantomDuration)));
                    StartCooldown(pc);
                }
                break;
            }
            case RoleTypes.GuardianAngel:
            {
                var ga = role.TryCast<GuardianAngelRole>()!;
                var tgt = ga.FindClosestTarget(); // the game's target: the nearest
                if (tgt != null) { pc.CmdCheckProtect(tgt); StartCooldown(pc); }
                break;
            }
            case RoleTypes.Tracker:
            {
                var tr = role.TryCast<TrackerRole>()!;
                var tgt = TrackerTarget(pc, tr);
                // When the local player uses the ability, the game calls `StartPlayerTracking(target, 1)` (measured; the 1 matches the room's TrackerDelay). The role's `UseAbility` does not track for whoever has no HUD.
                if (tgt != null)
                {
                    int delay = (int)Try(() => GameOptionsManager.Instance.CurrentGameOptions.GetFloat(FloatOptionNames.TrackerDelay));
                    pc.StartPlayerTracking(tgt, delay);
                    StartCooldown(pc);
                }
                break;
            }
            case RoleTypes.Scientist:
                DummyVitals.Toggle(pc);
                return;
            case RoleTypes.Shapeshifter:
                if (Shifted(pc)) pc.CmdCheckRevertShapeshift(true);
                else if (target.StartsWith("player_") && Ticker.FindPlayerById(target) is { } tp && tp.PlayerId != pc.PlayerId) { pc.CmdCheckShapeshift(tp, true); StartCooldown(pc); }
                break;
        }
        Plugin.Instance.Log.LogInfo($"[dummies] player_{pc.PlayerId} ({pc.Data.RoleType}) uses the ability");
    }

    // ---------------------------------------------------------------- Spirit Guide
    /// <summary>Sends a message of up to 3 images (indices of the game's set) to the nearest player, as the panel does. Valid for the local player (semantic choice) and for dummies.</summary>
    internal static void SendSpirit(PlayerControl pc, JsonElement images)
    {
        var sg = Try(() => pc.Data.Role.TryCast<SpiritGuideRole>());
        if (sg == null || sg.IsCoolingDown) return;
        var pool = ShipStatus.Instance.GetSocialMediumSpriteList();
        int n = pool != null ? pool.Count : 0;
        var ids = new List<int>();
        foreach (var e in images.EnumerateArray())
        {
            int i = e.GetInt32();
            if (i >= 0 && i < n && ids.Count < 3) ids.Add(i);
        }
        var target = sg.FindClosestTarget();
        if (ids.Count == 0 || target == null) return;
        SpiritFeed.Deliver(pc, target, ids);
        StartCooldown(pc); // room cooldown (SpiritGuideCooldownSeconds); the role does not count the cooldown of whoever has no HUD
        if (pc.AmOwner && !pc.isDummy) { try { sg.SetCooldown(); } catch (Exception e) { Plugin.Instance.Log.LogWarning($"[spirit] SetCooldown failed: {e.Message}"); } } // the local player uses the role's own cooldown
    }
}

/// <summary>DIAGNOSTICS (read-only): logs the `RpcUpdateSystem` calls (what the game's sabotage map sends), to measure each sabotage's arguments.</summary>
internal static class SabotageLog
{
    internal static readonly List<object> Calls = new();

    internal static void Add(string via, SystemTypes sys, object amount)
    {
        Calls.Add(new { via, system = sys.ToString(), amount = amount?.ToString(), time = Time.time });
        if (Calls.Count > 64) Calls.RemoveAt(0);
        Plugin.Instance.Log.LogInfo($"[sabotage] {via}({sys}, {amount})");
    }
}

[HarmonyPatch(typeof(ShipStatus), nameof(ShipStatus.RpcUpdateSystem), new[] { typeof(SystemTypes), typeof(byte) })]
internal static class SabotageLogRpcByte { public static void Prefix(SystemTypes __0, byte __1) => SabotageLog.Add("RpcUpdateSystem(byte)", __0, __1); }

[HarmonyPatch(typeof(ShipStatus), nameof(ShipStatus.UpdateSystem), new[] { typeof(SystemTypes), typeof(PlayerControl), typeof(byte) })]
internal static class SabotageLogUpdate { public static void Prefix(SystemTypes __0, PlayerControl __1, byte __2) => SabotageLog.Add($"UpdateSystem(player_{(__1 != null ? __1.PlayerId : 255)})", __0, __2); }

[HarmonyPatch(typeof(ShipStatus), nameof(ShipStatus.RpcUpdateSystem), new[] { typeof(SystemTypes), typeof(Hazel.MessageWriter) })]
internal static class SabotageLogRpcWriter { public static void Prefix(SystemTypes __0) => SabotageLog.Add("RpcUpdateSystem(writer)", __0, "<MessageWriter>"); }

/// <summary>DIAGNOSTICS (read-only): logs when the game starts tracking someone (what the Tracker's ability calls), so the dummies make the same call.</summary>
[HarmonyPatch(typeof(PlayerControl), nameof(PlayerControl.StartPlayerTracking))]
internal static class TrackLog
{
    public static void Prefix(PlayerControl __instance, PlayerControl __0, int __1)
        => Plugin.Instance.Log.LogInfo($"[tracker] StartPlayerTracking: player_{__instance.PlayerId} tracks player_{(__0 != null ? __0.PlayerId : 255)} (arg2={__1}) local={__instance.AmOwner && !__instance.isDummy} target: id={(__0 != null ? __0.PlayerId : 255)} colour={(__0 != null ? __0.Data.DefaultOutfit.ColorId : -1)} netId={(__0 != null ? __0.NetId : 0)}");
}
