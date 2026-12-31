// Action space of amongus_v1 applied to the game.
//
// Principle (a project rule): the game is the original and the mod only presses, through the game's own paths, what a player would press.
//   - HUD buttons: ActionButton.DoClick(), the same code as the click/key. The game validates reach, cooldown and role.
//   - SEMANTIC menu choices (target, sabotage, neighbouring vent): only with assistance on (AssistTasks.Active);
//     at the "human" level they would be mouse clicks, done by the virtual mouse (VirtualMouse.cs): `can.mouse` is true only with a UI open.
//   - Chat text: the text field and the sending of the game's own chat.
// What cannot be done faithfully stays unavailable (can = false) and is logged once.
using System;
using System.Collections.Generic;
using System.Text.Json;
using AmongUs.GameOptions;
using UnityEngine;

namespace AmongUsRL;

internal static class Acts
{
    /// <summary>The game's HUD, or null if it does not exist (menu, lobby). NEVER use `HudManager.Instance` directly: that singleton creates an empty
    /// object when it does not exist, which throws NullReferenceException on every frame in the menu and disturbs the game.</summary>
    internal static HudManager? Hud() => DestroyableSingleton<HudManager>.InstanceExists ? DestroyableSingleton<HudManager>.Instance : null;

    // Same order as protocol.BUTTONS (Python sends names; the order here only defines the order of application within the step).
    private static readonly string[] ApplyOrder = { "close", "map", "sabotage", "use", "report", "kill", "vent", "ability", "ability2", "pet", "admin" };
    private static readonly HashSet<string> Warned = new();

    internal static void WarnOnce(string key, string msg)
    {
        if (Warned.Add(key)) Plugin.Instance.Log.LogWarning($"[action] {msg}");
    }

    private static T? Try<T>(Func<T> f)
    {
        try { return f(); } catch { return default; }
    }

    internal static bool MapOpen() => Try(() => MapBehaviour.Instance != null && (MapBehaviour.Instance.IsOpen || MapBehaviour.Instance.IsOpenStopped));

    // Map diagnostics (for the test report): what the game says about it right now.
    internal static string MapInfo()
    {
        var m = MapBehaviour.Instance;
        if (m == null) return "MapBehaviour.Instance=null";
        return $"IsOpen={Try(() => m.IsOpen)} IsOpenStopped={Try(() => m.IsOpenStopped)} activeSelf={Try(() => m.gameObject.activeSelf)} infectedOverlay={(Try(() => m.infectedOverlay) != null)} minigame={(Minigame.Instance != null)}";
    }

    // Sabotage: button enabled and off cooldown (shared), no sabotage in progress and no closed doors (the game itself blocks in those cases).
    private static bool SabotageAllowed(HudManager hud)
    {
        return SabotageMapReachable(hud) && !Try(() => hud.SabotageButton.isCoolingDown) && SystemsReady();
    }

    // Dead players do not open the sabotage map (the button shows, but the game does not open it): the mask does not promise this action to the Impostor Ghost.
    private static bool SabotageMapReachable(HudManager hud) => !Try(() => PlayerControl.LocalPlayer.Data.IsDead) && Usable(hud.SabotageButton);

    // The game's rule for the lights, the reactor... (`InfectedOverlay.CanUseSabotage`): none in progress, the cooldown of the sabotage SYSTEM over (separate from the HUD button's), every door open.
    private static bool SystemsReady() => !SabotageActive() && DummyActs.SabotageTimerValue() <= 0.01f && DoorsClosed() == 0;

    /// <summary>What the game's sabotage map would accept now, for any impostor (measured in the map, `sabotage_probe`): the doors of a room, when no sabotage is in progress
    /// (`InfectedOverlay.CanUseDoors`) and that room's own timer is over (30 s from the moment they shut), even with other doors shut or in the cooldown of the other sabotages; and those by `SystemsReady`.</summary>
    internal static List<string> SabotagesNow()
    {
        var now = new List<string>();
        if (SabotageActive()) return now;
        bool systems = SystemsReady();
        var rooms = DoorRooms();
        foreach (var name in AvailableSabotages())
            if (DoorSlot(name) is int slot ? slot < rooms.Count && DoorTimer(rooms[slot]) <= 0f : systems) now.Add(name);
        return now;
    }

    private static int? DoorSlot(string name) => name.StartsWith("door_") && int.TryParse(name.AsSpan(5), out var slot) ? slot : null;

    /// <summary>Is an ability effect in progress (the player can undo it or the panel is open)? In that case the button's "cooldown" is the effect's duration and pressing is valid.</summary>
    private static bool EffectActive(PlayerControl me)
    {
        try
        {
            if (Minigame.Instance != null) return true; // ability panel/menu open (Spirit Guide, Shapeshifter...)
            return me.inVent || me.shapeshifting || me.isTrackingPlayer || me.shouldAppearInvisible || me.PhantomFadeActive;
        }
        catch { return false; }
    }

    private static bool SpiritGuideCooling(PlayerControl me)
    {
        try
        {
            var sg = me.Data.Role?.TryCast<SpiritGuideRole>();
            return sg != null && Minigame.Instance?.TryCast<SpiritGuidePanelMinigame>() == null && sg.IsCoolingDown;
        }
        catch { return false; }
    }

    private static bool Usable(ActionButton? b) => b != null && b.isActiveAndEnabled && Try(() => b.CanInteract());

    // ------------------------------------------------------------------ what is valid now (becomes the environment's mask)
    internal static Dictionary<string, object> LocalCan(PlayerControl me)
    {
        var hud = Acts.Hud();
        var can = EmptyCan();
        if (hud == null) return can;
        var inVent = Try(() => me.inVent);
        can["use"] = hud.UseButton != null && hud.UseButton.isActiveAndEnabled && hud.UseButton.currentTarget != null;
        can["kill"] = hud.KillButton != null && hud.KillButton.isActiveAndEnabled && hud.KillButton.currentTarget != null && !hud.KillButton.isCoolingDown;
        can["report"] = hud.ReportButton != null && hud.ReportButton.isActiveAndEnabled && hud.ReportButton.CanInteract();
        can["vent"] = inVent || (hud.ImpostorVentButton != null && hud.ImpostorVentButton.isActiveAndEnabled && hud.ImpostorVentButton.currentTarget != null);
        can["sabotage"] = SabotageAllowed(hud);
        // Cooldown: the HUD button also shows the effect's DURATION (Shapeshifter shapeshifted, Phantom invisible, Tracker tracking, Engineer in a vent), and pressing again undoes the effect.
        // So it only counts as "on cooldown" when there is no active effect (EffectActive).
        can["ability"] = Usable(hud.AbilityButton) && !(Try(() => hud.AbilityButton.isCoolingDown) && !EffectActive(me));
        // Spirit Guide (ghost): with the panel closed, the button does nothing during the cooldown; the game only really enables it after it.
        if ((bool)can["ability"] && SpiritGuideCooling(me)) can["ability"] = false;
        can["ability2"] = Usable(hud.SecondaryAbilityButton) && !(Try(() => hud.SecondaryAbilityButton.isCoolingDown) && !EffectActive(me));
        can["pet"] = hud.PetButton != null && hud.PetButton.isActiveAndEnabled && Try(() => me.CanPet());
        can["map"] = hud.MapButton != null && hud.MapButton.isActiveAndEnabled;
        can["admin"] = hud.AdminButton != null && hud.AdminButton.isActiveAndEnabled && Try(() => hud.AdminButton.useable);
        can["close"] = Minigame.Instance != null || MapOpen() || (hud.Chat != null && hud.Chat.IsOpenOrOpening);
        can["mouse"] = VMouse.UiOpen(); // virtual mouse (VirtualMouse.cs): valid with a UI open
        can["chat"] = ChatAvailable(hud);
        if (AssistTasks.Active) AddSemanticCan(me, hud, can);
        return can;
    }

    // Dummies (no HUD): only what the game logic allows without an interface; the rest is unavailable.
    internal static Dictionary<string, object> DummyCan(PlayerControl pc, bool kill, bool report, bool use = false)
    {
        var can = EmptyCan();
        can["kill"] = kill;
        can["report"] = report;
        can["use"] = use;   // near the console of a pending task (game rule); the dummy stays busy for the task's duration (NpcTasks)
        can["chat"] = pc.Data != null && Acts.Hud() != null && ChatAvailable(Acts.Hud());
        if (AssistTasks.Active && AssistTasks.MeetingAssist) { AddVoteCan(pc, can); if (Ticker.JudgeCanOverrule(pc)) can["ability"] = true; } // Judge: `ability` + `target` overrules the vote
        DummyActs.FillCan(pc, can); // the dummy's vent, sabotage, ability and Spirit Guide (read from the game)
        return can;
    }

    private static Dictionary<string, object> EmptyCan() => new()
    {
        ["use"] = false, ["report"] = false, ["kill"] = false, ["vent"] = false, ["sabotage"] = false, ["ability"] = false,
        ["ability2"] = false, ["pet"] = false, ["map"] = false, ["admin"] = false, ["close"] = false, ["mouse"] = false, ["chat"] = false,
        ["targets"] = Array.Empty<string>(), ["skip"] = false, ["sabotages"] = Array.Empty<string>(), ["vent_to"] = Array.Empty<string>(),
        ["spirit"] = false, // Spirit Guide: semantic choice of the message's images (the `images` part of the action)
    };

    /// <summary>A mask with everything unavailable (filled in by DummyActs.FillCan).</summary>
    internal static Dictionary<string, object> NewCan() => EmptyCan();

    // Chat only exists where the game shows its button (lobby, meetings; ghosts talk among themselves).
    private static bool ChatAvailable(HudManager hud)
    {
        var chat = hud.Chat;
        if (chat == null) return false;
        return Try(() => chat.chatButton != null && chat.chatButton.gameObject.activeInHierarchy);
    }

    private static void AddVoteCan(PlayerControl pc, Dictionary<string, object> can)
    {
        var m = MeetingHud.Instance;
        if (m == null || pc.Data == null || pc.Data.IsDead || m.state != MeetingHud.MeetingStates.NotVoted && m.state != MeetingHud.MeetingStates.Voted) return;
        var ids = new List<string>();
        foreach (var o in PlayerControl.AllPlayerControls) if (o.Data != null && !o.Data.IsDead) ids.Add($"player_{o.PlayerId}");
        can["targets"] = ids;
        can["skip"] = true;
    }

    private static void AddSemanticCan(PlayerControl me, HudManager hud, Dictionary<string, object> can)
    {
        if (AssistTasks.MeetingAssist) { AddVoteCan(me, can); if (Ticker.JudgeCanOverrule(me)) can["ability"] = true; } // Judge: `ability` + `target` overrules the vote
        var ids = (can["targets"] as List<string>) ?? new List<string>();
        // Ability that picks a player in a menu (today only the Shapeshifter).
        if ((bool)can["ability"] && Try(() => me.Data.RoleType) == RoleTypes.Shapeshifter && MeetingHud.Instance == null)
        {
            foreach (var o in PlayerControl.AllPlayerControls) if (o.PlayerId != me.PlayerId && o.Data != null && !o.Data.IsDead) ids.Add($"player_{o.PlayerId}");
            can["targets"] = ids;
        }
        if (SabotageMapReachable(hud)) can["sabotages"] = SabotagesNow();   // not only when the button is ready: the doors do not wait for the sabotage cooldown
        // The Spirit Guide (ghost) can choose the images without the panel: valid with the cooldown ready and a living player nearby (the game's target is the nearest).
        var sg = Try(() => me.Data.Role?.TryCast<SpiritGuideRole>());
        if (sg != null && Try(() => me.Data.IsDead) && !Try(() => sg.IsCoolingDown) && MeetingHud.Instance == null)
        {
            var near = Try(() => sg.FindClosestTarget());
            if (near != null) { can["spirit"] = true; can["targets"] = new List<string> { $"player_{near.PlayerId}" }; }
        }
        if (Try(() => me.inVent))
        {
            var v = Vent.currentVent;
            var to = new List<string>();
            if (v != null)
            {
                if (v.Left != null) to.Add("left");
                if (v.Center != null) to.Add("center");
                if (v.Right != null) to.Add("right");
            }
            can["vent_to"] = to;
        }
    }

    // Sabotages of the current map = systems the ship has; doors = one per room with a door, in the game's order (slots door_0...).
    internal static List<string> AvailableSabotages()
    {
        var list = new List<string>();
        var ship = ShipStatus.Instance;
        if (ship == null || ship.Systems == null) return list;
        bool Has(SystemTypes t) => Try(() => ship.Systems.ContainsKey(t));
        if (Has(SystemTypes.Electrical)) list.Add("lights");
        if (Has(SystemTypes.Comms)) list.Add("comms");
        if (Has(SystemTypes.Reactor)) list.Add("reactor");
        if (Has(SystemTypes.LifeSupp)) list.Add("oxygen");
        if (Has(SystemTypes.HeliSabotage)) list.Add("heli");
        if (Has(SystemTypes.Laboratory) && ship.Type == ShipStatus.MapType.Pb) list.Add("seismic");
        if (Has(SystemTypes.MushroomMixupSabotage)) list.Add("mushroom");
        for (int i = 0; i < DoorRooms().Count && i < 16; i++) list.Add($"door_{i}");
        return list;
    }

    // Is any sabotage active now (lights, communications, reactor, oxygen...)? Read from the game's own sabotage system.
    internal static bool SabotageActive()
    {
        try
        {
            var ship = ShipStatus.Instance;
            if (ship == null || ship.Systems == null) return false;
            if (!ship.Systems.TryGetValue(SystemTypes.Sabotage, out var sys)) return false;
            var s = sys.TryCast<SabotageSystemType>();
            return s != null && s.AnyActive;
        }
        catch { return false; }
    }

    // How many doors are closed now (door sabotage).
    internal static int DoorsClosed()
    {
        try
        {
            var ship = ShipStatus.Instance;
            if (ship == null || ship.AllDoors == null) return 0;
            int n = 0;
            foreach (var d in ship.AllDoors) if (!d.IsOpen) n++;
            return n;
        }
        catch { return 0; }
    }

    /// <summary>How much is left until the doors of a room can be shut again, as a fraction (the game's own timer, per room; 0 = now). Doors that the game opens by itself and doors that players open are two systems.</summary>
    internal static float DoorTimer(SystemTypes room)
    {
        try
        {
            var ship = ShipStatus.Instance;
            if (ship == null || ship.Systems == null || !ship.Systems.TryGetValue(SystemTypes.Doors, out var sys)) return 0f;
            var auto = sys.TryCast<AutoDoorsSystemType>();
            if (auto != null) return auto.GetTimer(room);
            var manual = sys.TryCast<DoorsSystemType>();
            return manual != null ? manual.GetTimer(room) : 0f;
        }
        catch { return 0f; }
    }

    internal static List<SystemTypes> DoorRooms()
    {
        var rooms = new List<SystemTypes>();
        var ship = ShipStatus.Instance;
        if (ship == null || ship.AllDoors == null) return rooms;
        try { foreach (var d in ship.AllDoors) if (!rooms.Contains(d.Room)) rooms.Add(d.Room); } catch { }
        return rooms;
    }

    // ------------------------------------------------------------------ apply
    internal static void ApplyLocal(PlayerControl me, JsonElement a)
    {
        var pressed = Pressed(a);
        var hud = Acts.Hud();
        if (hud != null)
            foreach (var name in ApplyOrder)
                if (pressed.Contains(name)) Press(me, hud, name);
        if (a.TryGetProperty("mouse", out var mouse) && mouse.ValueKind == JsonValueKind.Object)
        {
            var ev = mouse.TryGetProperty("event", out var e) ? e.GetString() ?? "none" : "none";
            if (ev != "none" && (VMouse.UiOpen() || ev == "move"))
                VMouse.Apply(ev, mouse.TryGetProperty("x", out var mx) ? mx.GetSingle() : 0.5f, mouse.TryGetProperty("y", out var my) ? my.GetSingle() : 0.5f);
        }
        if (a.TryGetProperty("chat", out var chat) && chat.ValueKind == JsonValueKind.String) SendChat(me, chat.GetString() ?? "");
        if (AssistTasks.Active) ApplySemantic(me, a, pressed);
    }

    internal static void ApplyDummy(PlayerControl pc, JsonElement a)
    {
        var pressed = Pressed(a);
        foreach (var name in pressed)
            if (name != "kill" && name != "report" && name != "use" && name != "vent" && name != "ability" && name != "close")
                WarnOnce("dummy-" + name, $"button '{name}' does not exist for dummy players (no HUD)");
        DummyActs.Apply(pc, a, pressed);
        if (a.TryGetProperty("chat", out var chat) && chat.ValueKind == JsonValueKind.String) SendChat(pc, chat.GetString() ?? "");
        if (AssistTasks.Active && a.TryGetProperty("target", out var t) && t.ValueKind == JsonValueKind.String && MeetingHud.Instance != null)
        {
            // A dummy Judge overrules with `ability` + `target` (assisted meetings), like the local player; otherwise `target` is the vote.
            if (AssistTasks.MeetingAssist && pressed.Contains("ability") && Ticker.JudgeCanOverrule(pc)) Ticker.Overrule(pc, t.GetString() ?? "");
            else Ticker.CastVote(pc, t.GetString() ?? "skip");
        }
    }

    private static HashSet<string> Pressed(JsonElement a)
    {
        var set = new HashSet<string>();
        if (a.TryGetProperty("buttons", out var b) && b.ValueKind == JsonValueKind.Array)
            foreach (var e in b.EnumerateArray()) { var s = e.GetString(); if (!string.IsNullOrEmpty(s)) set.Add(s); }
        return set;
    }

    private static void Press(PlayerControl me, HudManager hud, string name)
    {
        try
        {
            var can = LocalCan(me); // the game decides: an invalid button = does nothing
            if (!(bool)can[name]) return;
            switch (name)
            {
                case "close": WatchMap(); CloseTopWindow(hud); break;
                case "map": hud.ToggleMapVisible(new MapOptions { Mode = MapOptions.Modes.Normal }); WatchMap(); Plugin.Instance.Log.LogInfo($"[action] map: {MapInfo()}"); break;
                case "sabotage": WatchMap(); OpenSabotageMap(me, hud); Plugin.Instance.Log.LogInfo($"[action] sabotage (button): CanInteract={Try(() => hud.SabotageButton.CanInteract())} cooling={Try(() => hud.SabotageButton.isCoolingDown)} {MapInfo()}"); break;
                case "use": me.UseClosest(); break;
                case "report": hud.ReportButton.DoClick(); break;
                case "kill": hud.KillButton.DoClick(); break;
                case "vent":
                    // Inside the vent the button has no target (currentTarget) and DoClick does nothing; the button calls Vent.Use() of the current vent (exit).
                    if (Try(() => me.inVent) && Vent.currentVent != null) Vent.currentVent.Use();
                    else hud.ImpostorVentButton.DoClick();
                    break;
                case "ability": hud.AbilityButton.DoClick(); break;
                case "ability2": hud.SecondaryAbilityButton.DoClick(); break;
                case "pet": hud.PetButton.DoClick(); break;
                case "admin": hud.AdminButton.DoClick(); break;
            }
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[action] button '{name}' failed: {e.Message}"); }
    }

    private static void CloseTopWindow(HudManager hud)
    {
        if (Minigame.Instance != null) Minigame.Instance.Close();
        else if (MapOpen()) MapBehaviour.Instance.Close();
        else if (hud.Chat != null && hud.Chat.IsOpenOrOpening) hud.Chat.Close();
    }

    // Chat: the local player uses the game's own free text field; the dummies (no HUD) send the message through the RPC the chat uses.
    private static void SendChat(PlayerControl pc, string text)
    {
        text = text.Trim();
        if (text.Length == 0) return;
        if (text.Length > 100) text = text.Substring(0, 100);
        try
        {
            var hud = Acts.Hud();
            if (hud == null || !ChatAvailable(hud)) return; // the game does not accept chat now
            if (pc.AmOwner && !pc.isDummy && hud.Chat != null && hud.Chat.freeChatField != null)
            {
                var chat = hud.Chat;
                chat.freeChatField.textArea.SetText(text, "");
                chat.SendFreeChat();
                // What the game's send (ChatController.SendChat) does after delivering a message: empty the text field and restart the send-rate timer.
                chat.freeChatField.Clear();
                chat.timeSinceLastMessage = 0f;
            }
            else pc.RpcSendChat(text);
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[action] chat failed: {e.Message}"); }
    }

    // ------------------------------------------------------------------ semantic menu choices (only with assistance)
    private static void ApplySemantic(PlayerControl me, JsonElement a, HashSet<string> pressed)
    {
        try
        {
            if (a.TryGetProperty("target", out var t) && t.ValueKind == JsonValueKind.String)
            {
                var target = t.GetString() ?? "";
                if (MeetingHud.Instance != null)
                {
                    if (AssistTasks.MeetingAssist)
                    {
                        if (pressed.Contains("ability") && Ticker.JudgeCanOverrule(me)) Ticker.Overrule(me, target);
                        else Ticker.CastVote(me, target);
                    }
                }
                else if (pressed.Contains("ability") && Try(() => me.Data.RoleType) == RoleTypes.Shapeshifter && target.StartsWith("player_"))
                {
                    var tp = Ticker.FindPlayerById(target);
                    if (tp != null && tp.PlayerId != me.PlayerId) me.CmdCheckShapeshift(tp, true); // like picking the portrait in the Shapeshifter menu
                }
                else WarnOnce("target-" + Try(() => me.Data.RoleType), $"target choice not supported yet for the role {Try(() => me.Data.RoleType)}");
            }
            if (a.TryGetProperty("sabotage", out var s) && s.ValueKind == JsonValueKind.String) Sabotage(me, s.GetString() ?? "");
            if (a.TryGetProperty("images", out var im) && im.ValueKind == JsonValueKind.Array && (bool)LocalCan(me)["spirit"]) DummyActs.SendSpirit(me, im);
            if (a.TryGetProperty("vent_to", out var v) && v.ValueKind == JsonValueKind.String) VentTo(me, v.GetString() ?? "");
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[action] semantic choice failed: {e.Message}"); }
    }

    // Chosen sabotage: like a human, opens the sabotage map and "clicks" the icon, which calls MapRoom.SabotageX() (the overlay is only
    // initialised with the map open; calling the method earlier gives NullReferenceException). Doors do not depend on the map: RpcCloseDoorsOfType.
    private static string? _pendingSabotage;
    private static int _pendingTicks;

    private static void Sabotage(PlayerControl me, string name)
    {
        var hud = Acts.Hud();
        if (hud == null || !SabotageMapReachable(hud) || !SabotagesNow().Contains(name)) return;
        if (name.StartsWith("door_") && int.TryParse(name.AsSpan(5), out var slot))
        {
            var rooms = DoorRooms();
            if (slot < rooms.Count) ShipStatus.Instance.RpcCloseDoorsOfType(rooms[slot]);
            Plugin.Instance.Log.LogInfo($"[action] sabotage: {name} ({(slot < rooms.Count ? rooms[slot].ToString() : "?")})");
            return;
        }
        _pendingSabotage = name;
        _pendingTicks = 90; // 3 s of game time for the map to open
        if (!MapOpen()) OpenSabotageMap(me, hud);
    }

    // Observer (diagnostics): after map/sabotage/close, logs when the map opens or closes (the animation takes a few ticks).
    private static int _watchTicks;
    private static bool _watchOpen;
    internal static void WatchMap() { _watchTicks = 150; _watchOpen = MapOpen(); }

    // The sabotage button opens the sabotage map; the Impostor Ghost (dead player) does not receive the button click, so it uses the HUD method the button calls.
    private static void OpenSabotageMap(PlayerControl me, HudManager hud)
    {
        if (Try(() => me.Data.IsDead)) hud.ToggleMapVisible(new MapOptions { Mode = MapOptions.Modes.Sabotage });
        else hud.SabotageButton.DoClick();
    }

    // Called on every physics tick of the local player (MovePatch).
    internal static void OnFixedTick()
    {
        if (_watchTicks > 0)
        {
            _watchTicks--;
            var open = MapOpen();
            if (open != _watchOpen) { _watchOpen = open; Plugin.Instance.Log.LogInfo($"[action] map {(open ? "opened" : "closed")} ({150 - _watchTicks} ticks later)"); }
        }
        if (_pendingSabotage == null) return;
        try
        {
            if (--_pendingTicks <= 0) { WarnOnce("sab-timeout", $"sabotage '{_pendingSabotage}': the map did not open in time ({MapInfo()})"); _pendingSabotage = null; return; }
            if (!MapOpen()) return;
            var overlay = MapBehaviour.Instance.infectedOverlay;
            MapRoom? room = null;
            if (overlay != null && overlay.rooms != null) foreach (var r in overlay.rooms) { if (r != null) { room = r; break; } }
            if (room == null) { WarnOnce("sab-room", $"sabotage: no MapRoom in the open map ({MapInfo()})"); _pendingSabotage = null; return; }
            var name = _pendingSabotage;
            _pendingSabotage = null;
            switch (name)
            {
                case "lights": room.SabotageLights(); break;
                case "comms": room.SabotageComms(); break;
                case "reactor": room.SabotageReactor(); break;
                case "oxygen": room.SabotageOxygen(); break;
                case "heli": room.SabotageHeli(); break;
                case "seismic": room.SabotageSeismic(); break;
                case "mushroom": room.SabotageMushroomMixup(); break;
            }
            Plugin.Instance.Log.LogInfo($"[action] sabotage: {name}");
            if (MapOpen()) MapBehaviour.Instance.Close();
        }
        catch (Exception e) { _pendingSabotage = null; Plugin.Instance.Log.LogWarning($"[action] sabotage failed: {e}"); }
    }

    private static void VentTo(PlayerControl me, string dir)
    {
        if (!Try(() => me.inVent)) { WarnOnce("ventto-out", "vent_to: the player is not inside a vent"); return; }
        var v = Vent.currentVent;
        if (v == null) { WarnOnce("ventto-null", "vent_to: no current vent (Vent.currentVent)"); return; }
        var from = v.Id;
        switch (dir)
        {
            case "left": if (v.Left != null) v.ClickLeft(); break;
            case "center": if (v.Center != null) v.ClickCenter(); break;
            case "right": if (v.Right != null) v.ClickRight(); break;
        }
        Plugin.Instance.Log.LogInfo($"[action] vent_to {dir}: vent {from} -> clicked (current now: {Try(() => Vent.currentVent != null ? (int)Vent.currentVent.Id : -1)})");
    }
}

/// <summary>Recent messages of the game's chat (so Python can read the text, in `state.chat` and in `infos`).</summary>
internal static class ChatLog
{
    private const int Keep = 8;
    private static readonly List<object> Items = new();

    internal static void Add(string from, string text, int tick, bool dead)
    {
        Items.Add(new { from, text, tick, dead });
        if (Items.Count > Keep) Items.RemoveAt(0);
    }

    internal static void Clear() => Items.Clear();
    internal static object[] Recent() => Items.ToArray();
}

[HarmonyLib.HarmonyPatch(typeof(ChatController), nameof(ChatController.AddChat))]
internal static class ChatLogPatch
{
    public static void Postfix(PlayerControl sourcePlayer, string chatText)
    {
        try { if (sourcePlayer != null) ChatLog.Add($"player_{sourcePlayer.PlayerId}", chatText, Ticker.StepCount, sourcePlayer.Data != null && sourcePlayer.Data.IsDead); }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[chat] could not record the message: {e.Message}"); }
    }
}
