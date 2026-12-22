// Game facts for the environment's optional rewards and its debug mode. They are HIDDEN information: the environment never puts them in an agent's observation.
//   kills, failed_kills   who killed whom (and kills that a Guardian Angel's protection blocked, with the Guardian Angel's id)
//   meeting.body          the body a meeting was called for (-1 = the emergency button)
//   sabotage_info.by      who started the active sabotage
//   room_options          the room options that decide what the players are told (task bar mode, Confirm Ejects)
//   interrogations        the Detective's interrogations (who interrogated whom)
//   spirit_messages       the Spirit Guide's messages (who sent one to whom)
//   dissolves             the Viper's victims whose bodies dissolved before anyone reported them
//   noisemaker_alerts     the Noisemaker's death alerts (the game's own alert going off)
// READ-ONLY: Harmony prefixes and postfixes on the game's own methods record what the game did. None of them skips, changes or adds anything to the game.
using System;
using System.Collections.Generic;
using AmongUs.GameOptions;
using HarmonyLib;
using UnityEngine;

namespace AmongUsRL;

internal static class RewardFacts
{
    private const int Keep = 64;                                  // a match has at most 14 kills; failed kills are bounded by the kill cooldown
    private static readonly List<object> KillList = new();
    private static readonly List<object> FailedList = new();
    private static readonly List<object> InterrogateList = new();
    private static readonly List<object> SpiritList = new();
    private static readonly List<object> DissolveList = new();
    private static readonly HashSet<int> Dissolved = new();       // victims already recorded (a body dissolves once)
    private static readonly List<object> AlertList = new();
    private static int _suspect = -1;                             // the Detective's target when it interrogates, read before the game runs Interrogate
    private static int _guardian = -1;                            // the victim's Guardian Angel, read before the game resolves the kill
    private static bool _victimWasDead;
    private static int _sabotageCandidate = -1;                   // who asked the sabotage system for a sabotage while none was active
    private static int _sabotageBy = -1;                          // who started the active sabotage (-1: none or unknown)
    internal static int Body = -1;                                // the body of the current (or last) meeting's call; -1 = emergency button

    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    /// <summary>A new episode (the `reset` request) or a new match: forgets the previous one's kills.</summary>
    internal static void Reset()
    {
        KillList.Clear();
        FailedList.Clear();
        InterrogateList.Clear();
        SpiritList.Clear();
        DissolveList.Clear();
        Dissolved.Clear();
        AlertList.Clear();
        _sabotageCandidate = -1;
        _sabotageBy = -1;
    }

    /// <summary>A new match: also forgets the last meeting's body.</summary>
    internal static void OnMatchStart() { Reset(); Body = -1; }

    internal static object[] Kills() => KillList.ToArray();
    internal static object[] FailedKills() => FailedList.ToArray();
    internal static object[] Interrogations() => InterrogateList.ToArray();
    internal static object[] SpiritMessages() => SpiritList.ToArray();
    internal static object[] Dissolves() => DissolveList.ToArray();
    internal static object[] NoisemakerAlerts() => AlertList.ToArray();

    private static void Add(List<object> list, object item)
    {
        list.Add(item);
        if (list.Count > Keep) list.RemoveAt(0);
    }

    // ---------------------------------------------------------------- kills (PlayerControl.MurderPlayer: the instance is the killer)
    internal static void BeforeMurder(PlayerControl target)
    {
        _guardian = Try(() => target.protectedByGuardianId) is int g && g >= 0 ? g : -1;
        _victimWasDead = Try(() => target.Data.IsDead);
    }

    internal static void AfterMurder(PlayerControl killer, PlayerControl target, MurderResultFlags flags)
    {
        try
        {
            if (killer == null || target == null) return;
            int k = killer.PlayerId, v = target.PlayerId;
            // The host sends kills as `Succeeded | DecisionByHost` and each client's MurderPlayer applies the victim's protection itself (measured: a blocked kill
            // arrives with those same flags), so the outcome is read from the victim: dead now = a kill; alive and protected = blocked by the Guardian Angel.
            bool dead = Try(() => target.Data.IsDead);
            if (dead && !_victimWasDead)
            {
                Add(KillList, new { killer = k, victim = v, tick = Ticker.StepCount, time = Time.fixedTime });
                Plugin.Instance.Log.LogInfo($"[facts] kill: player_{k} -> player_{v} ({flags})");
            }
            else if (!dead && ((flags & MurderResultFlags.FailedProtected) != 0 || _guardian >= 0))
            {
                Add(FailedList, new { killer = k, victim = v, protected_by = _guardian, tick = Ticker.StepCount, time = Time.fixedTime });
                Plugin.Instance.Log.LogInfo($"[facts] kill blocked: player_{k} -> player_{v}, protected by player_{_guardian} ({flags})");
            }
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[facts] could not read the kill: {e.Message}"); }
    }

    // ---------------------------------------------------------------- meeting call (MeetingRoomManager.AssignSelf: who called and for which body)
    internal static void OnMeetingCalled(PlayerControl reporter, NetworkedPlayerInfo? target)
    {
        Body = target != null ? target.PlayerId : -1;
        Plugin.Instance.Log.LogInfo($"[facts] meeting called by player_{(reporter != null ? reporter.PlayerId : 255)}: {(Body >= 0 ? $"body of player_{Body}" : "emergency button")}");
    }

    // ---------------------------------------------------------------- sabotage (SabotageSystemType.UpdateSystem: the request of the player who sabotages)
    internal static void OnSabotageRequest(PlayerControl player)
    {
        if (player != null && SabotageInfo.ActiveKind() == null) _sabotageCandidate = player.PlayerId;
    }

    /// <summary>Who started the sabotage active now (-1: none, or the game did not say). Called with the state.</summary>
    internal static int SabotageBy(bool active)
    {
        if (!active) { _sabotageBy = -1; return -1; }
        if (_sabotageBy < 0 && _sabotageCandidate >= 0) { _sabotageBy = _sabotageCandidate; _sabotageCandidate = -1; }
        return _sabotageBy;
    }

    // ---------------------------------------------------------------- Detective (DetectiveRole.Interrogate: the game already checked the target, range and cooldown)
    internal static void BeforeInterrogate(DetectiveRole role)
    {
        _suspect = -1;
        try { if (role.currentTarget != null) _suspect = role.currentTarget.PlayerId; } catch { }
    }

    internal static void AfterInterrogate(DetectiveRole role)
    {
        try
        {
            int d = -1;
            try { if (role.Player != null) d = role.Player.PlayerId; } catch { }
            if (d < 0 || _suspect < 0) { Plugin.Instance.Log.LogWarning($"[facts] interrogation without a detective or a suspect (detective {d}, suspect {_suspect})"); return; }
            Add(InterrogateList, new { detective = d, suspect = _suspect, tick = Ticker.StepCount, time = Time.fixedTime });
            Plugin.Instance.Log.LogInfo($"[facts] interrogation: player_{d} -> player_{_suspect} (interrogate cooldown now {Try(() => role.interrogateCooldown)})");
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[facts] could not read the interrogation: {e.Message}"); }
        finally { _suspect = -1; }
    }

    // ---------------------------------------------------------------- Spirit Guide (a message really sent: the game's panel or the mod's delivery to a dummy/semantic send)
    internal static void OnSpiritSent(int sender, int target)
    {
        if (sender < 0 || target < 0) return;
        Add(SpiritList, new { sender, target, tick = Ticker.StepCount, time = Time.fixedTime });
        Plugin.Instance.Log.LogInfo($"[facts] Spirit Guide message: player_{sender} -> player_{target}");
    }

    // ---------------------------------------------------------------- Viper (ViperDeadBody.FixedUpdate: the game dissolves the body; once its collider is off it can no longer be reported)
    internal static void OnViperBody(ViperDeadBody body)
    {
        try
        {
            if (body == null || body.Reported) return;
            int v = body.ParentId;
            if (Dissolved.Contains(v)) return;
            bool gone = Try(() => body.myCollider != null && !body.myCollider.enabled);
            if (!gone) return;
            int k = -1;
            try { if (body.myKiller != null) k = body.myKiller.PlayerId; } catch { }
            Dissolved.Add(v);
            Add(DissolveList, new { viper = k, victim = v, tick = Ticker.StepCount, time = Time.fixedTime });
            Plugin.Instance.Log.LogInfo($"[facts] body dissolved: player_{v} (killed by the Viper player_{k}, after {Try(() => body.dissolveCurrentTime)} of {Try(() => body.maxDissolveTime)} s)");
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[facts] could not read the Viper's body: {e.Message}"); }
    }

    // ---------------------------------------------------------------- Noisemaker (NoisemakerRole.NotifyOfDeath: the game raises the death alert)
    internal static void OnNoisemakerAlert(NoisemakerRole role)
    {
        try
        {
            int n = -1;
            try { if (role.Player != null) n = role.Player.PlayerId; } catch { }
            if (n < 0) { Plugin.Instance.Log.LogWarning("[facts] Noisemaker alert without a Noisemaker"); return; }
            Add(AlertList, new { noisemaker = n, tick = Ticker.StepCount, time = Time.fixedTime });
            Plugin.Instance.Log.LogInfo($"[facts] Noisemaker alert: player_{n} (alert duration {Try(() => role.alertDuration)} s, impostors alerted {Try(() => role.impostorAlert)})");
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[facts] could not read the Noisemaker alert: {e.Message}"); }
    }

    // ---------------------------------------------------------------- room options (what the game uses in the match)
    internal static object? RoomOptions()
    {
        string? bar = Try(() => GameManager.Instance.LogicOptions.GetTaskBarMode().ToString());
        bar ??= Try(() => ((TaskBarMode)GameOptionsManager.Instance.CurrentGameOptions.GetInt(Int32OptionNames.TaskBarMode)).ToString());
        if (bar == null) return null;
        bool confirm = Try(() => GameManager.Instance.LogicOptions.GetConfirmImpostor()) || Try(() => GameOptionsManager.Instance.CurrentGameOptions.GetBool(BoolOptionNames.ConfirmImpostor));
        return new { task_bar_mode = bar, confirm_ejects = confirm };
    }
}

[HarmonyPatch(typeof(PlayerControl), nameof(PlayerControl.MurderPlayer))]
internal static class MurderFactsPatch
{
    public static void Prefix(PlayerControl __0) => RewardFacts.BeforeMurder(__0);
    public static void Postfix(PlayerControl __instance, PlayerControl __0, MurderResultFlags __1) => RewardFacts.AfterMurder(__instance, __0, __1);
}

[HarmonyPatch(typeof(MeetingRoomManager), nameof(MeetingRoomManager.AssignSelf))]
internal static class MeetingCallFactsPatch
{
    public static void Postfix(PlayerControl __0, NetworkedPlayerInfo __1) => RewardFacts.OnMeetingCalled(__0, __1);
}

[HarmonyPatch(typeof(DetectiveRole), nameof(DetectiveRole.Interrogate))]
internal static class InterrogateFactsPatch
{
    public static void Prefix(DetectiveRole __instance) => RewardFacts.BeforeInterrogate(__instance);
    public static void Postfix(DetectiveRole __instance) => RewardFacts.AfterInterrogate(__instance);
}

[HarmonyPatch(typeof(ViperDeadBody), nameof(ViperDeadBody.FixedUpdate))]
internal static class ViperDissolveFactsPatch
{
    public static void Postfix(ViperDeadBody __instance) => RewardFacts.OnViperBody(__instance);
}

[HarmonyPatch(typeof(NoisemakerRole), nameof(NoisemakerRole.NotifyOfDeath))]
internal static class NoisemakerAlertFactsPatch
{
    public static void Postfix(NoisemakerRole __instance) => RewardFacts.OnNoisemakerAlert(__instance);
}

[HarmonyPatch(typeof(SabotageSystemType), nameof(SabotageSystemType.UpdateSystem))]
internal static class SabotageFactsPatch
{
    public static void Prefix(PlayerControl __0) => RewardFacts.OnSabotageRequest(__0);
}
