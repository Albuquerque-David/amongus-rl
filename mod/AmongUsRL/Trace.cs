// Diagnostics (READ-ONLY): logs the calls the game itself makes to role and meeting methods, to find out when the game enables a button
// (Detective "Interrogate", Judge "overrule vote"). It only observes; it changes neither arguments nor return values, and only applies on a local/private server like the rest of the mod.
// Use: admin `trace_log` (returns the lines; `clear: true` clears). Turned on only when Python sends `trace_log` with `on: true` (nothing is logged by default).
using System;
using System.Collections.Generic;
using System.Reflection;
using HarmonyLib;
using UnityEngine;

namespace AmongUsRL;

internal static class Trace
{
    private static readonly List<string> Lines = new();
    internal static bool On;

    // (type, method): all methods with that name are observed.
    private static readonly (Type type, string method)[] Targets =
    {
        (typeof(DetectiveRole), nameof(DetectiveRole.Interrogate)),
        (typeof(DetectiveRole), nameof(DetectiveRole.UseAbility)),
        (typeof(DetectiveRole), nameof(DetectiveRole.UseSecondaryAbility)),
        (typeof(DetectiveRole), nameof(DetectiveRole.SetPlayerTarget)),
        (typeof(DetectiveRole), nameof(DetectiveRole.ClearPlayerTarget)),
        (typeof(DetectiveRole), nameof(DetectiveRole.AddVictimToNotes)),
        (typeof(DetectiveRole), nameof(DetectiveRole.OpenNotes)),
        (typeof(DetectiveRole), nameof(DetectiveRole.OnMeetingStart)),
        (typeof(DetectiveRole), nameof(DetectiveRole.SetAbilityInfo)),
        (typeof(DetectiveRole), nameof(DetectiveRole.OnVotingComplete)),
        (typeof(DetectiveRole), nameof(DetectiveRole.KillAnimSpecialSetup)),
        (typeof(JudgeRole), nameof(JudgeRole.TryOverrule)),
        (typeof(JudgeRole), nameof(JudgeRole.ClearOverrule)),
        (typeof(JudgeRole), nameof(JudgeRole.OnMeetingStart)),
        (typeof(JudgeRole), nameof(JudgeRole.ConsumeOverruleVotesUsage)),
        (typeof(MeetingHud), nameof(MeetingHud.ShowJudgeOverrule)),
        (typeof(MeetingHud), nameof(MeetingHud.SetJudgeOverrule)),
        (typeof(MeetingHud), nameof(MeetingHud.AddOrUpdateJudgeOverrule)),
        (typeof(MeetingHud), nameof(MeetingHud.CmdQueueOverruleVotes)),
        (typeof(MeetingHud), nameof(MeetingHud.ClearJudgeOverrule)),
        (typeof(PlayerVoteArea), nameof(PlayerVoteArea.JudgeOverruleVote)),
        (typeof(RoleBehaviour), nameof(RoleBehaviour.InitializeMeetingAbilityButton)),
        (typeof(MeetingHud), nameof(MeetingHud.UpdateJudgeAbilityIndicator)),
    };

    internal static void Install(Harmony h)
    {
        var pre = new HarmonyMethod(typeof(Trace).GetMethod(nameof(Pre), BindingFlags.Static | BindingFlags.NonPublic));
        int ok = 0;
        foreach (var (type, name) in Targets)
        {
            foreach (var m in type.GetMethods(BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                if (m.Name != name) continue;
                try { h.Patch(m, prefix: pre); ok++; }
                catch (Exception e) { Plugin.Instance.Log.LogWarning($"[trace] could not observe {type.Name}.{name}: {e.Message}"); }
            }
        }
        Plugin.Instance.Log.LogInfo($"[trace] {ok} observable methods (off until Python asks)");
    }

    private static string Fmt(object? o)
    {
        try
        {
            switch (o)
            {
                case null: return "null";
                case PlayerControl pc: return $"player_{pc.PlayerId}";
                case NetworkedPlayerInfo ni: return $"info_{ni.PlayerId}";
                case float f: return f.ToString("F2");
                default: return o.ToString() ?? "?";
            }
        }
        catch { return "?"; }
    }

    // Harmony injects the original method and the arguments.
    private static void Pre(MethodBase __originalMethod, object[] __args, object __instance)
    {
        if (!On) return;
        try
        {
            // there are many action buttons: only the meeting's ability button matters
            if (__instance is ActionButton ab && Try(() => ab.gameObject.name) != "MeetingAbilityButton") return;
            var who = __instance is RoleBehaviour rb ? $" (role of player_{Try(() => rb.Player.PlayerId)})" : "";
            var args = __args == null ? "" : string.Join(", ", Array.ConvertAll(__args, Fmt));
            lock (Lines)
            {
                Lines.Add($"[{Time.unscaledTime:F2}] {__originalMethod.DeclaringType?.Name}.{__originalMethod.Name}({args}){who}");
                if (Lines.Count > 1500) Lines.RemoveRange(0, 500);
            }
        }
        catch { }
    }

    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    internal static object Handle(System.Text.Json.JsonElement msg)
    {
        if (msg.TryGetProperty("on", out var on)) On = on.GetBoolean();
        List<string> copy;
        lock (Lines)
        {
            copy = new List<string>(Lines);
            if (msg.TryGetProperty("clear", out var cl) && cl.GetBoolean()) Lines.Clear();
        }
        return new { type = "trace_log", on = On, lines = copy };
    }
}
