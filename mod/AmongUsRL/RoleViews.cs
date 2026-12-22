// What the game's per-client role logic does for its own player, done for dummies through the game's objects, and the players' pets.
//
// Measured in the game (v19s), what the role logic does only for the client's own player (a dummy has none):
//   - Scientist: `ScientistRole.UseAbility` opens `VitalsMinigame` on THIS client's screen, and only the owner's role drains the battery (`currentCharge`, 1 per game second while
//     the vitals are open; at 0 they close and the button stays off), and only the owner's task completions call `Recharge()`. For a dummy the mod keeps the vitals "open" without
//     a screen, drains the same `currentCharge` of the dummy's role at the same rate, closes at 0, and calls the role's own `Recharge()` when the dummy completes a task. What the
//     vitals show is what `VitalsPanel` shows: each player's `NetworkedPlayerInfo` (disconnected, else dead, else alive), and nothing while communications are sabotaged.
//   - Judge: the role's `TryOverrule` refuses a dummy, but the host's own path for the overrule request (`MeetingHud.CmdQueueOverruleVotes`, the `QueueOverruleVotes` RPC) accepts it
//     and the game applies it in the result exactly as for the local Judge. The role bookkeeping `TryOverrule` leaves on the judge's client (the nonce, the overruled player,
//     "already overruled in this meeting") and the use consumed at the result (`ConsumeOverruleVotesUsage`) are done on the dummy's role with the game's own fields and method.
//   - Detective: the notebook's clue data (victim pages, where each suspect was at the time of death) is only produced by the owner's role (`KillAnimSpecialSetup`,
//     `AddVictimToNotes`, `Interrogate` with the HUD's target); for a dummy the game produces none, so the Detective's abilities stay unavailable to dummies.
using System;
using System.Collections.Generic;
using HarmonyLib;
using UnityEngine;

namespace AmongUsRL;

internal static class DummyVitals
{
    private static readonly HashSet<byte> Open = new();

    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    internal static void Reset() => Open.Clear();

    internal static bool IsOpen(PlayerControl pc) => Open.Contains(pc.PlayerId);

    private static ScientistRole? Role(PlayerControl pc) => Try(() => pc.Data != null && !pc.Data.IsDead ? pc.Data.Role?.TryCast<ScientistRole>() : null);

    /// <summary>Can the dummy open its vitals now? A living Scientist with battery left, during play (no meeting), with communications working (the game disables the local
    /// Scientist's button during a communications sabotage, measured), not inside a vent and not busy at a task console.</summary>
    internal static bool CanOpen(PlayerControl pc)
    {
        var sr = Role(pc);
        return sr != null && ShipStatus.Instance != null && MeetingHud.Instance == null && Try(() => sr.currentCharge) > 0f && !CommsSabotaged() && !Try(() => pc.inVent) && !NpcTasks.Busy(pc.PlayerId);
    }

    internal static void Toggle(PlayerControl pc)
    {
        if (Open.Remove(pc.PlayerId)) { Plugin.Instance.Log.LogInfo($"[dummies] player_{pc.PlayerId} closes the vitals"); return; }
        if (!CanOpen(pc)) return;
        Open.Add(pc.PlayerId);
        Plugin.Instance.Log.LogInfo($"[dummies] player_{pc.PlayerId} opens the vitals (battery {Try(() => Role(pc)!.currentCharge):F1}s)");
    }

    internal static void Close(PlayerControl pc)
    {
        if (Open.Remove(pc.PlayerId)) Plugin.Instance.Log.LogInfo($"[dummies] player_{pc.PlayerId} closes the vitals");
    }

    /// <summary>One physics tick: drains the battery of the open vitals (game time, as the owner's role does) and closes them when the battery runs out, at a meeting or when the dummy dies.</summary>
    internal static void OnFixedTick()
    {
        if (Open.Count == 0) return;
        foreach (var id in new List<byte>(Open))
        {
            var pc = Ticker.FindPlayerById($"player_{id}");
            var sr = pc != null ? Role(pc) : null;
            if (pc == null || sr == null || ShipStatus.Instance == null || MeetingHud.Instance != null) { Open.Remove(id); continue; }
            try
            {
                sr.currentCharge -= Time.fixedDeltaTime;
                if (sr.currentCharge <= 0f) { Open.Remove(id); Plugin.Instance.Log.LogInfo($"[dummies] player_{id}: vitals battery empty, closed"); }
            }
            catch { Open.Remove(id); }
        }
    }

    /// <summary>What a Scientist's vitals show now, or null when they are not open: one entry per player, `alive`, `dead` or `disconnected`; an empty list while communications
    /// are sabotaged (the game hides the panels). The local player: read from the game's open `VitalsMinigame` panels; a dummy: from the same player data the panels read.</summary>
    internal static List<object>? For(PlayerControl pc)
    {
        try
        {
            var local = PlayerControl.LocalPlayer;
            if (local != null && pc.PlayerId == local.PlayerId && !pc.isDummy)
            {
                var vm = Minigame.Instance != null ? Minigame.Instance.TryCast<VitalsMinigame>() : null;
                if (vm == null || vm.vitals == null) return null;
                var shown = new List<object>();
                if (vm.SabText != null && vm.SabText.isActiveAndEnabled) return shown;
                foreach (var v in vm.vitals)
                {
                    if (v == null || v.PlayerInfo == null) continue;
                    shown.Add(new { id = (int)v.PlayerInfo.PlayerId, state = v.IsDiscon ? "disconnected" : v.IsDead ? "dead" : "alive" });
                }
                return shown;
            }
            if (!Open.Contains(pc.PlayerId)) return null;
            var l = new List<object>();
            if (CommsSabotaged()) return l;
            foreach (var info in GameData.Instance.AllPlayers)
            {
                if (info == null) continue;
                l.Add(new { id = (int)info.PlayerId, state = info.Disconnected ? "disconnected" : info.IsDead ? "dead" : "alive" });
            }
            return l;
        }
        catch { return null; }
    }

    /// <summary>Communications sabotaged (the game's own systems: `HudOverrideSystemType` on most maps, `HqHudSystemType` on MiraHQ).</summary>
    internal static bool CommsSabotaged()
    {
        try
        {
            var ship = ShipStatus.Instance;
            if (ship == null || ship.Systems == null || !ship.Systems.ContainsKey(SystemTypes.Comms)) return false;
            var s = ship.Systems[SystemTypes.Comms];
            var hud = s.TryCast<HudOverrideSystemType>();
            if (hud != null) return hud.IsActive;
            var hq = s.TryCast<HqHudSystemType>();
            return hq != null && hq.IsActive;
        }
        catch { return false; }
    }
}

/// <summary>When a dummy completes a task, its Scientist role recharges as the game recharges the owner's (`ScientistRole.Recharge`, measured: the game calls it on every task the
/// local Scientist completes, and never for a dummy). The dummies' tasks are credited through `GameData.CompleteTask` on the host.</summary>
[HarmonyPatch(typeof(GameData), nameof(GameData.CompleteTask))]
internal static class DummyScientistRecharge
{
    public static void Postfix(PlayerControl __0)
    {
        try
        {
            if (__0 == null || !__0.isDummy || __0.Data == null || __0.Data.IsDead) return;
            var sr = __0.Data.Role?.TryCast<ScientistRole>();
            if (sr != null) { sr.Recharge(); Plugin.Instance.Log.LogInfo($"[dummies] player_{__0.PlayerId}: task completed, vitals battery recharged ({sr.currentCharge:F1}s)"); }
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[dummies] scientist recharge failed: {e.Message}"); }
    }
}

internal static class DummyJudge
{
    private static readonly HashSet<byte> Queued = new();   // dummy Judges that overruled in the current meeting (their use is consumed at the result)

    internal static void Reset() => Queued.Clear();

    /// <summary>A dummy Judge's overrule: the host's own path for the request (`CmdQueueOverruleVotes`) plus the bookkeeping the role's `TryOverrule` does on the judge's client.</summary>
    internal static bool Overrule(PlayerControl judge, PlayerControl target)
    {
        var m = MeetingHud.Instance;
        var jr = judge.Data?.Role?.TryCast<JudgeRole>();
        if (m == null || jr == null) return false;
        // The nonce the owner's role draws for each overrule, within the role's own limits (measured on the local Judge: a value in [MINIMUM, MAXIMUM], never the uninitialized 0).
        var nonce = (ushort)UnityEngine.Random.Range(JudgeRole.MINIMUM_OVERRULE_NONCE, JudgeRole.MAXIMUM_OVERRULE_NONCE + 1);
        jr.OverruleNonce = nonce;
        jr.OverruledPlayerId = target.PlayerId;
        jr.HasAlreadyOverruledThisMeeting = true;
        m.CmdQueueOverruleVotes(judge.PlayerId, target.PlayerId, nonce);
        Queued.Add(judge.PlayerId);
        return true;
    }

    /// <summary>At the meeting's result the game consumes the owner Judge's use (`ConsumeOverruleVotesUsage`, measured); the same for the dummies that overruled.</summary>
    internal static void OnVotingComplete()
    {
        foreach (var id in Queued)
        {
            try
            {
                var pc = Ticker.FindPlayerById($"player_{id}");
                var jr = pc?.Data?.Role?.TryCast<JudgeRole>();
                if (jr != null) { jr.ConsumeOverruleVotesUsage(); Plugin.Instance.Log.LogInfo($"[dummies] player_{id}: Judge's overrule use consumed (uses left: {jr.HasAnOverruleUse})"); }
            }
            catch (Exception e) { Plugin.Instance.Log.LogWarning($"[dummies] Judge use of player_{id}: {e.Message}"); }
        }
        Queued.Clear();
    }
}

[HarmonyPatch(typeof(MeetingHud), nameof(MeetingHud.VotingComplete))]
internal static class DummyJudgeVotingComplete
{
    public static void Postfix() => DummyJudge.OnVotingComplete();
}

/// <summary>The players' pets (cosmetics). The game lists what this account may wear (`HatManager.GetUnlockedPets`: the free ones and those the account owns); the mod never
/// equips anything else. A pet is equipped through the game's own RPC (`PlayerControl.RpcSetPet`), for this match only: the account's saved cosmetics do not change.</summary>
internal static class Pets
{
    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    internal static List<string> Unlocked()
    {
        var l = new List<string>();
        try { foreach (var pd in DestroyableSingleton<HatManager>.Instance.GetUnlockedPets()) if (pd != null) l.Add(pd.ProdId); } catch { }
        return l;
    }

    internal static object List()
    {
        var players = new List<object>();
        foreach (var pc in PlayerControl.AllPlayerControls)
            if (pc != null && pc.Data != null) players.Add(new { id = $"player_{pc.PlayerId}", pet = Try(() => pc.Data.DefaultOutfit.PetId), has_pet = HasPet(pc) });
        return new { type = "pets", unlocked = Unlocked(), players };
    }

    internal static object Set(PlayerControl? pc, string pet)
    {
        var unlocked = Unlocked();
        if (pc == null) return new { type = "set_pet", ok = false, error = "player not found", unlocked };
        if (!unlocked.Contains(pet)) return new { type = "set_pet", ok = false, error = $"'{pet}' is not a pet this account can wear", unlocked };
        try { pc.RpcSetPet(pet); }
        catch (Exception e) { return new { type = "set_pet", ok = false, error = e.Message, unlocked }; }
        Plugin.Instance.Log.LogInfo($"[pets] player_{pc.PlayerId} wears {pet}");
        return new { type = "set_pet", ok = true, player = $"player_{pc.PlayerId}", pet, unlocked };
    }

    internal static bool HasPet(PlayerControl pc) => Try(() => pc.cosmetics != null && pc.cosmetics.HasPetEquipped());

    internal static bool Petting(PlayerControl pc) => Try(() => pc.petting);
}
