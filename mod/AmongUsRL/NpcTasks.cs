// Tasks of the dummy players (NPCs).
//
// The dummies have no interface, so they do not operate minigames. When a dummy asks for `use` near the console of one of ITS PENDING tasks (who may use a console is up to the
// GAME itself: `Console.CanUse`, which looks at reach, "from below only", line of sight and whether the player has the task), it becomes busy (standing still, like the local player inside a minigame)
// for the task's duration (same table as the assisted mode: `config/assist_tasks.yaml`) and the task advances through the game's own path (`NextStep`). Leaving the reach cancels, without completing.
// It only applies to dummy crewmates: the impostors' tasks are fake and do not count. It changes no rule: it is the time cost of doing the task that the dummy cannot do on the screen.
// Sabotage repairs work the same way: a living dummy crewmate within reach of the repair console of the sabotage in progress is busy for the repair time (`config/assist_tasks.yaml`, `repairs`) and then
// the mod sends the update the repair minigame would send (`SabotageRepair`); the reactor is held until the sabotage clears, because it needs two different players on its two consoles at once.
using System;
using System.Collections.Generic;
using UnityEngine;

namespace AmongUsRL;

internal static class NpcTasks
{
    private sealed class Work
    {
        public NormalPlayerTask Task = null!;
        public global::Console Console = null!;
        public double Remaining;
        public bool Single;
        public string Desc = "";
        public string? Repair;       // "lights", "comms", "reactor" or "oxygen" when this is a sabotage repair (Task is unused then)
        public int ConsoleId;
        public bool Applied;
    }

    private static readonly Dictionary<byte, Work> Active = new();

    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    /// <summary>The dummy is busy on a task (stands still).</summary>
    internal static bool Busy(byte playerId) => Active.ContainsKey(playerId);

    internal static void Reset() => Active.Clear();

    /// <summary>Console the dummy can use now and its task, by the game's rule (`Console.CanUse`); the nearest wins.</summary>
    private static (global::Console? console, NormalPlayerTask? task) Find(PlayerControl pc)
    {
        var ship = ShipStatus.Instance;
        if (ship == null || ship.AllConsoles == null || pc.Data == null) return (null, null);
        global::Console? best = null;
        NormalPlayerTask? bestTask = null;
        float bestD = float.MaxValue;
        foreach (var c in ship.AllConsoles)
        {
            if (c == null) continue;
            try
            {
                var d = c.CanUse(pc.Data, out var canUse, out var _);
                if (!canUse || d >= bestD) continue;
                var task = c.FindTask(pc)?.TryCast<NormalPlayerTask>();
                if (task == null || task.IsComplete) continue;
                best = c; bestTask = task; bestD = d;
            }
            catch { }
        }
        return (best, bestTask);
    }

    /// <summary>The dummy's `use` can start a task now (for the action mask).</summary>
    internal static bool CanStart(PlayerControl pc)
    {
        if (pc.Data == null || pc.Data.Role == null || pc.Data.Role.IsImpostor || Active.ContainsKey(pc.PlayerId) || MeetingHud.Instance != null || DummyVitals.IsOpen(pc)) return false;
        return Find(pc).console != null || RepairTarget(pc) != null;
    }

    /// <summary>The repair console in reach for the sabotage in progress, if the dummy may repair (alive: ghosts cannot).</summary>
    private static (string kind, global::Console console)? RepairTarget(PlayerControl pc)
    {
        if (pc.Data == null || pc.Data.IsDead) return null;
        var kind = SabotageRepair.Active();
        if (kind == null) return null;
        var c = SabotageRepair.ConsoleInReach(pc, kind);
        return c == null ? null : (kind, c);
    }

    /// <summary>A dummy's `use` action: starts the task of the console in reach, if there is one.</summary>
    internal static bool Use(PlayerControl pc)
    {
        if (!CanStart(pc)) return false;
        var (console, task) = Find(pc);
        if (console == null || task == null)
        {
            var rep = RepairTarget(pc);
            if (rep == null) return false;
            var rsecs = AssistTasks.RepairSeconds(rep.Value.kind);
            Active[pc.PlayerId] = new Work
            {
                Console = rep.Value.console, Remaining = rsecs, Repair = rep.Value.kind, ConsoleId = rep.Value.console.ConsoleId,
                Desc = $"player_{pc.PlayerId} repair {rep.Value.kind} (console {rep.Value.console.ConsoleId})",
            };
            Plugin.Instance.Log.LogInfo($"[npc] {Active[pc.PlayerId].Desc}: completes in {rsecs:F1}s of game time");
            return true;
        }
        var type = task.TaskType.ToString();
        var secs = AssistTasks.SecondsFor(task);
        var single = AssistTasks.IsSingleSession(type);
        Active[pc.PlayerId] = new Work
        {
            Task = task, Console = console, Remaining = secs, Single = single,
            Desc = $"player_{pc.PlayerId} {type} ({(single ? "single session" : $"step {task.taskStep + 1}/{task.MaxStep}")})",
        };
        Plugin.Instance.Log.LogInfo($"[npc] {Active[pc.PlayerId].Desc}: completes in {secs:F1}s of game time");
        return true;
    }

    /// <summary>Advances the dummy's task through the game's path. The last step does NOT use `NextStep()`: it calls `Complete()`, which credits the completion to the LOCAL player (and not to the task's owner).
    /// There, the task is marked as done and the credit goes to the dummy through the game's own bookkeeping (`GameData.CompleteTask`, on the host).</summary>
    private static void Advance(PlayerControl pc, NormalPlayerTask task, bool single)
    {
        int n = single ? Math.Max(task.MaxStep - task.taskStep, 1) : 1;
        for (int i = 0; i < n; i++)
        {
            if (task.taskStep + 1 >= task.MaxStep)
            {
                task.taskStep = task.MaxStep;
                GameData.Instance.CompleteTask(pc, task.Id);
                return;
            }
            task.NextStep();
        }
    }

    /// <summary>One physics tick (called once per tick, along with the local player): advances the time of the dummies' tasks.</summary>
    internal static void OnFixedTick()
    {
        if (Active.Count == 0) return;
        if (ShipStatus.Instance == null || MeetingHud.Instance != null) { Active.Clear(); return; } // end of match or meeting: the work is lost, as in the game
        List<byte>? finished = null;
        foreach (var kv in Active)
        {
            var w = kv.Value;
            PlayerControl? pc = null;
            foreach (var p in PlayerControl.AllPlayerControls) if (p != null && p.PlayerId == kv.Key) { pc = p; break; }
            bool lost = pc == null || pc.Data == null;
            if (!lost && pc != null)
            {
                // left the reach (was dragged, teleported, entered a meeting): cancels without completing
                var d = Vector2.Distance(pc.GetTruePosition(), (Vector2)w.Console.transform.position);
                lost = d > Mathf.Max(w.Console.UsableDistance, 1f) * 1.5f + 0.3f;
            }
            if (w.Repair != null && !lost && SabotageRepair.Active() != w.Repair) // somebody else fixed it (or the match ended): nothing left to do
            {
                if (w.Applied && pc != null) SabotageRepair.Release(w.Repair, w.ConsoleId, pc);
                (finished ??= new()).Add(kv.Key);
                Plugin.Instance.Log.LogInfo($"[npc] {w.Desc}: the sabotage is over");
                continue;
            }
            if (lost)
            {
                if (w.Repair != null && w.Applied && pc != null) SabotageRepair.Release(w.Repair, w.ConsoleId, pc);   // left a reactor console: the other one no longer has company
                (finished ??= new()).Add(kv.Key);
                Plugin.Instance.Log.LogInfo($"[npc] {w.Desc}: cancelled (left the reach)");
                continue;
            }
            w.Remaining -= Time.fixedDeltaTime;
            if (w.Repair != null)
            {
                if (w.Remaining > 0) continue;
                if (!w.Applied)
                {
                    try { w.Applied = SabotageRepair.Apply(w.Repair, w.ConsoleId, pc!); Plugin.Instance.Log.LogInfo($"[npc] {w.Desc} done"); }
                    catch (Exception e) { Plugin.Instance.Log.LogWarning($"[npc] {w.Desc}: failed: {e.Message}"); w.Applied = true; }
                }
                if (w.Repair != "reactor") (finished ??= new()).Add(kv.Key);   // the reactor is held until it clears (it needs a second player on the other console)
                continue;
            }
            if (w.Remaining > 0) continue;
            try
            {
                Advance(pc!, w.Task, w.Single);
                Plugin.Instance.Log.LogInfo($"[npc] {w.Desc} completed");
            }
            catch (Exception e) { Plugin.Instance.Log.LogWarning($"[npc] {w.Desc}: failed to complete: {e.Message}"); }
            (finished ??= new()).Add(kv.Key);
        }
        if (finished != null) foreach (var id in finished) Active.Remove(id);
    }
}
