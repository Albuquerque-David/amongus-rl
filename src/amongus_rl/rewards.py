"""Optional intermediate reward terms of `amongus_v1` (`intermediate_rewards={"name": weight, ...}`) and the no-leak rule.

Every term reads a signal the game itself reports in the state (or in the mod's `tasks_report`); nothing is invented. A term the state cannot support faithfully is
not offered: `UNAVAILABLE` (empty today) says why, and asking for one raises `ValueError` with that reason.

The no-leak rule: a reward must never tell an agent something its player cannot know at that moment. A term is paid on the step it happens only when the player can
know it then (its own actions, its own death, what everyone sees, what its role is told). Otherwise it is DEFERRED: accumulated and paid on the episode's last step
(termination or truncation), when the match is over and the information can no longer be used. Examples: whether a vote hit an impostor depends on hidden roles; whether
an ejected player was an impostor is only shown with the room's "Confirm Ejects" option; another crewmate's task is only seen on the task bar when the room updates it
"Always"; a teammate's kill out of an impostor's sight is not seen. When the state does not say what the room shows (a room option the mod does not report), the
information is treated as hidden.

Some terms read game facts the mod reports for the rewards and the debug mode only (hidden information that never enters an observation): `kills` (who killed
whom), `failed_kills` (kills a Guardian Angel's protection blocked), `meeting.body` (the body a meeting was called for), `sabotage_info.by` (who started the
sabotage), each player's `protected_by` and `overruled` (a Judge overruled a vote in this meeting), `interrogations` (who a Detective
interrogated), `spirit_messages` (who sent a Spirit Guide message to whom), `dissolves` (a Viper's victims whose bodies dissolved unreported),
`noisemaker_alerts` (a Noisemaker's death alert went off) and `room_options` (the room's task bar mode and Confirm Ejects).

The default reward (`outcome`: +1/-1 by team when the match ends) is not here: it is always on and is computed by the environment.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from . import protocol

if TYPE_CHECKING:  # pragma: no cover
    from .env import AmongUsParallelEnv

# name -> who gets it and when (the documentation page has the full table, with the game signal of each term)
TERMS: dict[str, str] = {
    # crew and tasks
    "task_done": "every crew agent: weight x tasks completed by anyone (its own: now; the others': now when the room's task bar updates always, deferred otherwise)",
    "own_task_done": "a crew agent: weight x its own tasks completed (now)",
    "task_step": "a crew agent: weight x steps of its own tasks completed, from the mod's task report (now)",
    "sabotage_repaired": "every crew agent: an active sabotage ended during play (now)",
    # meeting
    "vote_correct": "a crew voter who voted for an impostor (deferred; needs non-anonymous votes)",
    "vote_wrong": "a crew voter who voted for a crewmate (deferred; needs non-anonymous votes)",
    "vote_skip": "a voter who skipped the vote (now; needs non-anonymous votes)",
    "ejected_impostor": "every crew agent: an impostor was ejected (now with Confirm Ejects, deferred otherwise)",
    "ejected_crewmate": "every impostor agent: a crewmate was ejected (now)",
    "self_ejected": "the agent ejected in a meeting (now)",
    "body_reported": "the agent that reported a body (now; its own action)",
    "emergency_called": "the agent that called a meeting with the emergency button (now; its own action)",
    # impostor
    "kill": "every impostor agent: weight x deaths (now when ejected or in its sight, deferred otherwise)",
    "own_kill": "the impostor agent that killed: weight x its kills (now; its own action)",
    "sabotage_kill": "the impostor agent that killed while a sabotage was active (now; its own action)",
    "sabotage_started": "the agent that started a sabotage (now); every impostor agent when the game does not say who started it (now)",
    "vented": "an impostor that entered a vent (now)",
    "undetected": "every living impostor not ejected, at each meeting's result (now)",
    # survival
    "alive": "every agent alive, on every step (now)",
    "death": "the agent, on the step it dies, killed or ejected (now)",
    # role abilities (counted when the game's state shows the ability really took effect)
    "ability_used": "an agent whose ability took effect: shapeshift, vanish, track, protect, an Engineer's vent, a Scientist's vitals, a Judge's overrule, an interrogation, a Spirit Guide message or a Viper's dissolved body (now)",
    "shapeshift": "a Shapeshifter that shapeshifted (now)",
    "vanish": "a Phantom that turned invisible (now)",
    "tracker_track": "a Tracker that started tracking (now)",
    "guardian_protect": "a Guardian Angel whose protection was applied (now)",
    "guardian_save": "the Guardian Angel whose protection blocked a kill (deferred: not confirmed that the game shows it the blocked kill at once)",
    "engineer_vent": "an Engineer that entered a vent (now)",
    "scientist_vitals": "a Scientist whose vitals panel opened (now)",
    "judge_overrule": "a Judge that overruled a vote in a meeting (now; needs the mod's per-player `overruled`)",
    "detective_interrogate": "a Detective that interrogated a suspect (now; needs the mod's `interrogations`)",
    "spirit_message": "a Spirit Guide that sent a message (now; needs the mod's `spirit_messages`)",
    "viper_ability": "a Viper whose victim's body dissolved before anyone reported it (now; needs the mod's `dissolves`)",
    "noisemaker_alert": "a Noisemaker whose death alert went off: it was killed, not ejected (now; needs the mod's `noisemaker_alerts`)",
    # chat: LAB rewards, easy to exploit
    "chat_sent": "an agent that sent a chat message during a meeting (now; lab reward)",
    "accused_impostor": "a crew agent whose meeting message names a real impostor (deferred; lab reward)",
    # outcome breakdown (the game's end reason)
    "win_by_tasks": "every agent of the winning team, when the game ended by tasks (now)",
    "win_by_votes": "every agent of the winning team, when the game ended by votes (now)",
    "win_by_kills": "every agent of the winning team, when the game ended by kills (now)",
    "win_by_sabotage": "every agent of the winning team, when the game ended by sabotage (now)",
}

# Terms whose information is never known to the player before the match ends.
ALWAYS_DEFERRED = frozenset({"vote_correct", "vote_wrong", "accused_impostor"})

# The game's `GameOverReason` names contain these parts (`CrewmatesByTask`, `ImpostorsByKill`, `HideAndSeek_ImpostorsByKills`...).
WIN_REASONS = {"win_by_tasks": "ByTask", "win_by_votes": "ByVote", "win_by_kills": "ByKill", "win_by_sabotage": "BySabotage"}
# Terms that read the mod's hidden reward facts (`kills`, `failed_kills`, `meeting.body`): a mod without the "reward_facts" feature cannot pay them.
FACT_TERMS = frozenset({"own_kill", "sabotage_kill", "guardian_save", "body_reported", "emergency_called"})
# Terms that read a newer mod field, with the mod feature that announces it.
FEATURE_TERMS: dict[str, str] = {
    "judge_overrule": "judge_overruled", "detective_interrogate": "role_facts", "spirit_message": "role_facts", "viper_ability": "role_facts", "noisemaker_alert": "role_facts",
}
# Abilities counted by `ability_used`. The Noisemaker's alert is left out: it goes off by dying, and `ability_used` should not pay for that.
ABILITY_TERMS = (
    "shapeshift", "vanish", "tracker_track", "guardian_protect", "engineer_vent", "scientist_vitals", "judge_overrule", "detective_interrogate", "spirit_message", "viper_ability",
)

# Asked-for terms the state cannot support faithfully, with the reason (and what the mod would need to report).
UNAVAILABLE: dict[str, str] = {}


def check_names(weights: dict[str, float]) -> None:
    """Raises ValueError for a term that does not exist or that the state cannot support (with the reason)."""
    unknown = set(weights) - set(TERMS)
    if not unknown:
        return
    why = [f"{k}: {UNAVAILABLE[k]}" for k in sorted(unknown) if k in UNAVAILABLE]
    raise ValueError(f"unknown intermediate rewards: {sorted(unknown)}; valid: {sorted(TERMS)}" + (f". Not available: {'; '.join(why)}" if why else ""))


def sabotage_on(state: dict[str, Any]) -> bool:
    """A system sabotage (lights, comms, reactor...) is active; closed doors do not count."""
    info = state.get("sabotage_info") or {}
    return bool(info.get("active")) and info.get("kind") in protocol.SABOTAGE_SYSTEMS


def new_results(prev: dict[str, Any], state: dict[str, Any]) -> dict[str, Any] | None:
    """The result of a meeting that appeared in this step (the game keeps it until the next meeting starts), or None."""
    res = (state.get("meeting") or {}).get("results")
    old = (prev.get("meeting") or {}).get("results")
    return res if res is not None and res != old else None


def exiled_id(results: dict[str, Any] | None) -> str | None:
    """`player_N` ejected by a meeting result, or None."""
    ex = int((results or {}).get("exiled", -1))
    return f"player_{ex}" if ex >= 0 else None


def new_entries(prev: dict[str, Any], state: dict[str, Any], key: str) -> list[dict[str, Any]]:
    """Entries of one of the state's fact lists (`kills`, `failed_kills`, `interrogations`, `dissolves`...) that were not in the previous state (the mod keeps the episode's list; the step's are the new ones)."""
    before = prev.get(key) or []
    return [e for e in state.get(key) or [] if e not in before]


def meeting_call(prev: dict[str, Any], state: dict[str, Any]) -> tuple[str, int] | None:
    """`(caller, body)` of a meeting call that became known in this step (a meeting is on and its caller appeared): `body` is the reported body's player number,
    -1 for the emergency button. None otherwise, and when the mod does not report the body."""
    m = state.get("meeting") or {}
    if not m.get("active") or "body" not in m or int(m.get("reporter", -1)) < 0:
        return None
    old = prev.get("meeting") or {}
    if old.get("active") and int(old.get("reporter", -1)) >= 0:
        return None
    return f"player_{int(m['reporter'])}", int(m["body"])


def sabotage_by(state: dict[str, Any]) -> str | None:
    """`player_N` who started the active sabotage, when the game says it (the mod's `sabotage_info.by`), or None."""
    by = (state.get("sabotage_info") or {}).get("by")
    return f"player_{int(by)}" if by is not None and int(by) >= 0 else None


def ejects_confirmed(results: dict[str, Any] | None, state: dict[str, Any]) -> bool:
    """The game shows whether the ejected player was an impostor: the room's "Confirm Ejects" option (the mod sets `exiled_was_impostor` only then, and reports the
    option in `room_options`)."""
    return (results or {}).get("exiled_was_impostor") is not None or bool((state.get("room_options") or {}).get("confirm_ejects"))


def taskbar_always(state: dict[str, Any]) -> bool:
    """The room's task bar updates on every task (the game's `TaskBarMode.Normal`). Unknown (the mod does not report it) = not always."""
    return (state.get("room_options") or {}).get("task_bar_mode") == "Normal"


class RewardTracker:
    """Computes the optional terms of one step and holds the deferred ones until the episode's last step."""

    def __init__(self, env: "AmongUsParallelEnv"):
        self.env = env
        self.weights = env.intermediate_rewards
        self.pending: dict[str, dict[str, float]] = {}
        self._steps: dict[str, int] = {}

    def start(self) -> None:
        """A new episode: nothing pending; the task-step baseline is the current task report."""
        self.pending = {a: {} for a in self.env.possible_agents}
        self._steps = self._task_steps() if "task_step" in self.weights else {}

    def _task_steps(self) -> dict[str, int]:
        """Steps done per player, summed over its tasks (the report's `step`, capped at `max_step`). Lines without `max_step` (a sabotage repair, a role's hint) are not tasks."""
        out: dict[str, int] = {}
        for t in self.env._task_report(max_age=1):
            mx = t.get("max_step")
            if mx is None or not t.get("player"):
                continue
            out[t["player"]] = out.get(t["player"], 0) + min(int(t.get("step") or 0), int(mx))
        return out

    def _saw(self, me_old: dict[str, Any], me_now: dict[str, Any], v_old: dict[str, Any], v_now: dict[str, Any]) -> bool:
        """The player saw the victim die: a ghost sees the whole ship; a living player, when the victim was in its field of view (the same one the observation uses) before or after the step."""
        if not me_old["alive"]:
            return True
        return self.env._in_view(me_old, v_old["pos"]) or self.env._in_view(me_now, v_now["pos"])

    def _names_impostor(self, text: str, cur: dict[str, dict[str, Any]]) -> bool:
        """The message names a player who is really an impostor (its display name or its `player_N` id, as a whole word, any case)."""
        env = self.env
        for i, pid in enumerate(env.possible_agents):
            if cur.get(pid, {}).get("role") != "impostor":
                continue
            for name in {pid, env.player_names[i] if i < len(env.player_names) else pid}:
                if name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE):
                    return True
        return False

    def step(self, prev: dict[str, Any], state: dict[str, Any], final: bool) -> dict[str, dict[str, dict[str, float]]]:
        """Each agent's terms of the step from `prev` to `state`: `now` (paid now), `deferred` (accrued now, paid at the end) and `released` (paid now from earlier
        deferrals; only on the last step, `final`)."""
        w = self.weights
        agents = list(self.env.agents)
        out = {a: {"now": {}, "deferred": {}, "released": {}} for a in agents}
        if not w:
            return out

        def pay(a: str, name: str, count: float, hidden: bool = False) -> None:
            if name in w and a in out and count:
                bucket = out[a]["deferred" if hidden else "now"]
                bucket[name] = bucket.get(name, 0.0) + w[name] * count

        cur = {p["id"]: p for p in state["players"]}
        old = {p["id"]: p for p in prev["players"]}
        old = {pid: old.get(pid, p) for pid, p in cur.items()}
        crew = [a for a in agents if cur[a]["role"] == "crew"]
        imps = [a for a in agents if cur[a]["role"] == "impostor"]

        # ---- tasks
        done = {pid: max(int(p["tasks_done"]) - int(old[pid]["tasks_done"]), 0) for pid, p in cur.items()}
        team_done = sum(done.values())
        always = taskbar_always(state)
        for a in crew:
            own = done.get(a, 0)
            pay(a, "task_done", team_done if always else own)
            pay(a, "task_done", 0 if always else team_done - own, hidden=True)   # the others' tasks: only the task bar would tell
            pay(a, "own_task_done", own)
        if "task_step" in w:
            steps = self._task_steps()
            for a in crew:
                if a in steps:
                    pay(a, "task_step", max(steps[a] - self._steps.get(a, 0), 0))
            self._steps.update(steps)

        # ---- deaths and survival
        results = new_results(prev, state)
        exiled = exiled_id((state.get("meeting") or {}).get("results"))
        died = [pid for pid, p in cur.items() if not p["alive"] and old[pid]["alive"]]
        for a in agents:
            pay(a, "death", int(a in died))
            pay(a, "alive", int(bool(cur[a]["alive"])))
        if "kill" in w:
            for d in died:
                for a in imps:
                    seen = d == exiled or self._saw(old[a], cur[a], old[d], cur[d])   # an ejection is public
                    pay(a, "kill", 1, hidden=not seen)
        sabotaged = sabotage_on(prev) or sabotage_on(state)
        for k in new_entries(prev, state, "kills"):   # who killed: the killer's own action
            killer = f"player_{int(k['killer'])}"
            pay(killer, "own_kill", 1)
            pay(killer, "sabotage_kill", int(sabotaged))
        for f in new_entries(prev, state, "failed_kills"):   # a protection blocked the kill: deferred, since we could not confirm the game tells the angel at once
            if int(f.get("protected_by", -1)) >= 0:
                pay(f"player_{int(f['protected_by'])}", "guardian_save", 1, hidden=True)

        # ---- meeting call (the caller's own action)
        call = meeting_call(prev, state)
        if call is not None:
            caller, body = call
            pay(caller, "body_reported" if body >= 0 else "emergency_called", 1)

        # ---- meeting result (the step it appears)
        if results is not None:
            ex = exiled_id(results)
            ex_role = cur[ex]["role"] if ex in cur else None
            if ex in out:
                pay(ex, "self_ejected", 1)
            if ex_role == "impostor":
                confirmed = ejects_confirmed(results, state)   # the game shows it only with "Confirm Ejects"
                for a in crew:
                    pay(a, "ejected_impostor", 1, hidden=not confirmed)
            elif ex_role == "crew":
                for a in imps:   # impostors know who their teammates are
                    pay(a, "ejected_crewmate", 1)
            for a in imps:
                if cur[a]["alive"] and a != ex:
                    pay(a, "undetected", 1)
            for v in results.get("voters") or []:   # null with anonymous votes
                voter, target = f"player_{int(v['voter'])}", int(v["target"])
                if voter not in out:
                    continue
                if target < 0:
                    pay(voter, "vote_skip", 1)
                elif cur[voter]["role"] == "crew":
                    hit = cur.get(f"player_{target}", {}).get("role") == "impostor"
                    pay(voter, "vote_correct" if hit else "vote_wrong", 1, hidden=True)

        # ---- sabotage (the alert everyone sees)
        was, now_on = sabotage_on(prev), sabotage_on(state)
        if now_on and not was:
            by = sabotage_by(state)
            for a in ([by] if by else imps):   # who started it, when the game says it; otherwise the whole team
                pay(a, "sabotage_started", 1)
        if was and not now_on and prev["phase"] == "playing" and state["phase"] == "playing":
            for a in crew:
                pay(a, "sabotage_repaired", 1)

        # ---- vents and role abilities (the state changed)
        protects = self._protections(cur, old, agents)
        interrogated: dict[str, int] = {}
        for e in new_entries(prev, state, "interrogations"):   # the Detective's own action
            d = f"player_{int(e['detective'])}"
            interrogated[d] = interrogated.get(d, 0) + 1
        spirit_sent: dict[str, int] = {}
        for e in new_entries(prev, state, "spirit_messages"):   # the Spirit Guide's own action
            s = f"player_{int(e['sender'])}"
            spirit_sent[s] = spirit_sent.get(s, 0) + 1
        dissolved: dict[str, int] = {}
        for e in new_entries(prev, state, "dissolves"):   # the Viper's own kill, unreported until the room's dissolve time (the Viper knows both)
            v = f"player_{int(e['viper'])}"
            dissolved[v] = dissolved.get(v, 0) + 1
        for e in new_entries(prev, state, "noisemaker_alerts"):   # the Noisemaker's own death (its alert is not counted in `ability_used`)
            pay(f"player_{int(e['noisemaker'])}", "noisemaker_alert", 1)
        for a in agents:
            p, q = cur[a], old[a]
            rt = p.get("role_type")
            entered = bool(p.get("in_vent")) and not q.get("in_vent")
            if entered and p["role"] == "impostor":
                pay(a, "vented", 1)
            used = {
                "engineer_vent": int(entered and rt == "Engineer"),
                "shapeshift": int(rt == "Shapeshifter" and bool(p.get("shifted_as")) and not q.get("shifted_as")),
                "vanish": int(rt == "Phantom" and bool(p.get("invisible")) and not q.get("invisible")),
                "tracker_track": int(rt == "Tracker" and bool(p.get("tracking")) and not q.get("tracking")),
                "guardian_protect": protects.get(a, 0),
                "scientist_vitals": int(rt == "Scientist" and p.get("vitals") is not None and q.get("vitals") is None),
                "judge_overrule": int(rt == "Judge" and bool(p.get("overruled")) and not q.get("overruled")),
                "detective_interrogate": interrogated.get(a, 0),
                "spirit_message": spirit_sent.get(a, 0),
                "viper_ability": dissolved.get(a, 0),
            }
            for name, n in used.items():
                pay(a, name, n)
            pay(a, "ability_used", sum(used[t] for t in ABILITY_TERMS))

        # ---- chat during a meeting (lab rewards)
        if ("chat_sent" in w or "accused_impostor" in w) and "meeting" in (prev["phase"], state["phase"]):
            before = prev.get("chat", [])
            for m in state.get("chat", []):
                sender = m.get("from")
                if m in before or sender not in out:
                    continue
                pay(sender, "chat_sent", 1)
                if cur[sender]["role"] == "crew" and self._names_impostor(str(m.get("text", "")), cur):
                    pay(sender, "accused_impostor", 1, hidden=True)   # whether the named player is an impostor is hidden

        # ---- outcome breakdown (the game's end reason)
        if state["phase"] == "ended" and state.get("winner") in ("crew", "impostor"):
            reason = str(state.get("end_reason") or "")
            for name, part in WIN_REASONS.items():
                if part in reason:
                    for a in agents:
                        pay(a, name, int(cur[a]["role"] == state["winner"]))

        # ---- the deferred terms wait for the episode's last step
        for a in agents:
            held = self.pending.setdefault(a, {})
            for k, v in out[a]["deferred"].items():
                held[k] = held.get(k, 0.0) + v
            if final:
                out[a]["released"] = self.pending.get(a, {})
                self.pending[a] = {}
        return out

    @staticmethod
    def _protections(cur: dict[str, dict[str, Any]], old: dict[str, dict[str, Any]], agents: list[str]) -> dict[str, int]:
        """Guardian Angel protections applied in this step, by Guardian Angel. The mod's `protected_by` names the Guardian Angel. Without it (an older state) the state says
        who became protected, not by whom: with one Guardian Angel it is that one; with several, the ones whose ability cooldown restarted in the step (only when they
        match the new protections one to one; otherwise nobody is credited)."""
        fresh = [pid for pid, p in cur.items() if p.get("protected_by_guardian") and not old[pid].get("protected_by_guardian")]
        if fresh and all(int(cur[pid].get("protected_by") if cur[pid].get("protected_by") is not None else -1) >= 0 for pid in fresh):
            out: dict[str, int] = {}
            for pid in fresh:
                ga = f"player_{int(cur[pid]['protected_by'])}"
                out[ga] = out.get(ga, 0) + 1
            return out
        newly = len(fresh)
        angels = [a for a in agents if cur[a].get("role_type") == "GuardianAngel"]
        if not newly or not angels:
            return {}
        if len(angels) == 1:
            return {angels[0]: newly}

        def cd(p: dict[str, Any]) -> float:
            return float((p.get("cooldowns") or {}).get("ability", 0.0) or 0.0)

        risers = [a for a in angels if cd(cur[a]) > cd(old[a]) + 1e-6]
        return {a: 1 for a in risers} if len(risers) == newly else {}
