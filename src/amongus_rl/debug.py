"""Debug / validation mode of the environment: `parallel_env(debug=True)` (or `debug="strict"`, which raises at the first problem).

At every `reset()` and `step()` it cross-checks what the agent is given against the mod's own state, so a wrong observation, a leak of hidden information or a wrong reward shows up
BEFORE a long training run. It never changes what the agent receives; with `debug=False` (the default) none of this code runs.

What is checked (each problem has a code, listed in `CHECKS`):
  observation  the vector against the state it was built from (position, life, role, tasks left, phase), the other players' slots (a visible one has the right relative position, life and
               team; a hidden one carries NOTHING; a crewmate never sees who the impostors are; nobody is visible beyond their light radius), the action mask (the dead cannot kill or report,
               nothing but a movement-less no-op is forced) and the task list against the per-player counters;
  state        the game itself behaves: the tick moves forward, phases follow the allowed order, nobody comes back to life, tasks done never go down or past the total, roles do not change,
               the winner appears exactly when the match ends and is explained by the numbers (all tasks done / no impostor left / impostors at least as many as the crew); the hidden
               facts the rewards read agree with the rest of the state (a reported kill's victim is dead and its killer an impostor, a blocked kill's victim is alive, a reported body is
               a dead player, a protection names a Guardian Angel);
  reward       each agent's reward is the sum of its named terms (`outcome` and the intermediate terms), the outcome is +1/-1 by team only on the step the match ends (and only once),
               truncation pays no outcome, without intermediate rewards every other step pays exactly 0, every intermediate term accrues what the step's state explains, and the
               no-leak rule holds: a term the player cannot know yet is never paid before the episode's last step, and on that step everything deferred is paid exactly once.

Every step's `infos[agent]["debug"]` has `reward_terms` (the named parts of the reward), `reward_deferred` (terms accrued in this step but held back by the no-leak rule),
`reward_released` (held terms paid in this step: only on the last one), `reward_pending` (held so far) and `issues` (this step's problems, empty when all is well).
`env.debug_report()` summarises the run.
Problems that may be legitimate game behaviour are marked `warning:` and never raise in strict mode.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from . import protocol
from .layout import PHASES, SABOTAGE_FIELDS, task_row_type
from .rewards import ALWAYS_DEFERRED, WIN_REASONS, ejects_confirmed, exiled_id, new_results, sabotage_on, taskbar_always

if TYPE_CHECKING:  # pragma: no cover
    from .env import AmongUsParallelEnv

TOL = 1e-4          # float32 observation vs the state's float64
_NEXT_PHASES = {"lobby": {"lobby", "playing", "meeting", "ended"}, "playing": {"playing", "meeting", "ended"}, "meeting": {"meeting", "playing", "ended"}, "ended": {"ended"}}

CHECKS = {
    "obs.space": "the observation is inside the declared observation space",
    "obs.position": "the player's own position in the vector equals the state's position / map size",
    "obs.alive": "the 'alive' flag equals the state's",
    "obs.role": "the crew/impostor flags equal the state's role",
    "obs.role_type": "the role one-hot equals the state's role type",
    "obs.tasks_left": "tasks left equals (total - done) / total",
    "obs.phase": "the phase one-hot equals the state's phase",
    "obs.slot": "a visible player's relative position, life and team equal the state's",
    "obs.leak.hidden": "a player out of view carries no position or life",
    "obs.leak.range": "nobody is visible farther than the viewer's light radius (alive, not in a meeting)",
    "obs.leak.door": "nobody is visible through a closed door (alive, not in a meeting; only with the `map` observation on)",
    "obs.leak.teammate": "a crewmate is never told who the impostors are",
    "obs.leak.undrawn": "a living player is never shown someone the game does not draw for them",
    "obs.leak.sabotage": "a crewmate is not told the sabotage cooldown, nor of a closed door it does not see (farther than its light radius, or during a meeting)",
    "obs.leak.comms": "with communications sabotaged a crewmate's task list shows only the repair",
    "obs.mask": "the action mask is consistent (dead cannot kill or report; no kill outside the match; the no-op of each part is valid)",
    "obs.tasks": "the task list has the player's tasks (the repair of an active sabotage is one more line and is not counted) and as many done as the state counts",
    "state.tick": "the tick never goes backwards",
    "state.phase": "phases follow the allowed order (a match that ended stays ended)",
    "state.alive": "nobody comes back to life",
    "state.tasks": "tasks done never decrease and never exceed the total",
    "state.role": "roles do not change during a match",
    "state.winner": "the winner shows up exactly when the match ends",
    "state.kills": "a new kill in `kills` has a dead victim that was alive and an impostor killer; a new blocked kill in `failed_kills` has a living victim",
    "state.meeting.body": "the body a meeting was called for (`meeting.body`) is a dead player",
    "state.protected_by": "a player's `protected_by` names a Guardian Angel",
    "warning:state.winner.unexplained": "the winner is explained by tasks done, the players left or an active sabotage (a warning: the game has other ways to end)",
    "reward.sum": "the reward is the sum of its named terms",
    "reward.finite": "rewards are finite numbers",
    "reward.outcome": "the outcome term is +1/-1 by team when the match ends with a winner, 0 otherwise",
    "reward.outcome.twice": "the outcome is paid once per episode",
    "reward.intermediate": "each intermediate term accrues (paid now + deferred) its configured weight times what happened in the step",
    "reward.unexplained": "without intermediate rewards, every step before the end pays exactly 0",
    "reward.term.unknown": "only `outcome` and the intermediate terms that were turned on are paid or deferred",
    "reward.deferred.early": "a term the player cannot know yet is never paid before the episode's last step (no-leak rule)",
    "reward.deferred.release": "held terms are paid only on the episode's last step, all of them, exactly once",
}


def _through(a: list[float], b: list[float], box: list[float]) -> bool:
    """The segment a-b crosses the diagonal of `box`: a closed door's light blocker is a line. Written apart from the environment's own test (`localmap`), so that one checks the other."""
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    c, d = box[:2], box[2:]
    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0



class DebugViolation(AssertionError):
    """Raised by `debug="strict"` at the first problem (not for `warning:` ones)."""


class Validator:
    """The checks of `parallel_env(debug=...)`: the environment calls them at every reset and step, and they count every problem found (`report`)."""

    def __init__(self, env: "AmongUsParallelEnv", strict: bool = False):
        self.env = env
        self.strict = strict
        self.counts: Counter[str] = Counter()
        self.examples: dict[str, str] = {}
        self.steps = 0
        self._paid = False
        self._held: dict[str, dict[str, float]] = {}   # what the environment said it deferred in this episode, per agent and term

    # ------------------------------------------------------------------ bookkeeping
    def start_episode(self) -> None:
        """A new episode: its outcome has not been paid yet and nothing is held."""
        self._paid = False
        self._held = {}

    def _flag(self, out: list[str], code: str, msg: str) -> None:
        """Records a problem: in this step's list, in the counts and (the first time) as the code's example."""
        out.append(f"{code}: {msg}")
        self.counts[code] += 1
        self.examples.setdefault(code, msg)

    def finish_step(self, issues: list[str]) -> None:
        """Ends a checked step; in strict mode, raises `DebugViolation` if it had any problem that is not a warning."""
        self.steps += 1
        if self.strict:
            hard = [i for i in issues if not i.startswith("warning:")]
            if hard:
                raise DebugViolation("; ".join(hard))

    def report(self) -> dict[str, Any]:
        """Summary of the run: how many steps were checked and every problem found, with its first example."""
        errors = {k: v for k, v in self.counts.items() if not k.startswith("warning:")}
        return {"steps_checked": self.steps, "ok": not errors, "problems": dict(self.counts), "first_examples": dict(self.examples),
                "checks": len(CHECKS)}

    # ------------------------------------------------------------------ observations
    def check_observations(self, state: dict[str, Any], observations: dict[str, dict[str, np.ndarray]]) -> dict[str, list[str]]:
        """Cross-checks each agent's observation against the state it was built from; returns each agent's problems (also counted in the report)."""
        players = state["players"]
        out: dict[str, list[str]] = {}
        for a, o in observations.items():
            issues: list[str] = []
            out[a] = issues
            me = next((p for p in players if p["id"] == a), None)
            if me is None:
                self._flag(issues, "obs.slot", f"{a} has no player in the state")
                continue
            self._check_space(issues, a, o)
            self._check_own_fields(issues, a, o, me, state)
            self._check_slots(issues, a, o, me, state)
            self._check_sabotage(issues, a, o, me, state)
            self._check_mask(issues, a, o, me, state)
            self._check_task_list(issues, a, o, me)
            info = state.get("sabotage_info") or {}
            if info.get("active") and info.get("kind") == "comms" and me["role"] != "impostor":
                shown = [task_row_type(r) for r in o["tasks"] if r[0] > 0.5 and task_row_type(r) not in protocol.SABOTAGE_TASK_TYPES]
                if shown:
                    self._flag(issues, "obs.leak.comms", f"{a} is a crewmate and still gets its tasks with communications sabotaged: {shown}")
        return out

    def _check_space(self, issues: list[str], a: str, o: dict[str, np.ndarray]) -> None:
        try:
            if not self.env.observation_space(a).contains(o):
                self._flag(issues, "obs.space", f"{a}'s observation is outside the declared space")
        except Exception as exc:  # noqa: BLE001
            self._flag(issues, "obs.space", f"could not test {a}'s observation against its space: {exc}")

    def _check_own_fields(self, issues: list[str], a: str, o: dict[str, np.ndarray], me: dict[str, Any], state: dict[str, Any]) -> None:
        """The player's own fields: position, life, team, role type, tasks left and phase."""
        lay, ms = self.env.layout, self.env.map_size
        sv = lay.self_view(o["obs"])
        is_imp = me["role"] == "impostor"
        if abs(sv["x"] - me["pos"][0] / ms) > TOL or abs(sv["y"] - me["pos"][1] / ms) > TOL:
            self._flag(issues, "obs.position", f"{a}: obs ({sv['x']:.4f}, {sv['y']:.4f}) vs state ({me['pos'][0] / ms:.4f}, {me['pos'][1] / ms:.4f})")
        if sv["alive"] != float(bool(me["alive"])):
            self._flag(issues, "obs.alive", f"{a}: obs {sv['alive']} vs state {me['alive']}")
        if (sv["is_impostor"], sv["is_crew"]) != (float(is_imp), float(not is_imp)):
            self._flag(issues, "obs.role", f"{a}: obs impostor={sv['is_impostor']} crew={sv['is_crew']} vs state role {me['role']}")
        role_vec = [sv[f"role_{r}"] for r in protocol.ROLE_TYPES]
        if me.get("role_type") in protocol.ROLE_TYPES:
            if role_vec != [float(me["role_type"] == r) for r in protocol.ROLE_TYPES]:
                self._flag(issues, "obs.role_type", f"{a}: role one-hot {role_vec} vs state {me.get('role_type')}")
        elif any(role_vec):
            self._flag(issues, "obs.role_type", f"{a}: role one-hot set for an unknown role type {me.get('role_type')!r}")
        total = me["tasks_total"]
        expected_left = (total - me["tasks_done"]) / total if total else 0.0
        if abs(sv["tasks_left"] - expected_left) > TOL:
            self._flag(issues, "obs.tasks_left", f"{a}: obs {sv['tasks_left']:.4f} vs state {expected_left:.4f} ({me['tasks_done']}/{total})")
        phase_vec = [sv[f"ph_{ph}"] for ph in PHASES]
        if phase_vec != [float(state["phase"] == ph) for ph in PHASES]:
            self._flag(issues, "obs.phase", f"{a}: phase one-hot {phase_vec} vs state {state['phase']!r}")

    def _check_slots(self, issues: list[str], a: str, o: dict[str, np.ndarray], me: dict[str, Any], state: dict[str, Any]) -> None:
        """The other players' slots: a visible one matches the state; a hidden one carries nothing; nothing leaks (range, players the game does not draw, teammates)."""
        env = self.env
        lay = env.layout
        rs = env.map_size * lay.rel_scale
        is_imp = me["role"] == "impostor"
        others = [p for p in state["players"] if p["id"] != a]
        r_light = env._light_radius(me)
        doors = [d for d in (state.get("sabotage_info") or {}).get("doors") or [] if d.get("shadow")]
        for row, p in zip(lay.slots(o["obs"]), others):
            vis, rx, ry, alive, team, _spoke = (float(v) for v in row)
            dx, dy = p["pos"][0] - me["pos"][0], p["pos"][1] - me["pos"][1]
            if vis > 0.5:
                if abs(rx * rs - dx) > 1e-3 or abs(ry * rs - dy) > 1e-3 or alive != float(bool(p["alive"])) or team != float(is_imp and p["role"] == "impostor"):
                    self._flag(issues, "obs.slot", f"{a} sees {p['id']}: obs rel ({rx * rs:.3f}, {ry * rs:.3f}) alive {alive} team {team} vs state rel ({dx:.3f}, {dy:.3f}) alive {p['alive']} role {p['role']}")
                if me["alive"] and state["phase"] != "meeting" and math.hypot(dx, dy) > r_light + 0.05:
                    self._flag(issues, "obs.leak.range", f"{a} sees {p['id']} at {math.hypot(dx, dy):.2f} but its light radius is {r_light:.2f}")
                if me["alive"] and state["phase"] != "meeting" and env._localmap is not None and any(_through(me["pos"], p["pos"], d["shadow"]) for d in doors):
                    self._flag(issues, "obs.leak.door", f"{a} sees {p['id']} through a closed door")
                if me["alive"] and state["phase"] != "meeting" and (not p["alive"] or p.get("in_vent") or p.get("invisible")):
                    why = "a ghost" if not p["alive"] else "inside a vent" if p.get("in_vent") else "invisible"
                    self._flag(issues, "obs.leak.undrawn", f"{a} is alive and is shown {p['id']}, which the game does not draw for it ({why})")
            elif rx != 0.0 or ry != 0.0 or alive != 0.0:
                self._flag(issues, "obs.leak.hidden", f"{a}: {p['id']} is out of view but the slot says rel ({rx:.3f}, {ry:.3f}) alive {alive}")
            if not is_imp and team != 0.0:
                self._flag(issues, "obs.leak.teammate", f"{a} is a crewmate and is told {p['id']} is a teammate")

    def _check_sabotage(self, issues: list[str], a: str, o: dict[str, np.ndarray], me: dict[str, Any], state: dict[str, Any]) -> None:
        """What a crewmate is told about sabotage: the alert, but neither the system's cooldown nor a closed door out of its sight."""
        if me["role"] == "impostor":
            return
        v = dict(zip(SABOTAGE_FIELDS, o["sabotage"]))
        if v["cooldown"] != 0.0:
            self._flag(issues, "obs.leak.sabotage", f"{a} is a crewmate and is told the sabotage cooldown ({v['cooldown']:.2f})")
        told = {k for k in range(protocol.N_DOORS) if v[f"door_{k}"] > 0.5}
        if not told:
            return
        reach = math.inf if not me["alive"] else self.env._light_radius(me) + 0.05
        doors = (state.get("sabotage_info") or {}).get("doors", []) if state["phase"] != "meeting" else []
        near = {int(d["slot"]) for d in doors if math.hypot(d["pos"][0] - me["pos"][0], d["pos"][1] - me["pos"][1]) <= reach}
        if told - near:
            self._flag(issues, "obs.leak.sabotage", f"{a} is a crewmate and is told of closed doors it cannot see: slots {sorted(told - near)}")

    def _check_mask(self, issues: list[str], a: str, o: dict[str, np.ndarray], me: dict[str, Any], state: dict[str, Any]) -> None:
        """The action mask: the dead cannot kill or report, no kill outside the match, and the no-op of every part is valid."""
        mk = o["action_mask"]
        btn = {name: bool(mk["buttons"][i]) for i, name in enumerate(protocol.BUTTONS)}
        if not me["alive"] and (btn["kill"] or btn["report"]):
            self._flag(issues, "obs.mask", f"{a} is dead but the mask allows kill={btn['kill']} report={btn['report']}")
        if state["phase"] != "playing" and btn["kill"]:
            self._flag(issues, "obs.mask", f"{a}: kill is allowed in phase {state['phase']!r}")
        for part in ("move", "mouse_event", "target", "sabotage", "vent_to"):
            if not mk[part][0]:
                self._flag(issues, "obs.mask", f"{a}: the no-op of `{part}` is masked out")
        if not mk["images"][:, 0].all():
            self._flag(issues, "obs.mask", f"{a}: the empty image slot is masked out")

    def _check_task_list(self, issues: list[str], a: str, o: dict[str, np.ndarray], me: dict[str, Any]) -> None:
        """A crewmate's task list has its tasks (the repair of an active sabotage is one more line, not counted) and as many done as the state counts."""
        is_imp = me["role"] == "impostor"
        total = me["tasks_total"]
        if not is_imp and total:
            rows = o["tasks"]
            repair = np.array([task_row_type(r) in protocol.SABOTAGE_TASK_TYPES for r in rows])
            present = (rows[:, 0] > 0.5) & ~repair
            n = int(present.sum())
            if n:
                done_rows = int(rows[present, 1].sum())
                if n != min(total, rows.shape[0]) or (n == total and done_rows != me["tasks_done"]):
                    self._flag(issues, "obs.tasks", f"{a}: list has {n} tasks (not counting sabotage repairs), {done_rows} done; state counts {me['tasks_done']}/{total}")

    # ------------------------------------------------------------------ the game's own state
    def check_transition(self, prev: dict[str, Any] | None, state: dict[str, Any]) -> list[str]:
        """The game's own state from one step to the next: tick, phase order, life, tasks, roles and the winner."""
        issues: list[str] = []
        if prev is None:
            return issues
        if state["tick"] < prev["tick"]:
            self._flag(issues, "state.tick", f"{prev['tick']} -> {state['tick']}")
        if state["phase"] not in _NEXT_PHASES.get(prev["phase"], {state["phase"]}):
            self._flag(issues, "state.phase", f"{prev['phase']} -> {state['phase']}")
        before = {p["id"]: p for p in prev["players"]}
        for p in state["players"]:
            q = before.get(p["id"])
            if q is None:
                continue
            if p["alive"] and not q["alive"]:
                self._flag(issues, "state.alive", f"{p['id']} was dead and is alive again")
            if p["tasks_done"] < q["tasks_done"] or p["tasks_done"] > p["tasks_total"]:
                self._flag(issues, "state.tasks", f"{p['id']}: {q['tasks_done']} -> {p['tasks_done']} of {p['tasks_total']}")
            if p["role"] != q["role"]:
                self._flag(issues, "state.role", f"{p['id']}: {q['role']} -> {p['role']}")
        self._check_facts(issues, prev, state)
        ended = state["phase"] == "ended"
        winner = state.get("winner")
        if (ended and winner not in ("crew", "impostor")) or (not ended and winner in ("crew", "impostor")):
            self._flag(issues, "state.winner", f"phase {state['phase']!r} with winner {winner!r}")
        elif ended:
            crew = [p for p in state["players"] if p["role"] == "crew"]
            imps = [p for p in state["players"] if p["role"] == "impostor"]
            crew_alive, imp_alive = sum(bool(p["alive"]) for p in crew), sum(bool(p["alive"]) for p in imps)
            all_tasks = bool(crew) and sum(p["tasks_total"] for p in crew) > 0 and sum(p["tasks_done"] for p in crew) >= sum(p["tasks_total"] for p in crew)
            sabotage = bool(prev.get("sabotage_active")) or bool(state.get("sabotage_active"))   # a reactor or oxygen sabotage nobody fixed ends the match for the impostors
            ok = (all_tasks or imp_alive == 0) if winner == "crew" else (imp_alive >= crew_alive or sabotage)
            if not ok:
                self._flag(issues, "warning:state.winner.unexplained",
                           f"{winner} won with {crew_alive} crew and {imp_alive} impostors alive, crew tasks {sum(p['tasks_done'] for p in crew)}/{sum(p['tasks_total'] for p in crew)}")
        return issues

    def _check_facts(self, issues: list[str], prev: dict[str, Any], state: dict[str, Any]) -> None:
        """The hidden facts the rewards read (`kills`, `failed_kills`, `meeting.body`, `protected_by`) against the rest of the state."""
        cur = {p["id"]: p for p in state["players"]}
        old = {p["id"]: p for p in prev["players"]}
        before = prev.get("kills") or []
        for k in state.get("kills") or []:
            if k in before:
                continue
            killer, victim = cur.get(f"player_{int(k['killer'])}"), cur.get(f"player_{int(k['victim'])}")
            was = old.get(f"player_{int(k['victim'])}", victim)
            if victim is None or victim["alive"] or (was is not None and not was["alive"]) or killer is None or killer["role"] != "impostor":
                self._flag(issues, "state.kills", f"kill {k}: victim alive {None if victim is None else victim['alive']} (was {None if was is None else was['alive']}), "
                                                  f"killer role {None if killer is None else killer['role']}")
        before = prev.get("failed_kills") or []
        for f in state.get("failed_kills") or []:
            victim = cur.get(f"player_{int(f['victim'])}")
            if f not in before and (victim is None or not victim["alive"]):
                self._flag(issues, "state.kills", f"blocked kill {f}: the victim is not alive")
        m = state.get("meeting") or {}
        body = int(m.get("body", -1) if m.get("body") is not None else -1)
        if m.get("active") and body >= 0 and cur.get(f"player_{body}", {}).get("alive", False):
            self._flag(issues, "state.meeting.body", f"the meeting was called for the body of player_{body}, which is alive")
        for p in state["players"]:
            ga = p.get("protected_by")
            if ga is not None and int(ga) >= 0 and cur.get(f"player_{int(ga)}", {}).get("role_type") not in ("GuardianAngel", None):
                self._flag(issues, "state.protected_by", f"{p['id']} is protected by player_{int(ga)}, a {cur.get(f'player_{int(ga)}', {}).get('role_type')}")

    # ------------------------------------------------------------------ rewards
    def check_rewards(self, prev: dict[str, Any], state: dict[str, Any], rewards: dict[str, float], terms: dict[str, dict[str, float]],
                      detail: dict[str, dict[str, dict[str, float]]] | None = None) -> list[str]:
        """Each agent's reward against its named terms and what happened in the step (the outcome, tasks done, deaths...). `detail` (the environment's split of each term
        into paid now / deferred / released) adds the no-leak checks."""
        issues: list[str] = []
        env = self.env
        roles = {p["id"]: p["role"] for p in state["players"]}
        ended_with_winner = state["phase"] == "ended" and state.get("winner") in ("crew", "impostor")
        final = state["phase"] == "ended" or state["tick"] >= env.max_cycles
        cfg = env.intermediate_rewards
        if ended_with_winner:
            if self._paid:
                self._flag(issues, "reward.outcome.twice", "the outcome was already paid in this episode")
            self._paid = True
        for a, r in rewards.items():
            t = terms.get(a, {})
            if not math.isfinite(r):
                self._flag(issues, "reward.finite", f"{a}: {r}")
                continue
            if abs(r - sum(t.values())) > 1e-9:
                self._flag(issues, "reward.sum", f"{a}: reward {r} vs terms {t}")
            want = (1.0 if roles[a] == state["winner"] else -1.0) if ended_with_winner else 0.0
            if abs(t.get("outcome", 0.0) - want) > 1e-9:
                self._flag(issues, "reward.outcome", f"{a} ({roles[a]}): outcome {t.get('outcome', 0.0)} but expected {want} (phase {state['phase']!r}, winner {state.get('winner')!r})")
            if not cfg and not ended_with_winner and r != 0.0:
                self._flag(issues, "reward.unexplained", f"{a} got {r} with no intermediate rewards and no winner")
            part = (detail or {}).get(a)
            if part is None:   # no split given: everything paid counts as accrued now
                now, held, released = {k: v for k, v in t.items() if k != "outcome"}, {}, {}
            else:
                now, held, released = part.get("now", {}), part.get("deferred", {}), part.get("released", {})
                for k in (set(t) | set(now) | set(released)) - {"outcome"}:
                    if abs(t.get(k, 0.0) - now.get(k, 0.0) - released.get(k, 0.0)) > 1e-9:
                        self._flag(issues, "reward.sum", f"{a}: term {k} paid {t.get(k, 0.0)} but now {now.get(k, 0.0)} + released {released.get(k, 0.0)}")
            unknown = (set(t) | set(held)) - {"outcome"} - set(cfg)
            if unknown:
                self._flag(issues, "reward.term.unknown", f"{a}: {sorted(unknown)} paid or held but not turned on ({sorted(cfg)})")
            for k, v in self._expected(prev, state, a, cfg).items():
                got = now.get(k, 0.0) + held.get(k, 0.0)
                if abs(got - v) > 1e-9:
                    self._flag(issues, "reward.intermediate", f"{a}: {k} accrued {got} (now {now.get(k, 0.0)}, deferred {held.get(k, 0.0)}), expected {v}")
            if part is not None:
                self._check_deferral(issues, prev, state, a, now, held, released, final)
        return issues

    def _expected(self, prev: dict[str, Any], state: dict[str, Any], a: str, cfg: dict[str, float]) -> dict[str, float]:
        """What the turned-on terms must accrue (paid now + deferred) for agent `a` in this step, recomputed from the state on its own (the terms whose signal is a plain
        state change; the others are covered by the no-leak checks)."""
        cur = {p["id"]: p for p in state["players"]}
        old = {p["id"]: p for p in prev["players"]}
        me = cur[a]
        was = old.get(a, me)
        crew, imp = me["role"] == "crew", me["role"] == "impostor"
        rt = me.get("role_type")
        entered = bool(me.get("in_vent")) and not was.get("in_vent")
        done = sum(p["tasks_done"] for p in state["players"]) - sum(p["tasks_done"] for p in prev["players"])
        deaths = sum(bool(p["alive"]) for p in prev["players"]) - sum(bool(p["alive"]) for p in state["players"])
        started = sabotage_on(state) and not sabotage_on(prev)
        by_n = (state.get("sabotage_info") or {}).get("by")
        by = f"player_{int(by_n)}" if by_n is not None and int(by_n) >= 0 else None
        events = {
            "task_done": done if crew else 0,
            "kill": deaths if imp else 0,
            "own_task_done": (me["tasks_done"] - was["tasks_done"]) if crew else 0,
            "alive": int(bool(me["alive"])),
            "death": int(bool(was["alive"]) and not me["alive"]),
            "vented": int(entered and imp),
            "engineer_vent": int(entered and rt == "Engineer"),
            "shapeshift": int(rt == "Shapeshifter" and bool(me.get("shifted_as")) and not was.get("shifted_as")),
            "vanish": int(rt == "Phantom" and bool(me.get("invisible")) and not was.get("invisible")),
            "tracker_track": int(rt == "Tracker" and bool(me.get("tracking")) and not was.get("tracking")),
            "scientist_vitals": int(rt == "Scientist" and me.get("vitals") is not None and was.get("vitals") is None),
            "judge_overrule": int(rt == "Judge" and bool(me.get("overruled")) and not was.get("overruled")),
            "sabotage_started": int(started and (a == by if by else imp)),   # who started it when the game says it, else the whole team
            "sabotage_repaired": int(crew and sabotage_on(prev) and not sabotage_on(state) and prev["phase"] == state["phase"] == "playing"),
        }
        before = prev.get("kills") or []
        mine = [k for k in state.get("kills") or [] if k not in before and f"player_{int(k['killer'])}" == a]
        events["own_kill"] = len(mine)
        events["sabotage_kill"] = len(mine) if (sabotage_on(prev) or sabotage_on(state)) else 0
        before = prev.get("failed_kills") or []
        n = int(a.split("_")[1])
        events["detective_interrogate"] = sum(1 for e in state.get("interrogations") or [] if e not in (prev.get("interrogations") or []) and int(e["detective"]) == n)
        events["spirit_message"] = sum(1 for e in state.get("spirit_messages") or [] if e not in (prev.get("spirit_messages") or []) and int(e["sender"]) == n)
        events["viper_ability"] = sum(1 for e in state.get("dissolves") or [] if e not in (prev.get("dissolves") or []) and int(e["viper"]) == n)
        events["noisemaker_alert"] = sum(1 for e in state.get("noisemaker_alerts") or [] if e not in (prev.get("noisemaker_alerts") or []) and int(e["noisemaker"]) == n)
        events["guardian_save"] = sum(1 for f in state.get("failed_kills") or [] if f not in before and int(f.get("protected_by", -1)) == int(a.split("_")[1]))
        m, mo = state.get("meeting") or {}, prev.get("meeting") or {}
        called = bool(m.get("active")) and "body" in m and int(m.get("reporter", -1)) == int(a.split("_")[1]) and not (mo.get("active") and int(mo.get("reporter", -1)) >= 0)
        events["body_reported"] = int(called and int(m["body"]) >= 0)
        events["emergency_called"] = int(called and int(m["body"]) < 0)
        reason = str(state.get("end_reason") or "")
        won = state["phase"] == "ended" and state.get("winner") == me["role"]
        for name, key in WIN_REASONS.items():
            events[name] = int(won and key in reason)
        return {k: cfg[k] * n for k, n in events.items() if k in cfg}

    def _check_deferral(self, issues: list[str], prev: dict[str, Any], state: dict[str, Any], a: str, now: dict[str, float], held: dict[str, float],
                        released: dict[str, float], final: bool) -> None:
        """The no-leak rule: hidden information is never paid before the episode's last step; on that step every held amount is paid, once."""
        cfg = self.env.intermediate_rewards
        mine = self._held.setdefault(a, {})
        for k, v in held.items():
            mine[k] = mine.get(k, 0.0) + v
        if not final:
            if released:
                self._flag(issues, "reward.deferred.release", f"{a}: {released} released before the episode's last step")
            for k in ALWAYS_DEFERRED:
                if now.get(k):
                    self._flag(issues, "reward.deferred.early", f"{a}: {k} = {now[k]} paid before the end (it depends on hidden roles)")
            res = new_results(prev, state)
            if now.get("ejected_impostor") and (res is None or not ejects_confirmed(res, state)):
                self._flag(issues, "reward.deferred.early", f"{a}: ejected_impostor paid now but the game did not confirm the ejection")
            cur = {p["id"]: p for p in state["players"]}
            old = {p["id"]: p for p in prev["players"]}
            if now.get("task_done") and not taskbar_always(state):
                own = cur[a]["tasks_done"] - old.get(a, cur[a])["tasks_done"]
                if now["task_done"] > cfg["task_done"] * own + 1e-9:
                    self._flag(issues, "reward.deferred.early", f"{a}: task_done {now['task_done']} paid now counts other players' tasks, but the room's task bar does not update always")
            if now.get("kill"):
                seen = self._deaths_seen(prev, state, a)
                if now["kill"] > cfg["kill"] * seen + 1e-9:
                    self._flag(issues, "reward.deferred.early", f"{a}: kill {now['kill']} paid now but it saw only {seen} of the step's deaths")
        else:
            if any(abs(released.get(k, 0.0) - v) > 1e-9 for k, v in mine.items()) or set(released) - set(mine):
                self._flag(issues, "reward.deferred.release", f"{a}: released {released} on the last step but held {mine}")
            self._held[a] = {}

    def _deaths_seen(self, prev: dict[str, Any], state: dict[str, Any], a: str) -> int:
        """Deaths of this step that agent `a` could know at once: an ejection (public), or a death in its field of view (a ghost sees the whole ship)."""
        env = self.env
        cur = {p["id"]: p for p in state["players"]}
        old = {p["id"]: p for p in prev["players"]}
        exiled = exiled_id((state.get("meeting") or {}).get("results"))
        me_old, me_now = old.get(a, cur[a]), cur[a]
        n = 0
        for pid, p in cur.items():
            q = old.get(pid, p)
            if q["alive"] and not p["alive"]:
                n += int(pid == exiled or not me_old["alive"] or env._in_view(me_old, q["pos"]) or env._in_view(me_now, p["pos"]))
        return n
