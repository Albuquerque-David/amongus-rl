"""Meetings: say what it knows, listen to the others, vote. A crewmate only says what is true; an impostor lies.

The lines have a fixed form, so that the other bots can read them back (`read_message`). A message in any other words still counts as an opinion if it accuses someone."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from ..botapi import Act, Percept
from ..protocol import MAX_CHAT
from .floorplan import FloorPlan, spoken
from .levels import STEPS_PER_SECOND as SECOND
from .memory import CERTAIN, CLAIMS, Memory

_KILLED, _VENTED = re.compile(r"\bi saw (.+?) (?:kill|murder)", re.I), re.compile(r"\bi saw (.+?) (?:use|using|enter|leave|in) (?:a |the )?vent", re.I)
_CLUE = re.compile(r"\b(near the body|last saw)\b", re.I)
_ACCUSES = re.compile(r"\b(sus|suspicious|near the body|last saw|kill(?:ed|er)?|impostor|lying|liar|vent(?:ed)?)\b", re.I)
_WAS_IN = re.compile(r"\bi was (?:in|at) ([^.,;!?]+)", re.I)
_TELLS = ("saw_kill", "saw_vent", "vent_hint", "near_body", "last_with")      # what it can tell the others, the strongest first
_DEFENDS = re.compile(r"\b(not me|innocent|was with me|clear(?:ed)?|vouch)\b", re.I)


@dataclass(frozen=True)
class Heard:
    """What a message says: `kind` = "witness" (saw it kill), "vented" (saw it use a vent), "clue" (saw it near the body or with the victim), "accused" (an opinion) or "was_in" (the speaker's alibi)."""
    kind: str
    subject: int
    room: str | None = None


def read_message(p: Percept, plan: FloorPlan | None, speaker: int, text: str) -> list[Heard]:
    """What `speaker` claims in a chat message."""
    out: list[Heard] = []
    for sentence in re.split(r"(?<=[.!?;])\s+", text):
        named = [k for k in p.mentioned(sentence) if k != speaker]
        alibi = _WAS_IN.search(sentence)
        killed, vented = _KILLED.search(sentence), _VENTED.search(sentence)
        if killed or vented:
            out += [Heard("witness" if killed else "vented", k) for k in p.mentioned((killed or vented).group(1))[:1] if k != speaker]
        elif alibi:
            rooms = plan.rooms_named_in(alibi.group(1)) if plan else []
            out += [Heard("was_in", speaker, rooms[0])] if rooms else []
        elif named and _ACCUSES.search(sentence) and not _DEFENDS.search(sentence):
            # "I last saw VICTIM with X" and "X was near the body": the accused is the last living player named
            living = [k for k in named if not (p.meeting and p.meeting.dead[k])]
            out += [Heard("clue" if _CLUE.search(sentence) else "accused", living[-1])] if living else []
    return out


class Meeting:
    """One meeting, from its first step to the vote."""

    def __init__(self, bot):
        self.bot = bot
        self.active = False
        self.accusers: dict[int, set[int]] = {}      # this meeting: player -> who accuses it
        self.alibis: dict[int, str] = {}             # player -> the room it says it was in

    @property
    def memory(self) -> Memory:
        return self.bot.memory

    # ---- start and end
    def begin(self, p: Percept) -> None:
        self.active, self.started = True, p.step
        self.accusers, self.alibis = {}, {}
        self.lines: list[str] | None = None
        self.speak_at = p.step + int(self.bot.rng.integers(6, 6 + 4 * SECOND)) + self.bot.level.reaction
        self.answered = False
        self.voting_since: int | None = None
        self.voted = False
        self.blamed: int | None = None               # an impostor: the player it accused itself
        self.new_dead: list[int] = []
        self.verdict: tuple[int | None, float] = (None, 0.0)

    def end(self, p: Percept) -> None:
        """Back to the ship; whoever was ejected is out."""
        self.active = False
        if p.meeting is not None and p.meeting.ejected >= 0:
            self.bot.known_dead.add(p.meeting.ejected)
            self.memory.dead.add(p.meeting.ejected)

    def learn_deaths(self, p: Percept) -> None:
        """The meeting screen shows who is dead: what does that say about the others?"""
        if p.meeting is None:
            return
        mem = self.memory
        fresh = [k for k, d in enumerate(p.meeting.dead) if d and k not in self.bot.known_dead and k != self.bot.index]
        self.bot.known_dead |= set(fresh)
        mem.dead |= set(fresh)
        self.new_dead += fresh
        if p.is_impostor:
            return
        for victim in fresh:
            last = mem.last_seen(victim)
            if last is not None and last.end > self.started - 30 * SECOND:
                company = last.company - mem.dead
                for k in company if len(company) <= 2 else ():       # in a crowd it says nothing about any of them
                    mem.add(k, "last_with", victim, last.room)

    def cleared(self) -> set[int]:
        """Whoever was in the bot's sight all the time in which this round's victims can have died."""
        if not self.new_dead:
            return set()
        out = None
        for victim in self.new_dead:
            last = self.memory.last_seen(victim)
            start = last.end if last is not None else self.memory.round_start
            ok = {k for k in range(self.bot.layout.num_players) if k not in self.memory.dead and k != self.bot.index and self.memory.watched_during(k, start, self.started)}
            out = ok if out is None else out & ok
        return out or set()

    # ---- chat
    def listen(self, p: Percept) -> None:
        """Takes in the new messages."""
        for m in p.chat:
            who = re.fullmatch(r"player_(\d+)", str(m.get("from", "")))
            if who is None or int(who.group(1)) == self.bot.index or m.get("dead"):
                continue
            speaker = int(who.group(1))
            for heard in read_message(p, self.bot.plan, speaker, str(m.get("text", ""))):
                if heard.kind == "was_in":
                    self.alibis[speaker] = heard.room
                    if self.contradicted(speaker, heard.room):
                        self.memory.add(speaker, "contradiction", self.started, heard.room)
                    continue
                self.accusers.setdefault(heard.subject, set()).add(speaker)
                kind = "witness_says" if heard.kind == "witness" or (heard.kind == "vented" and not self.memory.engineers) else "clue" if heard.kind == "clue" else "accused"
                self.memory.hear(heard.subject, kind, speaker)

    def contradicted(self, speaker: int, room: str) -> bool:
        """The bot saw the player so far from that room, so little before the meeting, that it cannot have been there."""
        seen = self.memory.last_seen(speaker)
        plan = self.bot.plan
        if seen is None or plan is None or seen.room is None or seen.room == room:
            return False
        places = [c.pos for c in plan.consoles if c.room == room]
        if not places or any(s.room == room and self.started - s.end < 30 * SECOND for s in self.memory.sightings[speaker] if s.end >= self.memory.round_start):
            return False
        reach = self.memory.speed * 1.2 * max(self.started - seen.end, 0) + 5.0        # how far it can have walked since, and the size of a room
        return min(math.dist(seen.pos, q) for q in places) > reach

    def compose(self, p: Percept) -> list[str]:
        """What it has to say, one message per item."""
        return self._lies(p) if p.is_impostor else self._truth(p)

    def _truth(self, p: Percept) -> list[str]:
        mem, name = self.memory, p.name_of
        said = []
        bodies = [b for b in mem.bodies]
        if p.meeting is not None and p.meeting.reporter == self.bot.index and bodies and self.new_dead:
            said.append(f"I found a body{_in(bodies[-1].room)}")
        living = [k for k in range(self.bot.layout.num_players) if k != self.bot.index and k not in mem.dead]
        facts = sorted((f for k in living for f in mem.facts_about(k, _TELLS) if f.kind in CERTAIN or f.step >= mem.round_start),
                       key=lambda f: _TELLS.index(f.kind))
        if facts:
            f = facts[0]
            said.append({"saw_kill": f"I saw {name(f.suspect)} kill {name(f.about) if f.about >= 0 else 'someone'}{_in(f.room)}", **dict.fromkeys(("saw_vent", "vent_hint"), f"I saw {name(f.suspect)} use a vent{_in(f.room)}"),
                         "near_body": f"I saw {name(f.suspect)} near the body{_in(f.room)}", "last_with": f"I last saw {name(max(f.about, 0))} with {name(f.suspect)}{_in(f.room)}"}[f.kind])
        rooms = mem.recent_rooms()
        if rooms:
            company = [k for k in living if (s := mem.last_seen(k)) is not None and self.started - s.end <= 3 * SECOND]
            said.append(f"I was in {spoken(rooms[0])}" + (f" with {name(company[0])}" if len(company) == 1 else ""))
        return _pack(said or ["Where was the body?" if self.new_dead else "I saw nothing"])

    def _lies(self, p: Percept) -> list[str]:
        """An alibi in a room it really went through but the body is not in, and a finger pointed at someone."""
        mem, crime, name = self.memory, self.bot.crime, p.name_of
        murder = mem.room_at(crime.pos) if crime.pos is not None and crime.step >= mem.round_start else None
        own = p.meeting is not None and p.meeting.reporter == self.bot.index and murder is not None
        rooms = [r for r in mem.recent_rooms(60.0) if r != murder] or ([r for r in self.bot.plan.rooms if r != murder] if self.bot.plan else [])
        said = [f"I found a body{_in(murder)}"] if own else []
        scapegoat = self.scapegoat(p)
        if scapegoat is not None:
            self.blamed = scapegoat
            victims = [k for k in self.new_dead if k != scapegoat]
            if own:
                said.append(f"I saw {name(scapegoat)} near the body{_in(murder)}")
            elif victims and self.bot.level.lies == "clue":
                said.append(f"I last saw {name(victims[-1])} with {name(scapegoat)}")
            else:
                said.append(f"I think {name(scapegoat)} is suspicious")
        if rooms:
            said.append(f"I was in {spoken(rooms[0])}")
        return _pack(said or ["I saw nothing"])

    def scapegoat(self, p: Percept) -> int | None:
        """Whom to blame: the innocent who was near its kill; else whoever the others already accuse; else, half of the times, someone without an alibi."""
        ok = [k for k in range(self.bot.layout.num_players) if k != self.bot.index and k not in self.memory.teammates and k not in self.memory.dead]
        if not ok:
            return None
        if self.bot.crime.scapegoat in ok and self.bot.crime.step >= self.memory.round_start:
            return self.bot.crime.scapegoat
        accused = [k for k in ok if self.accusers.get(k)]
        if accused:
            return max(accused, key=lambda k: len(self.accusers[k]))
        if self.bot.rng.random() < 0.5:
            return None
        silent = [k for k in ok if k not in self.alibis] or ok
        return silent[int(self.bot.rng.integers(len(silent)))]

    def _defence(self, p: Percept) -> str | None:
        """One answer to whoever accuses it."""
        against = self.accusers.get(self.bot.index)
        if not against or self.answered:
            return None
        self.answered = True
        rooms = self.memory.recent_rooms(60.0)
        where = f"I was in {spoken(rooms[0])}. " if rooms and not p.is_impostor else ""
        who = min(against)
        if p.is_impostor:
            if who in self.memory.teammates:
                return None
            self.blamed = who if self.blamed is None else self.blamed
        return _pack([f"{where}It was not me", f"{p.name_of(who)} is lying"])[0] if p.is_impostor or any(f.about == who for f in self.memory.facts.values() if f.suspect == self.bot.index) else f"{where}It was not me"

    # ---- vote
    def ballot(self, p: Percept) -> int | None:
        """Who to vote for; None = skip."""
        ok = [k for k in range(self.bot.layout.num_players) if k != self.bot.index and k not in self.memory.dead and k not in self.memory.teammates and p.can_target(k)]
        if not ok:
            return None
        accused = {k: len(self.accusers.get(k, ())) for k in ok}
        if p.is_impostor and self.blamed in ok:                                      # it votes for whoever it accused
            return self.blamed
        if p.is_impostor:                                                            # otherwise with the crowd, as long as it is against the crew
            top = max(accused.values())
            pool = [k for k in ok if accused[k] == top]
            return pool[int(self.bot.rng.integers(len(pool)))] if top > 0 else None
        level, cleared = self.bot.level, set()
        if level.vote == "accused":
            scores = {k: float(accused[k]) + self.memory.suspicion(k, CERTAIN) for k in ok}
        else:
            cleared = self.cleared() if level.vote == "alibis" else cleared
            kinds = (*_TELLS, *CLAIMS) + (("contradiction",) if level.vote == "alibis" else ())
            scores = {k: self.memory.suspicion(k, CERTAIN if k in cleared else kinds) for k in ok}
        best = max(scores.values())
        pool = [k for k in ok if scores[k] == best]
        self.verdict = (pool[0], best)
        if level.last_chance and len(ok) == 2:                                       # three left, so exactly one impostor: one more kill and the match is lost
            pool = [k for k in pool if k not in cleared] or pool
            return pool[int(self.bot.rng.integers(len(pool)))]
        return pool[int(self.bot.rng.integers(len(pool)))] if best >= level.threshold and (len(pool) == 1 or level.vote == "accused") else None

    # ---- each step
    def act(self, p: Percept, a: Act) -> None:
        if not self.active:
            self.begin(p)
        self.learn_deaths(p)
        self.listen(p)
        if not p.alive:
            return
        self._speak(p, a)
        m = p.meeting
        if self.voted or not any(p.can_target(k) for k in range(self.bot.layout.num_players)):
            return
        if self.voting_since is None:
            self.voting_since = p.step
        waited = p.step - self.voting_since
        others_done = m is not None and all(m.voted[k] or m.dead[k] for k in range(self.bot.layout.num_players) if k != self.bot.index)
        if waited >= self.bot.level.listen + self.bot.index * 2 or (others_done and waited >= SECOND):      # not all at the same moment
            a.vote(self.ballot(p))
            self.voted = True

    def _speak(self, p: Percept, a: Act) -> None:
        if not p.can_chat or p.step < self.speak_at:
            return
        if self.bot.speaker is not None:           # the model writes the message, and the speaker's limits say whether it may ask again
            self.bot.speaker.request()
            return
        if self.lines is None:
            self.lines = self.compose(p)
        line = self.lines.pop(0) if self.lines else self._defence(p)
        if line:
            a.say(line)
            self.speak_at = p.step + 4 * SECOND        # the game makes everyone wait between two messages


def _in(room: str | None) -> str:
    return f" in {spoken(room)}" if room else ""


def _pack(sentences: list[str]) -> list[str]:
    """Joins the sentences into as few messages as fit in the game's limit."""
    out: list[str] = []
    for s in sentences:
        if out and len(out[-1]) + 2 + len(s) <= MAX_CHAT:
            out[-1] += ". " + s
        else:
            out.append(s[:MAX_CHAT])
    return out
