"""What the robot knows about the hidden prohibited cells.

ModelCheckingKB (our robot): propositional model checking over possible worlds.
    A world is one layout that satisfies the public rules C1-C3 (2208 worlds).
    Observing "cell c is safe and its alarm is a" removes every world that
    disagrees. A cell is certified SAFE iff it is safe in all remaining worlds,
    PROHIBITED iff prohibited in all of them. Sound: the true layout always survives.
    prob(c) is the SHARE of consistent worlds in which c is prohibited. It treats
    all valid layouts as equally likely, which the backtracking generator does not
    exactly guarantee, so it is only used for display and ranking; the safety
    certificate (prob == 0) does not depend on any distribution.

LocalRulesKB (baseline): forward chaining with local rules only:
    protected and visited cells are safe; no alarm -> all neighbours are safe;
    an alarm with exactly one unknown neighbour -> that neighbour is prohibited.
"""
import copy
from functools import lru_cache

import numpy as np

from csp import valid_layouts
from game import ALL_CELLS, NUM_PROHIBITED, PROTECTED, has_alarm, neighbors

INDEX = {c: i for i, c in enumerate(ALL_CELLS)}


class KnowledgeBase:
    """Common interface: observe(cell, alarm), prob(cell), status(cell), safe_cells()."""

    def status(self, cell):
        """'safe', 'prohibited' or 'unknown', derived from prob(cell)."""
        p = self.prob(cell)
        return "safe" if p == 0 else "prohibited" if p == 1 else "unknown"

    def safe_cells(self):
        """All cells certified safe."""
        return {c for c in ALL_CELLS if self.prob(c) == 0}

    def copy(self):
        return copy.deepcopy(self)


@lru_cache(maxsize=1)
def world_tables():
    """Boolean tables prohibited[w, c] and alarm[w, c] for every valid layout w (built once)."""
    layouts = valid_layouts()
    prohibited = np.array([[c in w for c in ALL_CELLS] for w in layouts])
    alarm = np.array([[has_alarm(c, w) for c in ALL_CELLS] for w in layouts])
    return prohibited, alarm


class ModelCheckingKB(KnowledgeBase):
    """Possible-worlds knowledge base (used by our robot)."""

    def __init__(self):
        self.prohibited, self.alarm = world_tables()
        self.alive = np.ones(len(self.prohibited), dtype=bool)   # worlds still consistent
        self.alarms = {}                                          # visited cell -> alarm reading
        self.p = self.prohibited.mean(axis=0)

    def observe(self, cell, alarm):
        """Keep only the worlds where `cell` is safe and its alarm equals `alarm`."""
        i = INDEX[cell]
        self.alarms[cell] = alarm
        self.alive &= ~self.prohibited[:, i] & (self.alarm[:, i] == alarm)
        self.p = self.prohibited[self.alive].mean(axis=0)

    def prob(self, cell):
        """Share of consistent worlds in which `cell` is prohibited."""
        return float(self.p[INDEX[cell]])

    @property
    def n_worlds(self):
        return int(self.alive.sum())

    def copy(self):   # the world tables are shared, only the mask is copied
        new = copy.copy(self)
        new.alive, new.alarms = self.alive.copy(), dict(self.alarms)
        return new


class LocalRulesKB(KnowledgeBase):
    """Baseline that applies only local alarm rules (forward chaining)."""
    n_worlds = -1     # not tracked

    def __init__(self):
        self.alarms, self.safe, self.bad = {}, set(PROTECTED), set()

    def observe(self, cell, alarm):
        """Add an alarm reading and re-apply the local rules."""
        self.alarms[cell] = alarm
        self.safe.add(cell)
        if not alarm:
            self.safe.update(neighbors(cell))
        for a, on in self.alarms.items():
            unknown = [n for n in neighbors(a) if n not in self.safe]
            if on and len(unknown) == 1:
                self.bad.add(unknown[0])

    def prob(self, cell):
        """0 if safe, 1 if prohibited, else remaining prohibited cells / unknown cells."""
        if cell in self.safe:
            return 0.0
        if cell in self.bad:
            return 1.0
        n_unknown = len(ALL_CELLS) - len(self.safe) - len(self.bad)
        return (NUM_PROHIBITED - len(self.bad)) / n_unknown
