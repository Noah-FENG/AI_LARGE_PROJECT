"""CSP board generator.

Variables  : x_c in {0, 1} for every cell c (1 = prohibited)
Constraints: C1  sum_c x_c = 3
             C2  start, exit and their neighbours are not prohibited
             C3  S and E are connected through cells that are safe AND alarm-free
                 (checked with BFS)
Solvers    : randomized backtracking (default) and rejection sampling.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np

from game import ALL_CELLS, EXIT, NUM_PROHIBITED, PROTECTED, START, bfs, has_alarm, path_to


def alarm_free_route(prohibited):
    """Route S -> E through safe, alarm-free cells (constraint C3), or None."""
    free = {c for c in ALL_CELLS if c not in prohibited and not has_alarm(c, prohibited)}
    dist, parent = bfs(START, free, stop=())
    return path_to(parent, EXIT) if EXIT in dist else None


def check_layout(cells):
    """List of violated constraints (an empty list means the layout is valid)."""
    cells = set(cells)
    problems = []
    if len(cells) != NUM_PROHIBITED:
        problems.append(f"C1: {len(cells)} prohibited cells instead of {NUM_PROHIBITED}")
    if cells & PROTECTED:
        problems.append(f"C2: protected cell(s) {sorted(cells & PROTECTED)} are prohibited")
    if alarm_free_route(cells) is None:
        problems.append("C3: no safe, alarm-free route from S to E")
    return problems


def backtracking_layout(rng):
    """Randomized backtracking: assign x_c cell by cell in random order.

    Pruning: protected cells only take 0 (C2); a branch stops when too few cells
    remain to place 3 (C1); and because adding a prohibited cell can only remove
    alarm-free cells, C3 is checked on every partial assignment.
    Returns (layout, number of search nodes).
    """
    order = list(ALL_CELLS)
    rng.shuffle(order)
    nodes = 0

    def search(i, chosen):
        nonlocal nodes
        nodes += 1
        if len(chosen) == NUM_PROHIBITED:
            return chosen
        if len(chosen) + len(order) - i < NUM_PROHIBITED:
            return None
        cell = order[i]
        values = [1, 0] if rng.random() < 0.1 else [0, 1]     # ~3 of 30 cells get a 1
        for value in values:
            if value == 1:
                if cell in PROTECTED or alarm_free_route(chosen + [cell]) is None:
                    continue
                result = search(i + 1, chosen + [cell])
            else:
                result = search(i + 1, chosen)
            if result:
                return result
        return None

    return frozenset(search(0, [])), nodes


def rejection_layout(rng):
    """Draw 3 random cells until all constraints hold. Returns (layout, rejected list)."""
    rejected = []
    while True:
        idx = rng.choice(len(ALL_CELLS), NUM_PROHIBITED, replace=False)
        cells = sorted(ALL_CELLS[i] for i in idx)
        problems = check_layout(cells)
        if not problems:
            return frozenset(cells), rejected
        rejected.append((cells, problems))


@lru_cache(maxsize=1)
def valid_layouts():
    """All layouts satisfying C1-C3 (2208 of the C(30,3) = 4060 candidates)."""
    free = [c for c in ALL_CELLS if c not in PROTECTED]
    return [frozenset(s) for s in combinations(free, NUM_PROHIBITED) if alarm_free_route(s)]


@dataclass
class Board:
    """A complete board. Everything here is hidden from the robot."""
    prohibited: frozenset
    images: dict      # cell -> 28x28 MNIST image
    labels: dict      # cell -> true digit
    seed: int


def make_board(seed, pool_images, pool_labels):
    """Valid layout (backtracking) plus one random MNIST image per free cell."""
    rng = np.random.default_rng(seed)
    prohibited, _ = backtracking_layout(rng)
    free = [c for c in ALL_CELLS if c not in prohibited and c not in (START, EXIT)]
    ids = rng.choice(len(pool_images), len(free), replace=False)
    return Board(prohibited, {c: pool_images[i] for c, i in zip(free, ids)},
                 {c: int(pool_labels[i]) for c, i in zip(free, ids)}, seed)
