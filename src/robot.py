"""The robot: perceive -> update knowledge -> decide -> act, re-planning after every action.

Safety: a move is executed only into a cell the knowledge base certifies as safe;
distances through unknown cells are only optimistic estimates.
Missions (details in docs/design.md):
  fewest_steps : A*-style choice among the exit and unvisited certified-safe cells.
  exact_total  : follow the shortest plan whose known confident digits sum exactly to
                 what is still needed (collect only those digits); otherwise explore.
  most_copies  : collect every confident copy; explore while all known copies and
                 the exit stay within the remaining moves.
Every new digit that is not collected is logged as a SKIP with its reason.
"""
from collections import namedtuple
from dataclasses import dataclass
from itertools import combinations

from game import ALL_CELLS, EXIT, MOVES, Game, RobotInterface, bfs, path_to
from knowledge import LocalRulesKB, ModelCheckingKB

INF = float("inf")
MARGIN = 2        # spare moves kept when the route to the exit is not yet certified
MAX_ITEMS = 10    # planners look at the 10 nearest useful digits (2^10 subsets)
KB_TYPES = {"model_checking": ModelCheckingKB, "local_rules": LocalRulesKB}

# action: "move", "collect" or "stop"; value: declared digit for "collect";
# route: planned route (certified part + optimistic tail); estimate: moves still needed
Decision = namedtuple("Decision", "action value reason route estimate")


def stop(reason):
    return Decision("stop", None, reason, [], INF)


@dataclass
class Step:
    """One logged decision (for the demo, the adaptation study and the figures)."""
    position: tuple
    moves_left: int
    score: int
    action: str
    reason: str
    route: list
    estimate: float
    n_worlds: int
    probs: dict            # cell -> P(prohibited) as known by the robot
    alarms: dict           # visited cell -> alarm reading
    digits: dict           # cell -> Prediction
    collected: frozenset


def is_replan(prev, step):
    """True if, after a move, the estimated remaining moves did not drop by one:
    new knowledge made the old plan longer, so the robot re-planned."""
    return prev is not None and prev.action == step.action == "move" and step.estimate > prev.estimate - 1


def nearest_neighbour_route(start, cells, dist, exit_cost):
    """Greedy route start -> all `cells` -> exit: always visit the nearest remaining
    cell next (fast, not always optimal). Returns (length, visiting order)."""
    order, here, length, todo = [], start, 0, set(cells)
    while todo:
        nxt = min(todo, key=lambda cell: (dist(here, cell), cell))
        length += dist(here, nxt)
        order.append(nxt)
        todo.remove(nxt)
        here = nxt
    return length + exit_cost(here), tuple(order)


class Robot:
    """Knowledge-based agent. decide() first computes, for the current decision only:
        pos, left, collected  current cell, moves left, cells already collected
        safe                  cells certified safe by the knowledge base
        dist                  BFS distance from pos through certified-safe cells
        exit_dist             BFS distance to E through certified-safe cells
        h, h_parent           optimistic BFS distance / next hop to E through every
                              cell not known to be prohibited
        frontier              unvisited certified-safe cells reachable from pos
        cache                 BFS (distance, parent) tables per source cell (bfs_from)
    """

    def __init__(self, goal, classifier, kb="model_checking", memory=None):
        self.goal, self.classifier = goal, classifier
        if memory:                                   # retry on the same board
            kb_memory, digits = memory
            self.kb, self.digits = kb_memory.copy(), dict(digits)
        else:
            self.kb, self.digits = KB_TYPES[kb](), {}
        self.log = []

    def memory(self):
        """Knowledge that persists between retries: hazard knowledge + digit memory."""
        return self.kb.copy(), dict(self.digits)

    def run(self, env):
        """Play until the run ends; returns the list of logged Steps."""
        while env.is_running():
            obs = env.observe()
            if obs.position not in self.kb.alarms:                       # perceive
                self.kb.observe(obs.position, obs.alarm)
            new_digit = obs.image is not None and obs.position not in self.digits
            if new_digit:
                self.digits[obs.position] = self.classifier.predict(obs.image)
            decision = self.decide(obs)                                   # decide
            reason = decision.reason
            if new_digit and decision.action != "collect":
                reason = f"{self.skip_reason(self.digits[obs.position], obs.score)}; {reason}"
            self.log.append(Step(obs.position, obs.moves_left, obs.score, decision.action, reason,
                                 decision.route, decision.estimate, self.kb.n_worlds,
                                 {c: self.kb.prob(c) for c in ALL_CELLS}, dict(self.kb.alarms),
                                 dict(self.digits), obs.collected))
            if decision.action == "collect":                              # act
                env.collect(decision.value)
            elif decision.action == "move":
                (r0, c0), (r1, c1) = decision.route[0], decision.route[1]
                assert self.kb.status((r1, c1)) == "safe", "refusing an uncertified move"
                env.move(next(direction for direction, delta in MOVES.items()
                              if delta == (r1 - r0, c1 - c0)))
            else:
                env.stop(reason)
        return self.log

    def skip_reason(self, pred, score):
        """Why the digit `pred`, just seen in the current cell, is not collected."""
        if not pred.confident:
            return f"skip {pred.label} (conf {pred.confidence:.3f} < tau {self.classifier.threshold:.3f})"
        if self.goal.mission == "fewest_steps":
            return f"skip {pred.label}: this mission collects nothing"
        if self.goal.mission == "most_copies":
            return f"skip {pred.label}: not the requested digit {self.goal.digit}"
        need = self.goal.target - score
        if need == 0:
            return f"skip {pred.label}: target already reached"
        if pred.label == 0:
            return "skip 0: worth no points"
        if pred.label > need:
            return f"skip {pred.label}: would overshoot (only {need} still needed)"
        return f"skip {pred.label}: not part of an exact-sum plan yet"

    # ------------------------------------------------------------ helpers
    def decide(self, obs):
        """Compute the per-decision tables (see class docstring) and apply the mission policy."""
        self.pos, self.left, self.collected = obs.position, obs.moves_left, obs.collected
        self.safe = self.kb.safe_cells()
        self.cache = {}
        self.dist = self.bfs_from(self.pos)[0]
        self.exit_dist = bfs(EXIT, self.safe, stop=())[0]
        open_cells = {c for c in ALL_CELLS if self.kb.status(c) != "prohibited"}
        self.h, self.h_parent = bfs(EXIT, open_cells, stop=())
        self.frontier = [c for c in self.dist if c not in self.kb.alarms and c != EXIT]
        if self.goal.mission == "fewest_steps":
            return self.fewest_steps()
        if self.goal.mission == "exact_total":
            return self.exact_total(obs.score)
        return self.most_copies()

    def bfs_from(self, cell):
        """(distance, parent) tables of a BFS through certified-safe cells, cached per decision."""
        if cell not in self.cache:
            self.cache[cell] = bfs(cell, self.safe)
        return self.cache[cell]

    def safe_dist(self, a, b):
        """Certified distance a -> b."""
        return self.bfs_from(a)[0].get(b, INF)

    def exit_cost(self, cell):
        """Certified distance to E if known, else optimistic estimate + safety margin."""
        if cell in self.exit_dist:
            return self.exit_dist[cell]
        return self.h[cell] + MARGIN if cell in self.h else INF

    def frontier_costs(self):
        """[(certified distance to c + optimistic distance from c to E, c)] for frontier cells."""
        return [(self.dist[c] + self.h[c], c) for c in self.frontier if c in self.h]

    def known_digits(self, wanted):
        """The MAX_ITEMS nearest reachable, uncollected, confident digits whose label passes `wanted`."""
        items = sorted((self.dist[c], c) for c, pred in self.digits.items()
                       if c in self.dist and c not in self.collected and pred.confident and wanted(pred.label))
        return [c for _, c in items[:MAX_ITEMS]]

    def go(self, waypoints, reason, estimate):
        """Move one step along the certified path to the first waypoint.
        The logged route continues through the other waypoints to the exit."""
        route = [self.pos]
        for waypoint in waypoints:
            route += path_to(self.bfs_from(route[-1])[1], waypoint)[1:]
        last = route[-1]
        if last != EXIT:
            if last in self.exit_dist:
                route += path_to(self.bfs_from(last)[1], EXIT)[1:]
            else:
                while route[-1] != EXIT:                 # optimistic tail through unknown cells
                    route.append(self.h_parent[route[-1]])
        return Decision("move", None, reason, route, estimate)

    def explore(self, why):
        """Go to the unvisited safe cell that adds the least to a route to the exit."""
        options = [(cost, c) for cost, c in self.frontier_costs() if cost + MARGIN <= self.left]
        if not options:
            return stop(f"cannot {why}: no affordable cell left to explore")
        cost, cell = min(options)
        return self.go([cell], f"explore {cell} to {why}", cost)

    # ------------------------------------------------------------ missions
    def fewest_steps(self, why="reach the exit"):
        options = [(cost, 1, c) for cost, c in self.frontier_costs()]
        if EXIT in self.dist:
            options.append((self.dist[EXIT], 0, EXIT))     # prefer the exit on ties
        if not options:
            return stop("no certified-safe option left")
        cost, _, target = min(options)
        if cost > self.left:
            return stop(f"needs at least {cost} moves, only {self.left} left")
        if target == EXIT:
            return self.go([], f"{why}: certified route of {cost} moves", cost)
        return self.go([target], f"{why}: explore {target} (estimated {cost} moves = "
                                 f"{self.dist[target]} certified + {self.h[target]} optimistic)", cost)

    def exact_total(self, score):
        need = self.goal.target - score
        if need == 0:
            return self.fewest_steps(f"target {self.goal.target} reached, go to exit")
        items = self.known_digits(lambda label: 1 <= label <= need)
        best = (INF, ())
        for k in range(1, len(items) + 1):                 # every subset that sums exactly
            for subset in combinations(items, k):
                if sum(self.digits[c].label for c in subset) == need:
                    best = min(best, nearest_neighbour_route(self.pos, subset, self.safe_dist, self.exit_cost))
        length, order = best
        if length <= self.left:
            plan = "+".join(str(self.digits[c].label) for c in order)
            if order[0] == self.pos:
                pred = self.digits[self.pos]
                return Decision("collect", pred.label, f"collect {pred.label} (conf {pred.confidence:.3f} "
                                f">= tau), part of plan {plan}={need}", [self.pos], length)
            return self.go(list(order), f"plan {plan}={need} via {list(order)} (~{length} moves)", length)
        return self.explore(f"find digits summing to {need}")

    def most_copies(self):
        digit, here = self.goal.digit, self.digits.get(self.pos)
        if here and here.confident and here.label == digit and self.pos not in self.collected:
            return Decision("collect", digit, f"collect a {digit} (conf {here.confidence:.3f} >= tau)",
                            [self.pos], 0)
        items = self.known_digits(lambda label: label == digit)
        plan = None                                        # most copies that still fit, then shortest
        for k in range(len(items), -1, -1):
            options = [nearest_neighbour_route(self.pos, s, self.safe_dist, self.exit_cost)
                       for s in combinations(items, k)]
            fitting = [o for o in options if o[0] <= self.left]
            if fitting:
                plan = min(fitting)
                break
        if plan is None:
            return self.fewest_steps("no slack left, go to exit")
        length, order = plan
        explore = []                                       # can we afford one more exploration?
        for c in self.frontier:
            total = self.dist[c] + nearest_neighbour_route(c, order, self.safe_dist, self.exit_cost)[0]
            if total <= self.left:
                explore.append((total, c))
        if explore:
            total, cell = min(explore)
            return self.go([cell, *order], f"explore {cell} looking for more {digit}s "
                           f"(then {len(order)} known copies + exit: ~{total} of {self.left} moves)", total)
        if order:
            return self.go(list(order), f"collect the {digit}s at {list(order)}, then exit", length)
        return self.fewest_steps("go to exit")


def run_episode(board, goal, classifier, kb="model_checking", memory=None):
    """Fresh game + robot on `board`. The robot only sees a RobotInterface."""
    game = Game(board, goal)
    robot = Robot(goal, classifier, kb, memory)
    robot.run(RobotInterface(game))
    return game.result(), robot
