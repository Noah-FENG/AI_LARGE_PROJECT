"""Game rules: the grid, the mission (Goal) and the simulator.

Coordinates are (row, col) with row 0 at the top, so "N" decreases the row.
The simulator owns the hidden board. The robot only receives a RobotInterface,
which lets it observe the CURRENT cell and act, but never read the board.
"""
from collections import deque
from dataclasses import dataclass

SIZE = 6
START, EXIT = (0, 0), (5, 5)
NUM_PROHIBITED = 3
MAX_MOVES = 40
MOVES = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}
ALL_CELLS = [(r, c) for r in range(SIZE) for c in range(SIZE)]


def neighbors(cell):
    """Orthogonal neighbours inside the grid (diagonals never count)."""
    r, c = cell
    return [(r + dr, c + dc) for dr, dc in MOVES.values()
            if 0 <= r + dr < SIZE and 0 <= c + dc < SIZE]


# Start, exit and their neighbours are never prohibited (a public game rule).
PROTECTED = {START, EXIT, *neighbors(START), *neighbors(EXIT)}


def has_alarm(cell, prohibited):
    """A safe cell raises an alarm iff at least one neighbour is prohibited."""
    return cell not in prohibited and any(n in prohibited for n in neighbors(cell))


def bfs(start, passable, stop=(EXIT,)):
    """Breadth-first search from `start` through `passable` cells.

    Cells in `stop` can be reached but are not expanded (entering the exit ends
    the run, so a route may never pass THROUGH it). Returns (distance, parent).
    """
    dist, parent = {start: 0}, {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        if cell in stop and cell != start:
            continue
        for n in neighbors(cell):
            if n in passable and n not in dist:
                dist[n], parent[n] = dist[cell] + 1, cell
                queue.append(n)
    return dist, parent


def path_to(parent, cell):
    """Rebuild the path start -> cell from a BFS parent map."""
    path = [cell]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


@dataclass(frozen=True)
class Goal:
    """Structured mission produced by the chatbot."""
    mission: str          # "exact_total", "fewest_steps" or "most_copies"
    target: int = None    # exact_total only (nonnegative integer)
    digit: int = None     # most_copies only (0-9)

    def describe(self):
        if self.mission == "exact_total":
            return f"reach the exit with exactly {self.target} points"
        if self.mission == "fewest_steps":
            return "reach the exit in as few steps as possible"
        return f"reach the exit collecting as many {self.digit}s as possible"


@dataclass(frozen=True)
class Observation:
    """Everything the robot may perceive: current cell only, plus public counters."""
    position: tuple
    alarm: bool
    image: object          # 28x28 MNIST image, or None at S/E
    moves_left: int
    score: int
    collected: frozenset


class Game:
    """Simulator for one board and one goal. Executes every action as requested:
    it never filters an unsafe move using the hidden map."""

    def __init__(self, board, goal, max_moves=MAX_MOVES):
        self._board = board
        self.goal = goal
        self.max_moves = max_moves
        self.reset()

    def reset(self):
        """Retry the same board: hazards and images stay, everything else resets."""
        self.position, self.moves, self.score = START, 0, 0
        self.collected = {}                    # cell -> collected label
        self.status, self.message = "running", ""
        self.path = [START]

    def observe(self):
        """What the robot may see now: alarm + image of the CURRENT cell and the counters."""
        return Observation(self.position, has_alarm(self.position, self._board.prohibited),
                           self._board.images.get(self.position), self.max_moves - self.moves,
                           self.score, frozenset(self.collected))

    def move(self, direction):
        assert self.status == "running", "the run is over"
        dr, dc = MOVES[direction]
        r, c = self.position[0] + dr, self.position[1] + dc
        if not (0 <= r < SIZE and 0 <= c < SIZE):
            raise ValueError("moves may not leave the grid")
        self.position = (r, c)
        self.moves += 1
        self.path.append(self.position)
        if self.position in self._board.prohibited:
            self._end("fail_prohibited", f"entered prohibited cell {self.position}")
        elif self.position == EXIT:
            if self.goal.mission != "exact_total" or self.score == self.goal.target:
                self._end("success", "reached the exit with the mission satisfied")
            else:
                self._end("fail_exit", f"reached the exit with {self.score} != {self.goal.target} points")
        elif self.moves == self.max_moves:
            self._end("timeout", "used all moves without reaching the exit")

    def collect(self, label):
        """Declare the digit of the current cell (free, not a move)."""
        assert self.status == "running", "the run is over"
        cell = self.position
        if cell not in self._board.images or cell in self.collected:
            raise ValueError("nothing (new) to collect here")
        if label != self._board.labels[cell]:
            self._end("fail_wrong_digit", f"declared {label} at {cell}, which is wrong")
            return
        self.collected[cell] = label
        self.score += label
        if self.goal.mission == "exact_total" and self.score > self.goal.target:
            self._end("fail_overshoot", f"score {self.score} exceeds the target {self.goal.target}")

    def stop(self, reason):
        """Early stop: the robot cannot finish safely. Counts as a failure."""
        self._end("early_stop", reason)

    def _end(self, status, message):
        self.status, self.message = status, message

    def result(self):
        copies = sum(1 for d in self.collected.values() if d == self.goal.digit)
        return {"success": self.status == "success", "outcome": self.status, "moves": self.moves,
                "score": self.score, "copies": copies, "collected": dict(self.collected),
                "message": self.message, "path": list(self.path)}


class RobotInterface:
    """The only object the robot gets: permitted observations and actions."""

    def __init__(self, game):
        self.__game = game

    def is_running(self):
        return self.__game.status == "running"

    def observe(self):
        return self.__game.observe()

    def move(self, direction):
        self.__game.move(direction)

    def collect(self, label):
        self.__game.collect(label)

    def stop(self, reason):
        self.__game.stop(reason)
