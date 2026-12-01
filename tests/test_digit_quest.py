"""Tests for the rules, the CSP, the knowledge base, the chatbot and the robot.

Run: python -m unittest discover tests
Uses synthetic images and a fake perfect classifier, so it needs neither MNIST
nor the trained network. The fake classifier only tests navigation logic.
"""
import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chatbot import MissionChatbot  # noqa: E402
from classifier import Prediction  # noqa: E402
from csp import Board, backtracking_layout, check_layout, make_board, valid_layouts  # noqa: E402
from game import EXIT, PROTECTED, Game, Goal, RobotInterface, has_alarm, neighbors  # noqa: E402
from knowledge import LocalRulesKB, ModelCheckingKB  # noqa: E402
from robot import run_episode  # noqa: E402

# synthetic image pool: image i stores its index in two pixels, label = (7 i) mod 10
POOL = np.zeros((500, 28, 28), np.uint8)
POOL[:, 0, 0], POOL[:, 0, 1] = np.arange(500) // 256, np.arange(500) % 256
LABELS = (np.arange(500) * 7) % 10


class FakeClassifier:
    def __init__(self, confidence=1.0):
        self.confidence, self.threshold = confidence, 0.99

    def predict(self, image):
        label = int(LABELS[int(image[0, 0]) * 256 + int(image[0, 1])])
        return Prediction(label, self.confidence, self.confidence >= self.threshold)


def fake_board(seed):
    return make_board(seed, POOL, LABELS)


def handmade_board():
    """Prohibited (2,2), (2,3), (4,0); every free cell holds the digit 1."""
    bad = frozenset({(2, 2), (2, 3), (4, 0)})
    free = [(r, c) for r in range(6) for c in range(6) if (r, c) not in bad and (r, c) not in ((0, 0), EXIT)]
    return Board(bad, {c: np.zeros((28, 28)) for c in free}, {c: 1 for c in free}, -1)


class TestCSP(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(check_layout([(1, 4), (2, 2), (5, 0)]), [])
        self.assertTrue(check_layout([(1, 2), (4, 2), (4, 5)])[0].startswith("C2"))   # next to E
        self.assertEqual(len(check_layout([(0, 4), (4, 3), (4, 4)])), 1)              # C3 only
        self.assertTrue(check_layout([(2, 2), (3, 3)])[0].startswith("C1"))

    def test_generators(self):
        self.assertEqual(len(valid_layouts()), 2208)
        for seed in range(200):
            layout, _ = backtracking_layout(np.random.default_rng(seed))
            self.assertEqual(check_layout(layout), [])
        b = fake_board(5)
        self.assertEqual(len(b.images), 31)
        self.assertEqual(fake_board(5).prohibited, b.prohibited)                    # reproducible


class TestGame(unittest.TestCase):
    def test_alarm_rule(self):
        self.assertTrue(has_alarm((2, 3), {(2, 2)}))
        self.assertFalse(has_alarm((3, 3), {(2, 2)}))                                # diagonal

    def test_moves_and_failure(self):
        game = Game(handmade_board(), Goal("fewest_steps"))
        with self.assertRaises(ValueError):
            game.move("N")                                                           # leaves the grid
        for d in "SSEE":                                                             # (2,2) is prohibited
            game.move(d)
        self.assertEqual(game.status, "fail_prohibited")                             # not filtered

    def test_collect_rules(self):
        game = Game(handmade_board(), Goal("exact_total", target=1))
        game.move("E")
        game.collect(1)
        self.assertEqual((game.score, game.moves), (1, 1))                           # collecting is free
        with self.assertRaises(ValueError):
            game.collect(1)                                                          # once per cell
        game.move("E")
        game.collect(1)
        self.assertEqual(game.status, "fail_overshoot")
        game = Game(handmade_board(), Goal("most_copies", digit=1))
        game.move("E")
        game.collect(7)
        self.assertEqual(game.status, "fail_wrong_digit")

    def test_exit_and_timeout(self):
        game = Game(handmade_board(), Goal("exact_total", target=2), max_moves=10)
        for d in "EEEEESSSSS":                                                       # exit on the last move
            game.move(d)
        self.assertEqual(game.status, "fail_exit")                                   # score 0 != 2
        game = Game(handmade_board(), Goal("fewest_steps"))
        for _ in range(20):
            game.move("E")
            game.move("W")
        self.assertEqual(game.status, "timeout")

    def test_interface_hides_board(self):
        iface = RobotInterface(Game(fake_board(1), Goal("fewest_steps")))
        self.assertEqual([n for n in dir(iface) if not n.startswith("_")],
                         ["collect", "is_running", "move", "observe", "stop"])


class TestKnowledge(unittest.TestCase):
    def test_soundness(self):
        """Random walks over certified cells: no certified cell is ever wrong."""
        rng = random.Random(0)
        for seed in range(50):
            b = fake_board(seed)
            for kb in (ModelCheckingKB(), LocalRulesKB()):
                pos = (0, 0)
                for _ in range(30):
                    kb.observe(pos, has_alarm(pos, b.prohibited))
                    pos = rng.choice([n for n in neighbors(pos) if kb.status(n) == "safe" and n != EXIT])
                    self.assertNotIn(pos, b.prohibited)
                for cell in kb.safe_cells():
                    self.assertNotIn(cell, b.prohibited)

    def test_local_rules_find_prohibited_cell(self):
        kb = LocalRulesKB()
        kb.observe((1, 1), True)          # alarm: (0,1) and (1,0) are protected, (1,2), (2,1) unknown
        kb.observe((0, 2), False)         # no alarm: (1,2) is safe, so (2,1) must be prohibited
        self.assertEqual(kb.status((2, 1)), "prohibited")

    def test_no_alarm_and_protected(self):
        kb = ModelCheckingKB()
        self.assertEqual(kb.n_worlds, 2208)
        self.assertTrue(PROTECTED <= kb.safe_cells())
        kb.observe((2, 2), False)
        self.assertTrue(set(neighbors((2, 2))) <= kb.safe_cells())


class TestChatbot(unittest.TestCase):
    def chat(self, *turns):
        bot = MissionChatbot()
        return [bot.respond(t) for t in turns]

    def test_intents(self):
        self.assertEqual(self.chat("Reach the exit with exactly 12 points.")[0][1], Goal("exact_total", 12))
        self.assertEqual(self.chat("Get to the exit in as few steps as possible.")[0][1], Goal("fewest_steps"))
        self.assertEqual(self.chat("Reach the exit collecting as many ones as possible.")[0][1],
                         Goal("most_copies", digit=1))
        self.assertEqual(self.chat("exactly twenty-one points")[0][1], Goal("exact_total", 21))
        for text in ("least number of moves", "minimum number of steps", "get there quickly"):
            self.assertEqual(self.chat(text)[0][1], Goal("fewest_steps"), text)

    def test_hundreds(self):
        self.assertEqual(self.chat("Reach the exit with exactly one hundred points")[0][1], Goal("exact_total", 100))
        self.assertEqual(self.chat("exactly one hundred and twenty points")[0][1], Goal("exact_total", 120))
        reply, goal = self.chat("exactly a dozen points")[0]
        self.assertIsNone(goal)                                                      # vague -> ask again
        self.assertIn("What exact total", reply)

    def test_clarification_and_validation(self):
        (q, g1), (_, g2) = self.chat("Collect as many as you can", "sevens")
        self.assertEqual((q, g1, g2), ("Which digit should I collect?", None, Goal("most_copies", digit=7)))
        replies = self.chat("Collect as many as you can", "12", "3")
        self.assertIsNone(replies[1][1])                                             # 12 is not a digit
        self.assertEqual(replies[2][1], Goal("most_copies", digit=3))
        for text in ("exactly -5 points", "exactly 12.5 points", "a total of 12 or 15", "hello"):
            self.assertIsNone(self.chat(text)[0][1], text)
        self.assertEqual(self.chat("Get the most points", "1", "10")[2][1], Goal("exact_total", 10))


class TestRobot(unittest.TestCase):
    goals = [Goal("fewest_steps"), Goal("exact_total", 12), Goal("exact_total", 25),
             Goal("most_copies", digit=1), Goal("most_copies", digit=7)]

    def test_safe_and_successful(self):
        for seed in range(60):
            b = fake_board(seed)
            for goal in self.goals:
                result, _ = run_episode(b, goal, FakeClassifier())
                self.assertFalse(set(result["path"]) & b.prohibited)
                self.assertNotIn(result["outcome"], ("timeout", "fail_prohibited"))
                if goal.mission == "fewest_steps":
                    self.assertTrue(result["success"])

    def test_special_cases(self):
        result, _ = run_episode(fake_board(2), Goal("exact_total", 0), FakeClassifier())
        self.assertEqual((result["success"], result["collected"]), (True, {}))
        result, _ = run_episode(fake_board(2), Goal("exact_total", 400), FakeClassifier())
        self.assertEqual(result["outcome"], "early_stop")
        result, robot = run_episode(fake_board(6), Goal("most_copies", digit=1), FakeClassifier(confidence=0.5))
        self.assertEqual(result["collected"], {})                                    # unsure -> never collects
        self.assertTrue(any("< tau" in step.reason for step in robot.log))           # ... and says why

    def test_skip_decisions_are_logged(self):
        _, robot = run_episode(fake_board(3), Goal("fewest_steps"), FakeClassifier())
        self.assertTrue(any(step.reason.startswith("skip") for step in robot.log))
        _, robot = run_episode(fake_board(3), Goal("most_copies", digit=1), FakeClassifier())
        self.assertTrue(any("not the requested digit" in step.reason for step in robot.log))

    def test_retry_with_memory(self):
        for seed in range(30):
            b = fake_board(seed)
            first, robot = run_episode(b, Goal("fewest_steps"), FakeClassifier())
            second, _ = run_episode(b, Goal("fewest_steps"), FakeClassifier(), memory=robot.memory())
            self.assertLessEqual(second["moves"], first["moves"])


if __name__ == "__main__":
    unittest.main()
