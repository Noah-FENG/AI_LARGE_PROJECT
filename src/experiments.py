"""All experiments for the report and the slides.

Usage: python src/experiments.py [--boards 200]
  1. CSP: accepted vs rejected layouts and solver statistics     -> results/csp/
  2. Chatbot: scripted dialogues for all intents + clarification -> results/chatbot/
  3. Adaptation: re-planning inside a run + retries on one board -> results/adaptation/
  4. Evaluation: 3 missions x 3 robots on the same boards        -> results/evaluation/
"""
import argparse
import csv
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from chatbot import MissionChatbot
from classifier import ROOT, DigitClassifier, load_mnist
from csp import backtracking_layout, check_layout, make_board, rejection_layout, valid_layouts
from game import ALL_CELLS, EXIT, START, Goal, bfs
from robot import is_replan, run_episode
from visualize import board_figure, draw_layout, draw_step, layout_legend, legend

RESULTS = ROOT / "results"
_, _, POOL_X, POOL_Y = load_mnist()


def board(seed):
    return make_board(seed, POOL_X, POOL_Y)


def save(lines, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines) + "\n")


def csp_experiment():
    out = RESULTS / "csp"
    accepted, nodes = backtracking_layout(np.random.default_rng(7))
    rng, c2, c3 = np.random.default_rng(7), None, None
    while not (c2 and c3):                       # one rejection per constraint type
        for cells, problems in rejection_layout(rng)[1]:
            if not c2 and any(p.startswith("C2") for p in problems):
                c2 = cells
            if not c3 and problems and all(p.startswith("C3") for p in problems):
                c3 = cells
    runs = [backtracking_layout(np.random.default_rng(s)) for s in range(1000)]
    lines = [f"accepted by backtracking: {sorted(accepted)} ({nodes} search nodes)",
             f"rejected: {c2} -> {check_layout(c2)}", f"rejected: {c3} -> {check_layout(c3)}",
             f"layouts satisfying C1+C2: C(30,3) = 4060, also satisfying C3: {len(valid_layouts())}",
             f"1000 backtracking runs: all valid = {all(not check_layout(l) for l, _ in runs)}, "
             f"mean search nodes = {np.mean([n for _, n in runs]):.1f}"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.8))
    for ax, cells in zip(axes, (sorted(accepted), c2, c3)):
        draw_layout(ax, cells)
    layout_legend(fig)
    fig.subplots_adjust(top=0.8, bottom=0.1, left=0.03, right=0.98, wspace=0.12)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "accepted_vs_rejected.png", dpi=150)
    save(lines, out, "csp_report.txt")


def chatbot_experiment():
    dialogues = [["Reach the exit with exactly 12 points."],
                 ["Get to the exit in as few steps as possible."],
                 ["Reach the exit collecting as many ones as possible."],
                 ["Collect as many as you can", "sevens"],               # required clarification
                 ["Collect as many as you can", "12", "3"],
                 ["Reach the exit with exactly -5 points", "twenty-one"],
                 ["I need exactly 12.5 points", "13"],
                 ["I want a total of 12 or 15", "15"],
                 ["Get the most points", "exact total", "10"],
                 ["hello robot", "2"]]
    lines = []
    for turns in dialogues:
        bot = MissionChatbot()
        for text in turns:
            reply, goal = bot.respond(text)
            lines += [f"USER: {text}", f"BOT : {reply}" + (f"   -> {goal}" if goal else "")]
        lines.append("")
    save(lines, RESULTS / "chatbot", "dialogues.txt")


def adaptation_experiment(classifier, n_boards=100):
    out = RESULTS / "adaptation"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["(A) Re-planning inside one run (fewest steps): the robot observes an alarm,",
             "    its estimate of the remaining moves goes up, and it changes its route."]
    for seed in range(3, 200):
        game_board = board(seed)
        _, robot = run_episode(game_board, Goal("fewest_steps"), classifier)
        log = robot.log
        events = [i for i in range(1, len(log)) if is_replan(log[i - 1], log[i])
                  and log[i].alarms[log[i].position]]
        if events:
            break
    before, after = log[events[0] - 1], log[events[0]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.3))
    draw_step(axes[0], before, game_board, route_color="#777")
    draw_step(axes[1], after, game_board)
    axes[0].set_xlabel("BEFORE: old plan", fontsize=9)
    axes[1].set_xlabel("AFTER the alarm: revised plan", fontsize=9)
    legend(fig)
    fig.subplots_adjust(bottom=0.16, top=0.85, wspace=0.15)
    fig.savefig(out / f"replan_board{seed}.png", dpi=150)
    lines += [f"board {seed}: at {after.position} alarm=True, worlds {before.n_worlds} -> {after.n_worlds}, "
              f"estimate {before.estimate} -> {after.estimate} moves",
              f"old route {before.route[1:]}", f"new route {after.route}", "",
              "(B) Retries on the same board. Reset: position, score, moves, collected cells.",
              "    Kept (disclosed): alarm readings / consistent worlds and the digit memory."]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, goal in zip(axes, (Goal("fewest_steps"), Goal("exact_total", target=12))):
        moves = np.zeros((n_boards, 3))
        success = np.zeros((n_boards, 3))
        for i in range(n_boards):
            game_board, memory = board(1000 + i), None
            for attempt in range(3):
                result, robot = run_episode(game_board, goal, classifier, memory=memory)
                memory = robot.memory()
                moves[i, attempt], success[i, attempt] = result["moves"], result["success"]
        means = [moves[success[:, a] == 1, a].mean() for a in range(3)]
        lines.append(f"{goal.describe()}: mean moves per attempt {np.round(means, 2).tolist()}, "
                     f"success {success.mean(0).tolist()}, attempt 2 shorter on "
                     f"{int((moves[:, 1] < moves[:, 0]).sum())}/{n_boards} boards")
        ax.bar(["attempt 1", "attempt 2", "attempt 3"], means, color=["#9bbbe0", "#3d7cc9", "#1f4e8c"])
        for k, m in enumerate(means):
            ax.text(k, m + 0.2, f"{m:.2f}", ha="center")
        ax.set(title=goal.describe(), ylabel="mean moves")
    fig.tight_layout()
    fig.savefig(out / "retries.png", dpi=150)
    save(lines, out, "adaptation_report.txt")


COMMANDS = ["Get to the exit in as few steps as possible.", "Reach the exit with exactly 12 points.",
            "Reach the exit with exactly 25 points.", "Reach the exit collecting as many ones as possible.",
            "Reach the exit collecting as many sevens as possible."]
SHORT_NAMES = ["fewest steps", "exact 12", "exact 25", "most 1s", "most 7s"]


def run_evaluation(classifier, goals, n_boards):
    """Play every (board, command, robot) combination. Returns (rows, first failure of ours)."""
    robots = {"ours": (classifier, "model_checking"), "local_rules": (classifier, "local_rules"),
              "no_threshold": (DigitClassifier(threshold=0.0), "model_checking")}
    rows, failure = [], None
    for i in range(n_boards):                     # same boards, commands and budget for everyone
        game_board = board(10_000 + i)            # disjoint from demo / development boards
        safe = [c for c in ALL_CELLS if c not in game_board.prohibited]
        oracle = bfs(START, safe)[0][EXIT]        # hidden-map reference, never given to a robot
        for command, goal in goals.items():
            for name, (robot_classifier, kb) in robots.items():
                result, robot = run_episode(game_board, goal, robot_classifier, kb)
                rows.append({"board": game_board.seed, "command": command, "robot": name,
                             "success": result["success"], "outcome": result["outcome"],
                             "moves": result["moves"], "copies": result["copies"], "oracle": oracle})
                if name == "ours" and not result["success"] and failure is None:
                    failure = (game_board, goal, result, robot)
    return rows, failure


def summarize(rows, goals, n_boards):
    """Per (command, robot): success rate, mean moves and copies of successful runs + summary text."""
    robots = list(dict.fromkeys(r["robot"] for r in rows))
    lines = [f"Evaluation on {n_boards} boards (seeds 10000+), 40-move budget", "",
             "| command | robot | success | mean moves (successful) | mean copies (successful) | failures |",
             "|---|---|---|---|---|---|"]
    table = {}
    for command, goal in goals.items():
        for name in robots:
            group = [r for r in rows if r["command"] == command and r["robot"] == name]
            successful = [r for r in group if r["success"]]
            stats = {"success": np.mean([r["success"] for r in group]),
                     "moves": np.mean([r["moves"] for r in successful]),
                     "copies": np.mean([r["copies"] for r in successful])}
            table[command, name] = stats
            fails = Counter(r["outcome"] for r in group if not r["success"])
            copies = f"{stats['copies']:.2f}" if goal.mission == "most_copies" else "-"
            lines.append(f"| {command} | {name} | {stats['success']:.1%} | "
                         f"{stats['moves']:.2f} | {copies} | {dict(fails) or '-'} |")
    ours = [r for r in rows if r["robot"] == "ours"]
    fewest = [r for r in ours if goals[r["command"]].mission == "fewest_steps"]
    lines += ["", f"fewest steps: hidden-map shortest path = {np.mean([r['oracle'] for r in fewest]):.2f} moves "
                  f"on average; ours matches it on {sum(r['moves'] == r['oracle'] for r in fewest)}/{n_boards} boards"]
    # Most copies: copies are only visible after visiting a cell and the robot collects them
    # at once, so the policy is "explore while the budget allows, then exit". Check it.
    copy_cmds = [c for c, goal in goals.items() if goal.mission == "most_copies"]
    first, second = ({r["board"]: r["moves"] for r in ours if r["command"] == c} for c in copy_cmds[:2])
    copies_runs = [r for r in ours if r["command"] in copy_cmds]
    lines += ["", f"most copies: moves for '{goals[copy_cmds[0]].digit}s' and '{goals[copy_cmds[1]].digit}s' "
                  f"are identical on {sum(first[k] == second[k] for k in first)}/{n_boards} boards; "
                  f"{np.mean([r['moves'] == 40 for r in copies_runs]):.0%} of runs use all 40 moves. "
                  "Copies come first and moves only break ties, so the robot keeps exploring "
                  "(every new cell may hide a copy) until it must head to the exit."]
    return table, lines


def plot_results(table, goals, out):
    """Bar charts of success rate and mean moves per command and robot."""
    robots = list(dict.fromkeys(name for _, name in table))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(goals))
    for k, name in enumerate(robots):
        axes[0].bar(x + (k - 1) * 0.27, [table[c, name]["success"] * 100 for c in goals], 0.27, label=name)
        axes[1].bar(x + (k - 1) * 0.27, [table[c, name]["moves"] for c in goals], 0.27, label=name)
    for ax, title in zip(axes, ("success rate (%)", "mean moves of successful runs")):
        ax.set(xticks=x, title=title)
        ax.set_xticklabels(SHORT_NAMES)
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "results.png", dpi=150)


def evaluation(classifier, n_boards=200):
    """3 missions x 3 robots on the same boards -> results/evaluation/."""
    out = RESULTS / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    goals = {c: MissionChatbot().respond(c)[1] for c in COMMANDS}
    rows, failure = run_evaluation(classifier, goals, n_boards)
    with open(out / "runs.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    table, lines = summarize(rows, goals, n_boards)
    if failure:
        game_board, goal, result, robot = failure
        cell = robot.log[-1].position
        lines += ["", f"failure case: board {game_board.seed}, {goal.describe()}: {result['message']} "
                      f"(true label {game_board.labels[cell]}, confidence {robot.digits[cell].confidence:.3f})"]
        fig, ax = board_figure()
        draw_step(ax, robot.log[-1], game_board)
        fig.savefig(out / "failure_case.png", dpi=150)
    plot_results(table, goals, out)
    save(lines, out, "summary.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--boards", type=int, default=200)
    args = parser.parse_args()
    digit_classifier = DigitClassifier()
    csp_experiment()
    chatbot_experiment()
    adaptation_experiment(digit_classifier, n_boards=min(100, args.boards))
    evaluation(digit_classifier, args.boards)
