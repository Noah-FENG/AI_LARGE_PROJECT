"""Live demo: chat with the robot, then watch it play one board.

Usage: python src/demo.py [--seed 3] [--command "..."] [--show] [--pause KIND] [--pause-at N]
  --show        live matplotlib window that follows the robot
  --pause KIND  stop at the first decision of this kind: replan, skip or collect
  --pause-at N  stop at decision number N
At a pause the demo prints what the robot knew: hazard knowledge, the digit in
the current cell (prediction, confidence, tau) and the reason for the decision.
Saves a log, the final picture and a GIF in results/demo/.
"""
import argparse

import matplotlib

from chatbot import MissionChatbot
from classifier import ROOT, DigitClassifier, load_mnist
from csp import make_board
from robot import is_replan, run_episode


def chat(command):
    """Talk to the chatbot until the mission is valid; returns the Goal."""
    bot, goal = MissionChatbot(), None
    while goal is None:
        reply, goal = bot.respond(command or input("USER: "))
        print(f"BOT : {reply}")
        if goal is None and command:
            raise SystemExit("The command needs clarification; run without --command to chat.")
    return goal


def explain(i, step, prev, tau):
    """Text dump of what the robot knew when it took decision i."""
    unknown = sorted(((p, c) for c, p in step.probs.items() if 0 < p < 1), reverse=True)[:5]
    digit = step.digits.get(step.position)
    lines = ["=" * 70, f"PAUSE at decision {i}: robot at {step.position}, "
             f"moves left {step.moves_left}, score {step.score}",
             f"alarm here: {step.alarms[step.position]}; consistent hazard layouts: "
             f"{prev.n_worlds if prev else '-'} -> {step.n_worlds}",
             f"certified safe: {sorted(c for c, p in step.probs.items() if p == 0)}",
             f"certified prohibited: {sorted(c for c, p in step.probs.items() if p == 1)}",
             f"riskiest unknown cells (share of consistent layouts): {[(c, round(p, 2)) for p, c in unknown]}"]
    if digit:
        lines.append(f"digit here: predicted {digit.label}, confidence {digit.confidence:.3f}, "
                     f"tau {tau:.3f} -> {'confident' if digit.confident else 'NOT confident'}")
    if prev:
        lines.append(f"previous plan: {prev.route[1:]} (estimate {prev.estimate})")
    lines += [f"DECISION: {step.action} | {step.reason}", f"route: {step.route} (estimate {step.estimate})",
              "=" * 70]
    return "\n".join(lines)


def replay(log, board, args, tau):
    """Print (and optionally draw) every logged decision; pause where requested. Returns the log lines."""
    import matplotlib.pyplot as plt
    from visualize import board_figure, draw_step
    if args.show:
        plt.ion()
        fig, ax = board_figure()
    lines, paused = [], False
    for i, step in enumerate(log):
        line = (f"[{i:02d}] pos={step.position} moves left={step.moves_left:2d} score={step.score:2d} "
                f"worlds={step.n_worlds:4d} | {step.action.upper()}: {step.reason}")
        print(line)
        lines.append(line)
        if args.show:
            ax.clear()
            draw_step(ax, step, board)
            plt.pause(0.6)
        prev = log[i - 1] if i else None
        kind = "replan" if is_replan(prev, step) else "skip" if step.reason.startswith("skip") else step.action
        if args.pause_at == i or (args.pause == kind and not paused):
            paused = True
            print(explain(i, step, prev, tau))
            input("Press Enter to continue ...")
    return lines


def save_outputs(goal, board, result, robot, lines, seed):
    """Write the log, the final picture and the GIF to results/demo/."""
    from visualize import board_figure, draw_step, save_animation
    summary = f"\nOUTCOME: {result['outcome']} | moves={result['moves']} | score={result['score']} | " \
              f"copies={result['copies']} | collected={result['collected']}"
    print(summary)
    out = ROOT / "results" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    name = f"seed{seed}_{goal.mission}"
    (out / f"{name}_log.txt").write_text("\n".join(lines) + summary, encoding="utf-8")
    fig, ax = board_figure()
    draw_step(ax, robot.log[-1], board)
    ax.plot([c + .5 for _, c in result["path"]], [r + .5 for r, _ in result["path"]], color="#c0392b", lw=2)
    ax.set_title(f"{goal.describe()} | {result['outcome']}, moves={result['moves']}, score={result['score']}",
                 fontsize=8)
    fig.savefig(out / f"{name}_final.png", dpi=150)
    save_animation(robot.log, board, out / f"{name}.gif")
    print(f"saved log, final picture and GIF in {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--command")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--pause", choices=["replan", "skip", "collect"])
    parser.add_argument("--pause-at", type=int)
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")

    goal = chat(args.command)
    _, _, test_x, test_y = load_mnist()
    board = make_board(args.seed, test_x, test_y)
    classifier = DigitClassifier()
    result, robot = run_episode(board, goal, classifier)   # decisions are logged with what the robot knew
    print(f"\nboard seed {args.seed}, collect threshold tau = {classifier.threshold:.4f}\n")
    lines = replay(robot.log, board, args, classifier.threshold)
    save_outputs(goal, board, result, robot, lines, args.seed)
    if args.show:
        import matplotlib.pyplot as plt
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()
