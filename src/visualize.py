"""Matplotlib drawings of boards, CSP layouts and the robot's knowledge.
Cell (row, col) is the unit square at x = col, y = row (row 0 at the top)."""
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from csp import alarm_free_route, check_layout
from game import ALL_CELLS, EXIT, PROTECTED, SIZE, START, has_alarm

GREEN, LIGHT, GREY, RED, YELLOW, BLUE = "#b9dfb9", "#e6f4e6", "#d9d9d9", "#f19c9c", "#f6c85f", "#1f5fbf"


def setup(ax, title=""):
    """Square 6x6 axes with row 0 at the top."""
    ax.set_xlim(0, SIZE)
    ax.set_ylim(SIZE, 0)
    ax.set_aspect("equal")
    ax.set_xticks([i + 0.5 for i in range(SIZE)], range(SIZE))
    ax.set_yticks([i + 0.5 for i in range(SIZE)], range(SIZE))
    ax.tick_params(length=0, labelsize=7)
    ax.set_title(title, fontsize=8)


def fill(ax, cell, color):
    """Colour one cell."""
    ax.add_patch(Rectangle((cell[1], cell[0]), 1, 1, facecolor=color, edgecolor="white", lw=1.5))


def cross(ax, cell, color="black", lw=1.2):
    """Draw an X over a cell."""
    r, c = cell
    ax.plot([c + .15, c + .85], [r + .15, r + .85], color=color, lw=lw)
    ax.plot([c + .15, c + .85], [r + .85, r + .15], color=color, lw=lw)


def line(ax, route, color=BLUE, lw=2.5):
    """Draw a route through cell centres, with an arrow head at the end."""
    if len(route) > 1:
        ax.plot([c + .5 for _, c in route], [r + .5 for r, _ in route], color=color, lw=lw, alpha=.85)
        ax.plot(route[-1][1] + .5, route[-1][0] + .5, ">", color=color, ms=6)


def labels_s_e(ax):
    """Write S and E on the start and exit cells."""
    for (r, c), text in ((START, "S"), (EXIT, "E")):
        ax.text(c + .5, r + .5, text, ha="center", va="center", fontsize=14, weight="bold")


def draw_layout(ax, cells):
    """CSP figure: protected cells, prohibited cells, alarms and the alarm-free route.
    Fill = what the cell is (prohibited / alarm / free); protected cells (S, E and their
    neighbours) get a blue border on top, so a protected cell that would alarm stays visible."""
    problems = check_layout(cells)
    for cell in ALL_CELLS:
        color = RED if cell in cells else YELLOW if has_alarm(cell, set(cells)) else \
            BLUE + "33" if cell in PROTECTED else LIGHT
        fill(ax, cell, color)
    for r, c in PROTECTED:
        ax.add_patch(Rectangle((c + .06, r + .06), .88, .88, fill=False, edgecolor=BLUE, lw=2.5))
    for cell in cells:
        cross(ax, cell, "#a00000", 2.5)
    line(ax, alarm_free_route(set(cells)) or [], "#2e8b57")
    labels_s_e(ax)
    verdict = "ACCEPTED (C1, C2, C3 hold)" if not problems else "REJECTED\n" + "\n".join(problems)
    setup(ax, f"{sorted(cells)}\n{verdict}")


def draw_step(ax, step, board=None, route_color=BLUE):
    """The robot's knowledge at one decision. Black crosses = hidden truth (only drawn
    for the audience when `board` is given; the robot never sees it)."""
    for cell in ALL_CELLS:
        p = step.probs[cell]
        fill(ax, cell, (GREEN if cell in step.alarms else LIGHT) if p == 0 else RED if p == 1 else GREY)
        if 0 < p < 1:
            ax.text(cell[1] + .5, cell[0] + .5, f"p={p:.2f}", ha="center", va="center", fontsize=7, color="#555")
        if step.alarms.get(cell):
            ax.text(cell[1] + .88, cell[0] + .18, "!", fontsize=11, weight="bold", color="#d35400", ha="center")
    for (r, c), d in step.digits.items():
        if board is not None:
            ax.imshow(board.images[(r, c)], cmap="gray_r", extent=(c + .2, c + .8, r + .68, r + .08), zorder=2)
        ax.text(c + .5, r + .86, f"{d.label} ({d.confidence:.2f})", ha="center", va="center",
                fontsize=6.5, color=BLUE if d.confident else "#999")
        if (r, c) in step.collected:
            ax.add_patch(Rectangle((c + .05, r + .05), .9, .9, fill=False, edgecolor="#2e7d32", lw=2.5))
    if board is not None:
        for cell in board.prohibited:
            cross(ax, cell)
    labels_s_e(ax)
    line(ax, step.route, route_color)
    r, c = step.position
    ax.add_patch(Rectangle((c + .02, r + .02), .96, .96, fill=False, edgecolor=BLUE, lw=3))
    worlds = f", worlds={step.n_worlds}" if step.n_worlds >= 0 else ""
    title = f"pos={step.position}, moves left={step.moves_left}, score={step.score}{worlds} | " \
            f"{step.action}: {step.reason}"
    setup(ax, textwrap.fill(title, 75))


def layout_legend(fig):
    """Colour legend for the CSP layout figure (draw_layout)."""
    items = [Patch(facecolor=BLUE + "33", edgecolor=BLUE, lw=2, label="protected: S, E, neighbours (blue border)"),
             Patch(color=RED, label="prohibited"), Patch(color=YELLOW, label="would raise an alarm"),
             plt.Line2D([], [], color="#2e8b57", lw=2.5, label="alarm-free route S -> E")]
    fig.legend(handles=items, loc="lower center", ncol=4, fontsize=8, frameon=False)


def legend(fig):
    """Colour legend for the robot-view figures."""
    items = [Patch(color=GREEN, label="visited"), Patch(color=LIGHT, label="certified safe"),
             Patch(color=GREY, label="unknown (p = P(prohibited))"), Patch(color=RED, label="certified prohibited"),
             plt.Line2D([], [], color=BLUE, lw=2.5, label="planned route"),
             plt.Line2D([], [], marker="x", color="black", lw=0, label="hidden truth (not known to robot)")]
    fig.legend(handles=items, loc="lower center", ncol=3, fontsize=7, frameon=False)


def board_figure():
    """Single-board figure with the robot-view legend at the bottom. Returns (fig, ax)."""
    fig, ax = plt.subplots(figsize=(6.2, 6.8))
    legend(fig)
    fig.subplots_adjust(bottom=0.12)
    return fig, ax


def save_animation(steps, board, path):
    """GIF with one frame per decision."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    fig, ax = board_figure()

    def frame(i):
        ax.clear()
        draw_step(ax, steps[i], board)

    FuncAnimation(fig, frame, frames=len(steps)).save(path, writer=PillowWriter(fps=2))
    plt.close(fig)
