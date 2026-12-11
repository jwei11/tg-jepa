"""Replay the original fig_events.gif fixture with causal endpoint histories."""
from collections import Counter

from matplotlib.patches import Circle

from gif_style import (BLUE, COLORS, EDGE, FILLS, GREY, LIGHT, RED, WHITE, arrow, box,
                       canvas, ease, label, line, phase, point, save)

# Same event order, query, candidate order and illustrative scorer as
# submission/codex2/gif/make_gif.py. Event times are one-based.
PAST = (("u", "d"), ("x", "a"), ("u", "a"), ("u", "c"), ("y", "v"),
        ("u", "v"), ("u", "c"), ("x", "d"), ("u", "v"), ("u", "c"), ("y", "a"))
QUERY = ("u", "v")
QUERY_T = len(PAST) + 1
LIMIT = 6
ITEMS = ("a", "c", "v", "d")
USERS = ("u", "x", "y")
EVENT_FRAMES = 9
FREEZE = len(PAST) * EVENT_FRAMES
SCORE = FREEZE + 20
SORT, REVEAL, FINAL = SCORE + 15, SCORE + 30, SCORE + 41
HEIGHT = 245


def window(past, node):
    entries = [(t, item if user == node else user)
               for t, (user, item) in enumerate(past, 1) if node in (user, item)]
    return entries[-LIMIT:]


def panel(ax, x, y, letter, description):
    label(ax, x, y, f"({letter})", 9.5, fontweight="bold")
    label(ax, x + 18, y, description, 9)


def stream(ax, past, kept, frame, reveal):
    panel(ax, 13, 13, "a", "Event stream")
    label(ax, 472, 13, "Event time", 8, GREY, "right")
    arrow(ax, (19, 46), (474, 46), COLORS["analytic"], .8)
    for t in range(1, QUERY_T + 1):
        x = 28 + (t - 1) * 39.1
        label(ax, x, 58, str(t), 7.5, GREY, "center")
        if t <= len(past):
            color = BLUE if t in kept else GREY
            pair = "–".join(past[t - 1])
            alpha = (.35 + .65 * ease((frame % EVENT_FRAMES) / 4)
                     if t == len(past) and frame < FREEZE else 1.)
            label(ax, x, 33, pair, 8, color, "center", alpha=alpha)
            point(ax, x, 46, "o", color, 4.5, color if t in kept else WHITE)
        elif t == QUERY_T and frame >= FREEZE:
            label(ax, x, 33, "u–v" if reveal > 0 else "u–?", 8,
                  RED if reveal > 0 else EDGE, "center")
            point(ax, x, 46, "D", RED if reveal > 0 else EDGE, 5)
        else:
            point(ax, x, 46, ".", COLORS["analytic"], 3)


def graph(ax, past, kept, frame, reveal):
    panel(ax, 13, 81, "b", "User–item graph")
    ux, ix = 32, 123
    uy = dict(zip(USERS, [124, 160, 196]))
    iy = dict(zip(ITEMS, [117, 145, 173, 201]))
    label(ax, ux, 100, "User", 8, GREY, "center")
    label(ax, ix, 100, "Item", 8, GREY, "center")
    for u, v in dict.fromkeys(past):
        color = BLUE if u == "u" and v in kept else COLORS["past"]
        line(ax, (ux, uy[u]), (ix, iy[v]), color, lw=.8)
    if frame < FREEZE:
        u, v = past[-1]
        pos = ease((frame % EVENT_FRAMES) / (EVENT_FRAMES - 1))
        x = ux + (ix - ux) * pos
        y = uy[u] + (iy[v] - uy[u]) * pos
        point(ax, x, y, "o", WHITE, 4.5, BLUE if u == "u" else EDGE)
    if reveal > 0:
        arrow(ax, (ux + 8, uy["u"] + 3), (ix - 8, iy["v"] + 3), RED, lw=1.2,
              linestyle=(0, (3, 2)), connectionstyle="arc3,rad=.32", alpha=reveal)
    for nodes, x in [(uy, ux), (iy, ix)]:
        for node, y in nodes.items():
            focus = node == "v" and reveal > 0
            color = RED if focus else BLUE if node == "u" else EDGE
            ax.add_patch(Circle((x, y), 7, fc=WHITE, ec=color, lw=.8, zorder=5))
            label(ax, x, y, node, 8, color, "center")
    if frame < FREEZE:
        label(ax, 16, 225, f"t = {len(past)}     {'–'.join(past[-1])} arrives", 8, EDGE)
    else:
        label(ax, 16, 225, "Observed: u–v" if reveal > 0 else "Query: u–?",
              8, RED if reveal > 0 else EDGE)


def histories(ax, past, frame, reveal):
    panel(ax, 160, 81, "c", "Endpoint histories")
    label(ax, 472, 81, "Window: 6 events (model: 32)", 7.5, GREY, "right")
    label(ax, 160, 101, "Node", 8, GREY)
    label(ax, 191, 101, "Partners, oldest first", 8, GREY)
    label(ax, 352, 101, "Prior visits", 8, GREY)
    label(ax, 469, 101, "Rank", 8, GREY, "right")
    counts = Counter(v for _, v in window(past, "u"))
    ordered = sorted(ITEMS, key=lambda item: -counts[item])
    # Fade between the two orders to keep moving row labels from overprinting.
    sort = phase(frame, SORT, SORT + 11)
    sorted_rows = sort >= .5
    opacity = abs(2 * sort - 1)
    candidates = ordered if sorted_rows else ITEMS
    growth = phase(frame, SCORE, SCORE + 12)
    for i, node in enumerate(("u", *candidates)):
        y = 118 if i == 0 else 124 + 20 * i
        a = 1 if node == "u" else opacity
        color = BLUE if node == "u" else RED if node == QUERY[1] and reveal > 0 else EDGE
        label(ax, 163, y, node, 8.5, color, alpha=a)
        recent = window(past, node)
        for j in range(LIMIT):
            x = 191 + 24 * j
            filled = j < len(recent)
            fill = FILLS["encoder"] if filled and node == "u" else WHITE
            edge = BLUE if filled and node == "u" else COLORS["analytic"] if filled else LIGHT
            box(ax, x, y - 6.7, 20, 13.4, fill, edge, a)
            if filled:
                label(ax, x + 10, y, recent[j][1], 8, color, "center", alpha=a)
        if i and frame >= SCORE:
            line(ax, (354, y), (401, y), LIGHT, lw=2, alpha=a * growth)
            if counts[node]:
                line(ax, (354, y), (354 + 47 * counts[node] * growth / 3, y),
                     color, lw=2, alpha=a)
            label(ax, 410, y, str(counts[node]), 7.5, color, alpha=a * growth)
            if sorted_rows:
                label(ax, 469, y, f"#{i}", 7.5, color, "right", alpha=a)
    line(ax, (160, 132), (473, 132))
    if frame < FREEZE:
        note = "Blue events are in u’s current window."
    elif frame < SCORE:
        note = "Read u and each candidate through t = 11."
    else:
        note = "Illustrative score = prior visits in u’s window."
    label(ax, 160, 225, note, 8, EDGE)


def main():
    fig, ax = canvas(HEIGHT)

    def draw(frame):
        ax.clear()
        ax.set(xlim=(0, 486), ylim=(HEIGHT, 0), aspect="equal")
        ax.axis("off")
        past = PAST[:min(len(PAST), frame // EVENT_FRAMES + 1)]
        recent = window(past, "u")
        reveal = phase(frame, REVEAL, FINAL)
        stream(ax, past, {t for t, _ in recent}, frame, reveal)
        line(ax, (13, 69), (473, 69))
        line(ax, (147, 79), (147, 233))
        graph(ax, past, {item for _, item in recent}, frame, reveal)
        histories(ax, past, frame, reveal)

    save(fig, draw, "gif_events", FINAL,
         {31: "arrival", 86: "window", SORT - 1: "scored", FINAL: "ranked"})


if __name__ == "__main__":
    main()
