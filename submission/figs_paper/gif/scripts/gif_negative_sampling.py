"""A chronological toy example of a sampled negative becoming a future link."""
from matplotlib.path import Path
from matplotlib.patches import FancyArrowPatch

from gif_style import (BLUE, COLORS, EDGE, GREY, LIGHT, WHITE, arrow, box, canvas,
                       label, line, phase, point, save)

FUTURE = COLORS["future"]
FINAL = 109


def card(ax, x, y, role, place, fill, edge, text_color, opacity):
    box(ax, x - 57, y, 114, 29, fill, edge, opacity)
    label(ax, x, y + 8, role, 7.5, text_color, "center", alpha=opacity)
    label(ax, x, y + 20, place, 9, text_color, "center", alpha=opacity)


def main():
    fig, ax = canvas(234)

    def draw(frame):
        ax.clear()
        ax.set(xlim=(0, 486), ylim=(234, 0), aspect="equal")
        ax.axis("off")
        monday, later = 96, 385
        positive = phase(frame, 0, 9)
        negative = phase(frame, 12, 22)
        train = phase(frame, 32, 55)
        advance = phase(frame, 60, 79)
        future = phase(frame, 79, 90)
        link = phase(frame, 93, FINAL)

        label(ax, 16, 31, "Alice", 9)
        label(ax, monday, 15, "Monday", ha="center")
        label(ax, later, 15, "Next month", ha="center", alpha=.4 + .6 * advance)
        arrow(ax, (48, 31), (464, 31), COLORS["analytic"], .8)
        point(ax, later, 31, "o", COLORS["analytic"], 4, WHITE)
        line(ax, (monday, 31), (monday + advance * (later - monday), 31), EDGE)
        point(ax, monday, 31, "o", EDGE, 4)
        point(ax, monday + advance * (later - monday), 31, "o", EDGE, 4.5)

        line(ax, (monday, 33), (monday, 47), COLORS["analytic"], alpha=positive)
        card(ax, monday, 47, "Positive review", "Café X", BLUE, BLUE, WHITE, positive)
        line(ax, (monday, 76), (monday, 91), COLORS["analytic"], alpha=negative,
             ls=(0, (2, 2)))
        card(ax, monday, 91, "Sampled negative", "Bakery Y", WHITE, GREY, EDGE, negative)
        line(ax, (later, 33), (later, 47), COLORS["analytic"], alpha=future)
        card(ax, later, 47, "Observed review", "Bakery Y", FUTURE, FUTURE, WHITE, future)

        # A horizontal tangent leaves the sampled box; the arrow enters the
        # observed box from below, so the connection never crosses the timeline.
        curve = Path([(155, 105.5), (294, 105.5), (385, 111), (385, 78)],
                     [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
        ax.add_patch(FancyArrowPatch(path=curve, arrowstyle="-|>", mutation_scale=9,
                                     lw=1, ls=(0, (3, 2)), color=FUTURE, alpha=link))
        label(ax, 268, 94, "false negative", 8.5, FUTURE, "center", alpha=link)

        line(ax, (16, 137), (470, 137))
        label(ax, 19, 155, "Monday training rule", color=EDGE, alpha=negative)
        label(ax, 19, 193, "score(Alice, Café X) > score(Alice, Bakery Y)",
              size=9, alpha=negative)

        label(ax, 250, 155, "Illustrative scores", color=EDGE, alpha=negative)
        for y, place, value, color in [(183, "Café X", .8, BLUE),
                                       (205, "Bakery Y", .92 - .70 * train, EDGE)]:
            label(ax, 250, y, place, 8, color, alpha=negative)
            line(ax, (301, y), (435, y), LIGHT, lw=2.4, alpha=negative)
            line(ax, (301, y), (301 + 134 * value, y), color, lw=2.4, alpha=negative)
            label(ax, 466, y, f"{value:.2f}", 7.5, color, "right", alpha=negative)

    save(fig, draw, "gif_negative_sampling", FINAL,
         {10: "review", 26: "sample", 56: "trained", FINAL: "future"})


if __name__ == "__main__":
    main()
