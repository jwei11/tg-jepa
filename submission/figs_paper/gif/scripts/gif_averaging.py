"""Cosine ranking with a growing set of equally likely next-place embeddings."""
import math

import numpy as np
from matplotlib.patches import Circle

from gif_style import (BLUE, COLORS, EDGE, GREY, LIGHT, RED, WHITE, arrow, canvas,
                       label, line, phase, point, save)

ANGLES = np.array([65., -15., 78., -74., 44., -50., 97., -116.])
WRONG = np.array([7., 139., 168., -158., -133.])
STAGES = ((13, 32, 2), (48, 68, 4), (85, 107, 8))
FINAL = STAGES[-1][1]
CENTER = np.array([119., 110.])
RADIUS = 84.


def vectors(angles):
    a = np.deg2rad(angles)
    return np.column_stack((np.cos(a), np.sin(a)))


def places(frame):
    # Each existing place gains one equally likely branch. Move the new branch
    # on the circle so the normalized mean is exact even between keyframes.
    angles = ANGLES[:1]
    for start, end, k in STAGES:
        if frame <= start:
            break
        old, new = ANGLES[:k // 2], ANGLES[k // 2:k]
        angles = np.r_[old, old + (new - old) * phase(frame, start, end)]
    return vectors(angles)


def plot_xy(unit):
    return CENTER + RADIUS * np.array([1., -1.]) * unit


def geometry(frame):
    plausible = places(frame)
    mean = plausible.mean(axis=0)
    guess = mean / np.linalg.norm(mean)
    scores = np.vstack((plausible, vectors(WRONG))) @ guess
    rank = 1 + np.count_nonzero(scores > scores[0] + 1e-10)
    return plausible, mean, guess, scores, rank


def main():
    fig, ax = canvas(220)
    crossing = next(f for f in range(FINAL) if
                    geometry(f)[3][len(places(f))] > geometry(f)[3][0] + 1e-10)

    def draw(frame):
        ax.clear()
        ax.set(xlim=(0, 486), ylim=(220, 0), aspect="equal")
        ax.axis("off")
        p, mean, guess, scores, rank = geometry(frame)
        k = len(p)
        ax.add_patch(Circle(CENTER, RADIUS, fc=WHITE, ec=COLORS["analytic"], lw=.8))
        line(ax, (21, 110), (217, 110))
        line(ax, (119, 12), (119, 207))
        label(ax, 217, 119, "x", 8, GREY, "center")
        label(ax, 129, 12, "y", 8, GREY, "center")

        for i, v in enumerate(vectors(WRONG)):
            point(ax, *plot_xy(v), "x" if i == 0 else ".", EDGE if i == 0 else GREY,
                  6 if i == 0 else 4.5)
        for i, v in enumerate(p):
            point(ax, *plot_xy(v), "D" if i == 0 else "o", BLUE, 5 if i == 0 else 4.5)

        arrow(ax, CENTER, plot_xy(guess * .95), RED, lw=1.35)
        point(ax, *CENTER, ".", GREY, 3)
        if np.linalg.norm(guess - mean) * RADIUS > 3.5:
            point(ax, *plot_xy(mean), "s", GREY, 3.2, fill=WHITE)
        point(ax, *plot_xy(guess), "o", RED, 10, fill="none")
        pulse = (frame - crossing) / 15
        if 0 <= pulse < 1:
            point(ax, *plot_xy(vectors(WRONG[:1])[0]), "o", COLORS["accent"],
                  9 + 5 * pulse, fill="none", alpha=math.sin(math.pi * pulse))

        x = 245
        label(ax, x, 22, f"k = {k}", 9)
        label(ax, x, 36, f"rank of true place: {rank}/{len(scores)}")
        line(ax, (x, 49), (466, 49))
        label(ax, x, 64, "Cosine to the JEPA guess", 8.5)
        for y, title, value, color in [(80, "True place", scores[0], BLUE),
                                      (94, "Popular place", scores[k], EDGE)]:
            label(ax, x, y, title, 8, color)
            line(ax, (320, y), (431, y), LIGHT, lw=2.2)
            line(ax, (320, y), (320 + 111 * value, y), color, lw=2.2)
            label(ax, 464, y, f"{value:.2f}", 7.5, color, "right")
        line(ax, (x, 109), (466, 109))
        keys = [("D", BLUE, "True next place for u", 5, BLUE),
                ("o", BLUE, "Other plausible place", 4.5, BLUE),
                ("o", RED, "JEPA guess (normalized mean)", 7.5, "none"),
                ("s", GREY, "Mean before normalization", 3.2, WHITE),
                ("x", EDGE, "Wrong popular place", 6, EDGE),
                (".", GREY, "Other wrong place", 4.5, GREY)]
        for i, (mark, color, title, size, fill) in enumerate(keys):
            y = 126 + 15.3 * i
            point(ax, x + 4, y, mark, color, size, fill)
            label(ax, x + 16, y, title, 8)

    # Preserve an exact final hold as the last stage finishes moving.
    save(fig, draw, "gif_averaging", FINAL,
         {0: "k1", crossing + 7: "overtake", 72: "k4", 107: "k8"})


if __name__ == "__main__":
    main()
