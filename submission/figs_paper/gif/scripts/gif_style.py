"""Shared paper styling, timebase and decoded-frame checks for the blog GIFs."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OUT.parent))
from paper_style import COLORS, FILLS, FULL_WIDTH, apply

apply()
FPS = 12.5
DPI = 152
HOLD = 22  # 1.76 s; Pillow coalesces identical frames.
WIDTH = FULL_WIDTH * 72
INK = "#222222"
GREY = COLORS["scratch"]
EDGE = FILLS["edge"]
LIGHT = FILLS["target"]
WHITE = FILLS["data"]
BLUE = COLORS["cpc"]
RED = COLORS["jepa"]


def ease(value):
    w = min(1., max(0., value))
    return w * w * (3 - 2 * w)


def phase(frame, start, end):
    return ease((frame - start) / (end - start))


def canvas(height):
    fig = plt.figure(figsize=(FULL_WIDTH, height / 72), dpi=DPI, facecolor=WHITE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(height, 0), aspect="equal")
    ax.axis("off")
    return fig, ax


def label(ax, x, y, value, size=8.5, color=INK, ha="left", **kwargs):
    return ax.text(x, y, value, fontsize=size, color=color, ha=ha, va="center",
                   zorder=6, **kwargs)


def line(ax, a, b, color=LIGHT, lw=.8, **kwargs):
    ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, **kwargs)


def point(ax, x, y, marker, color, size=4.5, fill=None, **kwargs):
    ax.plot(x, y, marker=marker, ms=size, ls="none", mec=color,
            mfc=color if fill is None else fill, mew=.9, zorder=4, **kwargs)


def box(ax, x, y, w, h, fill, edge, alpha=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, fc=fill, ec=edge, lw=.8,
                                boxstyle="round,pad=0,rounding_size=2", alpha=alpha))


def arrow(ax, a, b, color, lw=1, **kwargs):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8,
                                 linewidth=lw, color=color, shrinkA=0, shrinkB=0,
                                 zorder=3, **kwargs))


def save(fig, draw, name, final, samples):
    path = OUT / f"{name}.gif"
    anim = FuncAnimation(fig, draw, frames=range(final + HOLD), repeat=True,
                         interval=1000 / FPS, cache_frame_data=False)
    anim.save(path, writer=PillowWriter(fps=FPS), dpi=DPI)
    plt.close(fig)

    preview = OUT / "frames"
    preview.mkdir(exist_ok=True)
    # Sample by playback time because the encoder merges repeated frames.
    ms = round(1000 / FPS)
    elapsed = 0
    extracted = set()
    with Image.open(path) as gif:
        assert gif.info["loop"] == 0 and 900 <= gif.width <= 1100
        for i in range(gif.n_frames):
            gif.seek(i)
            end = elapsed + gif.info["duration"]
            for frame, tag in samples.items():
                if elapsed <= frame * ms < end:
                    gif.convert("RGB").save(preview / f"{name}_{tag}.png")
                    extracted.add(tag)
            elapsed = end
        assert 1500 <= gif.info["duration"] <= 2000
        assert elapsed == (final + HOLD) * ms and extracted == set(samples.values())
        print(f"{name}: {gif.size}, {gif.n_frames} frames, {elapsed} ms, "
              f"final hold {gif.info['duration']} ms, {path.stat().st_size:,} bytes")
    assert path.stat().st_size < 4_000_000
