"""Generate the browser-tab icon.

Run when the theme changes:

    python assets/make_favicon.py

Deliberately plain. A favicon is 16 logical pixels in a crowded tab strip, so
it gets one idea: three ascending bars, the same neutral ink the rest of the
chrome uses, with a single accent bar in the series-1 blue. The default emoji
was a full-colour chart glyph that read as louder than the entire dashboard.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent / "favicon.png"

SIZE = 256          # rendered large, downscaled by the browser
SURFACE = (17, 17, 19, 255)      # --card
INK = (161, 161, 170, 255)       # --ink-secondary
ACCENT = (57, 135, 229, 255)     # --series-1
RADIUS = 56


def build() -> Image.Image:
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle([0, 0, SIZE - 1, SIZE - 1], radius=RADIUS, fill=SURFACE)

    # Three bars, ascending. The tallest carries the accent; the others recede.
    bar_w = 34
    gap = 26
    total = 3 * bar_w + 2 * gap
    x = (SIZE - total) // 2
    base = SIZE - 62
    heights = (58, 96, 134)

    for i, h in enumerate(heights):
        colour = ACCENT if i == 2 else INK
        draw.rounded_rectangle([x, base - h, x + bar_w, base],
                               radius=bar_w // 2, fill=colour)
        x += bar_w + gap

    return img


if __name__ == "__main__":
    build().save(OUT, format="PNG")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
