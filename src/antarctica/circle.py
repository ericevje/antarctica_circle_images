"""Arranges cropped frames in a disc on white, brightest at the top."""

import math

import numpy as np
from PIL import Image, ImageDraw

MARGIN = 0.08  # white border on each side, as a share of the disc's diameter


ROUND = ("smooth", "even")  # edges that trim a true circle


def disc_rows(n, edge="smooth"):
    """Split n frames into rows whose lengths follow a circle's chords.

    A row must fill the disc at its widest, which for the first and last rows is much
    wider than at their middle. "even" shares out frames by that width, so none is
    stretched to fit. "smooth" goes by the middle; it is kept for circles made with it.
    """
    rows = max(1, round(math.sqrt(4 * n / math.pi)))
    where = [abs((2 * i + 1) / rows - 1) for i in range(rows)]
    if edge == "even":
        where = [max(0, w - 1 / rows) for w in where]
    chord = [math.sqrt(1 - w**2) for w in where]
    ideal = [c * n / sum(chord) for c in chord]
    count = [max(1, int(x)) for x in ideal]
    while sum(count) < n:
        count[max(range(rows), key=lambda j: ideal[j] - count[j])] += 1
    while sum(count) > n:
        count[max(range(rows), key=lambda j: count[j] - ideal[j])] -= 1
    return count


def cover(im, w, h):
    """Resize and center-crop to exactly w x h."""
    k = max(w / im.width, h / im.height)
    im = im.resize((max(w, math.ceil(im.width * k)), max(h, math.ceil(im.height * k))), Image.LANCZOS)
    x, y = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((x, y, x + w, y + h))


def arrange(items, order="shuffle", seed=7, edge="smooth"):
    """Turn [(brightness, name)] into a list of names in slot order.

    Slots run left to right, top to bottom. "shuffle" mixes the frames within
    each row, so the circle does not darken from left to right; "rows" sorts
    them strictly.
    """
    names = [name for _, name in sorted(items, key=lambda t: -t[0])]
    if order == "rows":
        return names
    rng = np.random.default_rng(seed)
    out, start = [], 0
    for n in disc_rows(len(names), edge):
        row = names[start : start + n]
        start += n
        out += [row[i] for i in rng.permutation(n)]
    return out


def slots(n, tile, edge="smooth"):
    """Where each of n frames goes: (side of the square, [(x, y, w, h)]).

    edge "smooth" or "even" fills a true circle, whose edge trims the outer frames;
    "stepped" keeps every frame whole.
    """
    counts = disc_rows(n, edge)
    size = len(counts) * tile
    side = max(size, max(counts) * tile) if edge == "stepped" else size
    boxes = []
    for r, count in enumerate(counts):
        width = count * tile
        if edge in ROUND:  # wide enough to fill the disc at its widest in this row
            y0, y1 = r * tile - size / 2, (r + 1) * tile - size / 2
            nearest = 0 if y0 < 0 < y1 else min(abs(y0), abs(y1))
            width = 2 * math.sqrt((size / 2) ** 2 - nearest**2)
        left = (side - width) / 2
        for i in range(count):
            x0, x1 = round(left + i * width / count), round(left + (i + 1) * width / count)
            boxes.append((x0, (side - size) // 2 + r * tile, x1 - x0, tile))
    return side, boxes


def draw(paths, tile=600, gap=0, margin=MARGIN, edge="smooth"):
    """Draw the circle from image files given in slot order."""
    side, boxes = slots(len(paths), tile, edge)
    sheet = Image.new("L", (side, side), 255)
    for path, (x, y, w, h) in zip(paths, boxes):
        with Image.open(path) as im:
            sheet.paste(cover(im, w - gap, h - gap), (x + gap // 2, y + gap // 2))

    if edge in ROUND:
        big = Image.new("L", (side * 2, side * 2), 0)  # drawn at 2x for a soft edge
        ImageDraw.Draw(big).ellipse((0, 0, side * 2 - 1, side * 2 - 1), fill=255)
        disc = big.resize((side, side), Image.BOX)
        sheet = Image.composite(sheet, Image.new("L", (side, side), 255), disc)

    pad = round(side * margin)
    out = Image.new("L", (side + 2 * pad, side + 2 * pad), 255)
    out.paste(sheet, (pad, pad))
    return out
