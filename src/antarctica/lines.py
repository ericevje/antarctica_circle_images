"""Finds a long line in a photo: a coast or ridge that crosses from side to side.

Photos are turned so that the line has its light side above and its dark side below.
For each angle, the best path from left to right is found by dynamic programming: it
follows the strongest light-to-dark step, one column at a time. Capping the step means
a path can't make up for a gap with one very strong cliff.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

SCALE = 2  # photos are halved to look for lines
TURNS = (0, 90, 180, 270)
TILTS = (-18, -12, -6, 0, 6, 12, 18)  # more than this needs too much zoom
REACH = 6  # how far each side of the line to compare, in halved pixels
CAP = 30  # brightness steps above this count for little more
PULL = 0.2  # how much more, so that the path settles on the exact edge
BEND = 0.35  # cost of moving up or down by one pixel


@dataclass
class Trace:
    """A line across one photo at one angle, in halved pixels from the photo's center."""
    angle: float
    y: np.ndarray  # height of the line in each column
    step: np.ndarray  # light side minus dark side, in brightness levels
    light: np.ndarray
    dark: np.ndarray


def turned(crop, angle, resample=Image.BILINEAR):
    return crop.rotate(angle, resample, fillcolor=0)


def trace(small, angle):
    """The best left-to-right line in a halved photo, once turned by `angle`."""
    n, h = small.size
    a = np.asarray(turned(small, angle).filter(ImageFilter.GaussianBlur(1.2))).astype(np.float32)
    inside = np.asarray(turned(Image.new("L", small.size, 255), angle, Image.NEAREST)) > 0
    total = np.vstack([np.zeros((1, n), np.float32), np.cumsum(a, 0)])
    rows = np.arange(h)
    up, down = np.clip(rows - REACH, 0, h), np.clip(rows + REACH, 0, h)
    light = (total[rows] - total[up]) / REACH
    dark = (total[down] - total[rows]) / REACH
    step = light - dark
    step[:REACH] = step[-REACH:] = 0
    step[~(inside & np.roll(inside, REACH, 0) & np.roll(inside, -REACH, 0))] = 0

    gain = np.clip(step, -CAP, CAP) + PULL * np.maximum(step - CAP, 0)
    best, back = gain[:, 0].copy(), np.zeros((h, n), np.int8)
    moves = (0, -1, 1, -2, 2)
    for x in range(1, n):
        options = np.full((len(moves), h), -1e9, np.float32)
        for k, m in enumerate(moves):  # came from row y - m
            lo, hi = max(0, m), min(h, h + m)
            options[k, lo:hi] = best[lo - m : hi - m] - BEND * m * m
        pick = options.argmax(0)
        back[:, x] = np.take(moves, pick)
        best = options[pick, rows] + gain[:, x]
    y = np.empty(n, int)
    y[-1] = best.argmax()
    for x in range(n - 1, 0, -1):
        y[x - 1] = y[x] - back[y[x], x]
    at = np.arange(n)
    smooth = np.convolve(np.pad(y.astype(float), 3, "reflect", reflect_type="odd"),
                         np.ones(7) / 7, "valid")
    return Trace(angle, smooth - h / 2, step[y, at], light[y, at], dark[y, at])


def traces(crop):
    """The best line at every angle."""
    small = crop.resize((crop.width // SCALE,) * 2, Image.BOX)
    return [trace(small, turn + tilt) for turn in TURNS for tilt in TILTS]


def strength(step):
    """How clear a line is, judged by its weakest parts: about 0 for no line."""
    return float(np.percentile(step, 10))
