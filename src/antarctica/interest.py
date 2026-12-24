"""Scores how interesting a photo is to look at, from 0 to 1.

Three things are measured, after removing lens shading:

  outlines  strength of edges once fine grain is blurred away: coasts, ridges, cracks
  shapes    contrast between large light and dark areas
  variety   whether the detail gathers somewhere, rather than being even all over

Each is then ranked among the photos closest in brightness, because dark photos have
less range to work with and would always lose to brighter ones. A score of 0.8 means
"beats about 80% of photos this bright".

This measures how much is going on, not taste. A lone iceberg in black water scores low.
"""

import functools
from typing import NamedTuple

import numpy as np
from PIL import Image

from .crop import surface

SIZE = 256
WEIGHTS = (0.4, 0.3, 0.3)  # outlines, shapes, variety
NEIGHBORS = 60  # how many photos of similar brightness to rank against


class Look(NamedTuple):
    outlines: float
    shapes: float
    variety: float


@functools.cache
def blur_matrix(sigma):
    """Gaussian blur along one axis, as a matrix. Edges are mirrored."""
    r = int(4 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    m = np.zeros((SIZE, SIZE + 2 * r))
    for i in range(SIZE):
        m[i, i : i + 2 * r + 1] = k / k.sum()
    return m @ np.pad(np.eye(SIZE), ((r, r), (0, 0)), "reflect")


def blur(a, sigma):
    m = blur_matrix(sigma)
    return m @ a @ m.T


def look(crop):
    a = np.asarray(crop.convert("L").resize((SIZE, SIZE), Image.LANCZOS)).astype(float)
    flat = (a - surface(a)) * 10 / np.sqrt(a.mean() + 12)  # even out dark and light photos
    gy, gx = np.gradient(blur(flat, 2.5))
    edges = np.hypot(gx, gy)
    tiles = edges.reshape(8, SIZE // 8, 8, SIZE // 8).mean((1, 3))
    return Look(float(np.minimum(edges, 6).mean()),  # capped, so one cliff can't win alone
                float(blur(flat, 10).std()),
                float(np.sqrt(tiles).std()))


def rate(brightness, looks, reference):
    """Score one photo against `reference`, a list of (brightness, Look)."""
    if not reference:
        return 0.5
    near = sorted(reference, key=lambda r: abs(r[0] - brightness))[:NEIGHBORS]
    others = np.array([r[1] for r in near])
    mine = np.array(looks)
    beaten = (others < mine).mean(0) + (others == mine).mean(0) / 2
    return float(beaten @ WEIGHTS)
