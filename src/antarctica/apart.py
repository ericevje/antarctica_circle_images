"""Keeps photos that look alike away from each other in the circle.

Neighbors on a film roll show nearly the same thing, and so do many plain frames. Photos
only trade places within their row, so the gradient stays as it is.
"""

import math
import random

import numpy as np
from PIL import Image

REACH = 3.2  # photos closer than this many tiles should differ
ALIKE = 0.75  # looks more alike than this (1 is identical) count against a pair
STEPS = 1000  # tries for each photo


def signature(im):
    """A tiny copy with brightness and contrast evened out, for comparing looks."""
    a = np.asarray(im.convert("L").resize((12, 12), Image.BOX)).astype(float)
    a -= a.mean()
    return (a / (np.linalg.norm(a) + 6)).ravel()  # nearly blank photos stay close to zero


def likeness(signatures, rolls):
    """How alike every two photos are, from 0 to 1. The same roll always counts as 1."""
    s = np.array(signatures)
    looks = np.clip((s @ s.T - ALIKE) / (1 - ALIKE), 0, 1)
    names = np.unique(rolls, return_inverse=True)[1]
    out = np.maximum(looks, names[:, None] == names[None])
    np.fill_diagonal(out, 0)
    return out


def nearby(boxes, tile):
    """For each slot, the slots within REACH: [[(slot, weight)]]. Closer ones weigh more."""
    x = np.array([b[0] + b[2] / 2 for b in boxes]) / tile
    y = np.array([b[1] + b[3] / 2 for b in boxes]) / tile
    out = []
    for k in range(len(boxes)):
        far = np.hypot(x - x[k], y - y[k])
        out.append([(int(m), float((1 - far[m] / REACH) ** 2))
                    for m in np.flatnonzero(far < REACH) if m != k])
    return out


def spread(boxes, tile, alike, seed=7, steps=None):
    """Which photo goes in each slot, starting from photo k in slot k."""
    rng = random.Random(seed)
    table, near = alike.tolist(), nearby(boxes, tile)
    rows = {}
    for k, b in enumerate(boxes):
        rows.setdefault(b[1], []).append(k)
    mates = [rows[b[1]] for b in boxes]
    now = list(range(len(boxes)))
    cost = lambda k: sum(table[now[k]][now[m]] * w for m, w in near[k])
    steps = steps or STEPS * len(boxes)
    for n in range(steps):
        heat = 0.3 * 0.003 ** (n / steps)
        a = int(rng.random() * len(now))
        b = mates[a][int(rng.random() * len(mates[a]))]
        if a == b:
            continue
        before = cost(a) + cost(b)
        now[a], now[b] = now[b], now[a]
        change = cost(a) + cost(b) - before
        if change > 0 and rng.random() >= math.exp(-change / heat):
            now[a], now[b] = now[b], now[a]
    return now


def touching(boxes, tile):
    """Pairs of slots that share an edge or a corner."""
    return [(k, m) for k, a in enumerate(boxes) for m, b in enumerate(boxes[k + 1 :], k + 1)
            if abs(a[1] - b[1]) <= tile + 1 and a[0] <= b[0] + b[2] + 1 and b[0] <= a[0] + a[2] + 1]
