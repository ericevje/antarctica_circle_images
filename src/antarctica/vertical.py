"""Runs lines down the circle, from the bright rows to the dark ones. The last step of `make`.

Each photo on a line keeps to the brightness of its row, so the gradient holds. Rows are
staggered, so a line leaving one photo enters whichever photo lies below that point.

Lines are found lying on their side, light above and dark below, as in lines.py, and
stood up at the end. Turned clockwise, the light side ends up on the right and the line
is followed downwards; turned the other way, it is on the left and followed upwards.
"""

import csv
import hashlib
import json
import math
import os
import random
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .apart import likeness, nearby, signature
from .build import read_layout
from .checks import problem
from .circle import ROUND, cover, disc_rows, draw, slots
from .crop import brightness
from .gather import usable
from .lines import SCALE, strength, trace, traces, turned
from .pool import is_plain, read_pool
from .progress import Progress
from .project import is_photo, read_frames
from .runs import ENDS, GAP, SHIFT, TILE, TONE, TURN, ZOOMS, load
from .select import PER_ROLL

EDGE = 0.42  # how far from the middle of a photo its line may go, as a share of its width
BEAM = 250  # partial lines kept
LEVEL = 10  # how far a photo may be from the brightness of its row
STRAIGHT = 0.7  # lines closer to a ruler than this, in halved pixels, are film edges
STRIPS = 18  # parts of an edge that are compared
NEAR = 2  # how much more a seam beside a line matters than others
SEATINGS = 5  # arrangements tried; the softest is used
STEPS = 5000  # tries for each photo
APART = 200  # how much it matters that look-alikes aren't close, in brightness levels
HEAT = 60.0  # how freely it accepts worse arrangements at first, in brightness levels
CLUMP = 15  # how much it matters that photos with strong contrast are spread out, likewise
LANE = 0.4  # how far a line may stray from the middle of its lane, as a share of its width
SAME = 6  # partial lines that may end with the same photo
TRIES = 30
PREVIEW = 1000  # width of the picture on the progress page
RED = (255, 60, 40)
CW, CCW = -1, 1  # which way x runs, once a photo is stood up
NAMES = ("photo angle size cx top bottom start end turn_in turn_out light_in light_out "
         "dark_in dark_out clear level half").split()


@dataclass(frozen=True)
class Box:
    row: int
    x: float  # its center
    w: int


@dataclass
class Placed:
    slot: int
    view: int
    cy: float
    image: Image.Image  # still on its side
    ends: tuple  # ((x, direction) where the line comes in, and where it leaves)


def needed(level):
    """The weakest line worth using. Very dark and very bright photos have less range."""
    return np.minimum(12, 4 + 0.2 * np.minimum(level, 255 - np.asarray(level)))


def views(path):
    """Every way to show a photo with a clear line through it."""
    try:
        crop = load(path)
    except OSError:
        return []
    if problem(crop):
        return []
    small = crop.resize((crop.width // SCALE,) * 2, Image.BOX)
    rows = []
    for t in traces(crop):
        n, a = len(t.y), -math.radians(t.angle)
        if strength(t.step) < 0 and np.median(t.step) < 4:
            continue
        flat, spread = None, abs(math.cos(a)) + abs(math.sin(a))
        for zoom in ZOOMS:
            w = TILE / SCALE / zoom
            room = max(0, n / 2 - w / 2 * spread) if n / 2 - w / 2 * spread > -4 else -1
            if room < 0:
                continue
            reach = room * spread
            for cx in np.arange(-(reach // SHIFT) * SHIFT, reach + 0.1, SHIFT):
                i, j = max(0, round(n / 2 + cx - w / 2)), min(n, round(n / 2 + cx + w / 2))
                y, clear, k = t.y[i:j], strength(t.step[i:j]), ENDS
                if clear < 4:
                    continue
                x = np.arange(len(y))
                if np.std(y - np.polyval(np.polyfit(x, y, 1), x)) < STRAIGHT:
                    continue
                if flat is None:
                    flat = np.asarray(turned(small, t.angle)).astype(np.float32)
                cy = float(np.clip((y.min() + y.max()) / 2, -room, room))
                u, v = max(0, round(n / 2 + cy - w / 2)), min(n, round(n / 2 + cy + w / 2))
                level = float(flat[u:v:3, i:j:3].mean())
                if clear < needed(level):
                    continue
                rows.append((t.angle, w, cx, y.min(), y.max(), y[0], y[-1],
                             math.degrees(math.atan2(y[k] - y[0], k)),
                             math.degrees(math.atan2(y[-1] - y[-1 - k], k)),
                             t.light[i : i + k].mean(), t.light[j - k : j].mean(),
                             t.dark[i : i + k].mean(), t.dark[j - k : j].mean(), clear, level, n / 2))
    return rows


def find_views(paths, seen=lambda n: None):
    paths = [p for p in paths if is_photo(p.stem)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        found = []
        for n, (p, rows) in enumerate(zip(paths, pool.map(views, paths, chunksize=8)), 1):
            if rows:
                found.append((p, rows))
            if n % 100 == 0:
                seen(n)
    if not found:
        raise ValueError("none of the photos has a clear line across it")
    photo = np.concatenate([[k] * len(rows) for k, (_, rows) in enumerate(found)])
    values = np.array([r for _, rows in found for r in rows]).T
    return [p for p, _ in found], dict(zip(NAMES, [photo, *values]))


def edges(image, width):
    """Tones along the (left, right, top, bottom) of a photo as shown in a box this wide."""
    a = np.asarray(cover(image, width // 5, TILE // 5)).astype(float)
    along = lambda strip: np.array([part.mean() for part in np.array_split(strip, STRIPS)])
    return along(a[:, :3]), along(a[:, -3:]), along(a[:3].T), along(a[-3:].T)


def touching(boxes):
    """Every seam: (slot, slot, side by side?, where along each edge they meet, share)."""
    out = []
    for k, a in enumerate(boxes):
        for m in range(k + 1, len(boxes)):
            b = boxes[m]
            if b.row > a.row + 1:
                break
            if b.row == a.row:
                if m == k + 1:
                    out.append((k, m, True, np.arange(STRIPS), np.arange(STRIPS), 1.0))
                continue
            low, high = max(a.x - a.w / 2, b.x - b.w / 2), min(a.x + a.w / 2, b.x + b.w / 2)
            if high - low < TILE / STRIPS:
                continue
            x = np.linspace(low, high, STRIPS + 2)[1:-1]
            at = lambda q: ((x - q.x + q.w / 2) / q.w * STRIPS).astype(int).clip(0, STRIPS - 1)
            out.append((k, m, False, at(a), at(b), (high - low) / TILE))
    return out


def steps_at_seams(boxes, choices, fixed, down=1.0, fair=False):
    """How far tones step at each seam, for every pair of choices: [(slot, slot, table)].

    `choices[slot]` lists the edges of each photo, at each quarter turn, that could go there.
    `down` is how much seams between rows count, next to those side by side. `fair` counts
    only how much better or worse a pair is than usual for those two. Otherwise photos with
    strong edges, which match nothing well, end up at the rim, where there are fewer seams.
    """
    out = []
    for k, m, beside, i, j, share in touching(boxes):
        if k in fixed and m in fixed or not beside and not down:
            continue
        a = np.array([e[1 if beside else 3][i] for e in choices[k]])
        b = np.array([e[0 if beside else 2][j] for e in choices[m]])
        weight = (1 if beside else down) * share * (NEAR if k in fixed or m in fixed else 1)
        table = np.zeros((len(a), len(b)), np.float32)
        for i in range(len(a)):
            table[i] = np.abs(a[i] - b).mean(1) * weight
        if fair and k not in fixed and m not in fixed:
            table += table.mean() - table.mean(0) - table.mean(1)[:, None]
        out.append((k, m, [array("f", row.tobytes()) for row in table]))  # small, as there are many
    return out


def seat(rows, fixed, seams, seed=0, steps=1_000_000, apart=None):
    """Order and turn the photos of every row so that tones step as little as possible.

    `rows` gives each slot's row. Photos stay in their row, so the gradient can't change.
    Returns (total step, [choice for each slot]), where a choice is 4 x photo + turns, by
    simulated annealing. `apart` keeps look-alikes from each other: (which photo each choice
    is, per slot; how alike every two photos are; the slots near each slot, with weights).
    """
    who, alike, near = apart or ([], [], [()] * len(rows))
    rng = random.Random(seed)
    empty = {}
    for k, r in enumerate(rows):
        if k not in fixed:
            empty.setdefault(r, []).append(k)
    now = [0] * len(rows)
    for slots_here in empty.values():
        for n, k in enumerate(slots_here):
            now[k] = 4 * n
    free = [k for slots_here in empty.values() for k in slots_here]
    around = [[] for _ in rows]
    for seam in seams:
        around[seam[0]].append(seam)
        around[seam[1]].append(seam)
    photo = lambda k: who[k][now[k] // 4]

    def crowding(k):
        row = alike[photo(k)]
        return sum(row[photo(m)] * w for m, w in near[k])

    total = sum(t[now[k]][now[m]] for k, m, t in seams)
    if apart:
        total += sum(crowding(k) for k in range(len(rows))) / 2
    lowest, best = total, list(now)
    if not free:
        return total, best
    start = HEAT
    for n in range(steps):
        heat = start * (0.01 ** (n / steps))
        a = free[int(rng.random() * len(free))]
        here = empty[rows[a]]
        b = here[int(rng.random() * len(here))] if rng.random() < 0.6 else a
        was_a, was_b = now[a], now[b]
        crowd = crowding(a) + crowding(b) if apart and a != b else 0
        before = sum(t[now[k]][now[m]] for k, m, t in around[a])
        if a == b:
            now[a] = was_a // 4 * 4 + int(rng.random() * 4)
        else:
            before += sum(t[now[k]][now[m]] for k, m, t in around[b] if k != a and m != a)
            now[a] = was_b // 4 * 4 + int(rng.random() * 4)
            now[b] = was_a // 4 * 4 + int(rng.random() * 4)
        after = sum(t[now[k]][now[m]] for k, m, t in around[a])
        if a != b:
            after += sum(t[now[k]][now[m]] for k, m, t in around[b] if k != a and m != a)
            if apart:  # the pair itself counts twice, before and after, so it cancels out
                after += crowding(a) + crowding(b) - crowd
        if after <= before or rng.random() < math.exp((before - after) / heat):
            total += after - before
            if total < lowest - 1e-9:
                lowest, best = total, list(now)
        else:
            now[a], now[b] = was_a, was_b
    return lowest, best


def softest(rows, fixed, seams, apart=None):
    """The best of several arrangements."""
    with ProcessPoolExecutor(min(SEATINGS, max(1, (os.cpu_count() or 2) // 2))) as pool:
        tries = [pool.submit(seat, rows, fixed, seams, n, STEPS * len(rows), apart) for n in range(SEATINGS)]
        return min((t.result() for t in tries), key=lambda t: t[0])[1]


def sharpness(art, side, boxes, on_line):
    """The average step in tone at the seams of the finished picture, leaving out line joins:
    {(side by side?, beside a line?): levels}."""
    a, pad, radius = np.asarray(art).astype(float), (art.width - side) // 2, side / 2
    found = {(s, n): [] for s in (True, False) for n in (True, False)}
    for k, m, beside, _, _, _ in touching(boxes):
        p, q = boxes[k], boxes[m]
        if k in on_line and m in on_line:
            continue
        if beside:
            x, y = round(pad + radius + q.x - q.w / 2), pad + p.row * TILE
            one, two = a[y : y + TILE, x - 15 : x].mean(1), a[y : y + TILE, x : x + 15].mean(1)
            corners = [(x, y), (x, y + TILE)]
        else:
            x0 = round(pad + radius + max(p.x - p.w / 2, q.x - q.w / 2))
            x1 = round(pad + radius + min(p.x + p.w / 2, q.x + q.w / 2))
            y = pad + q.row * TILE
            one, two = a[y - 15 : y, x0:x1].mean(0), a[y : y + 15, x0:x1].mean(0)
            corners = [(x0, y), (x1, y)]
        if any(math.hypot(x - pad - radius, y - pad - radius) > radius - 20 for x, y in corners):
            continue
        parts = lambda v: np.array([part.mean() for part in np.array_split(v, STRIPS)])
        found[beside, k in on_line or m in on_line].append(np.abs(parts(one) - parts(two)).mean())
    return {key: float(np.mean(f)) if f else 0.0 for key, f in found.items()}


def slack(v, width):
    """How far up and down each view may slide in a box this wide: (low, high)."""
    a = -np.radians(v["angle"])
    c, s, share = np.cos(a), np.sin(a), width / TILE
    half, across = v["size"] / 2, v["size"] / 2 * share
    low = np.maximum(-1e9, v["bottom"] - EDGE * v["size"] * share)
    high = np.minimum(1e9, v["top"] + EDGE * v["size"] * share)
    for along, over in ((c, s), (-s, c)):
        room = v["half"] - 1 - np.abs(along) * half - np.abs(over) * across
        with np.errstate(divide="ignore", invalid="ignore"):
            p, q = (-room - along * v["cx"]) / over, (room - along * v["cx"]) / over
        still = np.abs(over) < 1e-9
        fits = np.where(np.abs(along * v["cx"]) <= room, 1e9, -1e9)
        low = np.maximum(low, np.where(still, -fits, np.minimum(p, q)))
        high = np.minimum(high, np.where(still, fits, np.maximum(p, q)))
        high = np.where(room < 0, -1e9, high)
    return low, high


class Search:
    """Finds one line at a time among the views and slots still free."""

    def __init__(self, v, boxes, levels, radius, near):
        """`near` lists the slots around each slot, as apart.nearby gives them."""
        self.near = [{m for m, _ in slots_near} for slots_near in near]
        self.v, self.boxes, self.radius = v, boxes, radius
        self.rows = max(b.row for b in boxes) + 1
        self.free = np.ones(len(v["photo"]), bool)
        self.taken = {}  # slot: the roll of the photo a line has put there
        self.at = [[k for k, b in enumerate(boxes) if b.row == r] for r in range(self.rows)]
        lows, highs = levels
        self.fits = [np.flatnonzero((v["level"] >= lows[r]) & (v["level"] <= highs[r]))
                     for r in range(self.rows)]
        self.room = {}
        self.lane = None  # (middle, how far to either side), to keep lines apart

    def slack(self, slot):
        """(views that fit this slot's row, lowest, highest)"""
        box = self.boxes[slot]
        if (box.row, box.w) not in self.room:
            at = self.fits[box.row]
            low, high = slack({k: a[at] for k, a in self.v.items()}, box.w)
            ok = low <= high
            self.room[box.row, box.w] = at[ok], low[ok], high[ok]
        return self.room[box.row, box.w]

    def inside(self, row, x):
        """Whether `x` is in the disc all the way down a row, with a little to spare."""
        far = max(abs(row * TILE - self.radius), abs((row + 1) * TILE - self.radius))
        ok = np.abs(x) < math.sqrt(max(0, self.radius**2 - far**2)) - 20
        return ok & (np.abs(x - self.lane[0]) <= self.lane[1]) if self.lane else ok

    def leaves(self, slot, i, cy, way):
        """Where the line leaves a view placed in a slot."""
        return self.boxes[slot].x + way * (self.v["end"][i] - cy) * TILE / self.v["size"][i]

    def under(self, row, x):
        """The slot at `x` in a row, unless a line already uses it."""
        for k in self.at[row]:
            b = self.boxes[k]
            if abs(x - b.x) <= b.w / 2:
                return None if k in self.taken else k

    def rolls_near(self, slot, line=()):
        """Rolls that can't be used in a slot: used close by, or as often as is allowed."""
        rolls = [self.taken[m] for m in self.near[slot] if m in self.taken]
        here = [int(self.v["roll"][i]) for _, i, _ in line]
        many = Counter([*self.taken.values(), *here])
        return (rolls + [r for (m, _, _), r in zip(line, here) if m in self.near[slot]]
                + [r for r, n in many.items() if n >= PER_ROLL])

    def best(self, way, start, banned):
        """The longest line from row `start`: [(slot, view, cy)]."""
        v, order = self.v, range(self.rows) if way == CW else range(self.rows - 1, -1, -1)
        order = list(order)[start:]
        beam, seen = [], {}
        for slot in self.at[order[0]]:
            if slot in self.taken:
                continue
            at, low, high = self.slack(slot)
            crowded = self.rolls_near(slot)
            for k in np.argsort(-v["clear"][at]):
                i = int(at[k])
                if v["roll"][i] not in crowded and self.free[i] and i not in banned and seen.get((slot, v["photo"][i]), 0) < 3:
                    seen[slot, v["photo"][i]] = seen.get((slot, v["photo"][i]), 0) + 1
                    cy = float(np.clip((v["start"][i] + v["end"][i]) / 2, low[k], high[k]))
                    come = self.boxes[slot].x + way * (v["start"][i] - cy) * TILE / v["size"][i]
                    if not (self.inside(order[0], come)
                            and self.inside(order[0], self.leaves(slot, i, cy, way))):
                        continue
                    beam.append((0.0, [(slot, i, cy)]))
                if len(beam) % 60 == 59:
                    break
        longest = beam[0][1] if beam else []
        bad = np.zeros(len(self.free), bool)
        bad[list(banned)] = True
        for row in order[1:]:
            grown = []
            for cost, line in beam:
                slot, i, cy = line[-1]
                x = self.leaves(slot, i, cy, way)
                if not self.inside(row, x):
                    continue
                below = self.under(row, x)
                if below is None:
                    continue
                at, low, high = self.slack(below)
                want = v["start"][at] - way * (x - self.boxes[below].x) * v["size"][at] / TILE
                slid = np.clip(want, low, high)
                gap = np.abs(want - slid) / v["size"][at]
                turn = np.abs(v["turn_in"][at] - v["turn_out"][i])
                tone = np.maximum(np.abs(v["light_in"][at] - v["light_out"][i]),
                                  np.abs(v["dark_in"][at] - v["dark_out"][i]))
                ok = (gap <= GAP) & (turn <= TURN) & (tone <= TONE) & self.free[at] & ~bad[at]
                ok &= ~np.isin(v["photo"][at], [v["photo"][j] for _, j, _ in line])
                ok &= ~np.isin(v["roll"][at], self.rolls_near(below, line))
                ok &= self.inside(row, self.leaves(below, at, slid, way))
                ok = np.flatnonzero(ok)
                total = (cost + gap[ok] / GAP + turn[ok] / TURN + 1.5 * tone[ok] / TONE
                         - 0.02 * np.minimum(v["clear"][at[ok]], 40))
                for q in np.argsort(total)[:30]:
                    grown.append((float(total[q]), line, below, int(at[ok[q]]), float(slid[ok[q]])))
            if not grown:
                break
            grown.sort(key=lambda g: g[0])
            beam, seen = [], {}
            for total, line, slot, i, cy in grown:
                if seen.get(v["photo"][i], 0) < SAME:
                    seen[v["photo"][i]] = seen.get(v["photo"][i], 0) + 1
                    beam.append((total, line + [(slot, i, cy)]))
                    if len(beam) == BEAM:
                        break
            longest = beam[0][1]
        return longest


def cut(crop, v, i, cy, width):
    """One view, lying on its side: TILE long, and as deep as its box is wide."""
    a, k = -math.radians(v["angle"][i]), v["size"][i] * SCALE / TILE
    c, s, n = math.cos(a), math.sin(a), crop.width / 2
    x, y = v["cx"][i] * SCALE - TILE / 2 * k, cy * SCALE - width / 2 * k
    return crop.transform((TILE, width), Image.AFFINE,
                          (c * k, s * k, c * x + s * y + n, -s * k, c * k, -s * x + c * y + n),
                          Image.BICUBIC)


def measure(image, box, way):
    """Where the line comes in and leaves, found again in the finished image."""
    t = trace(image.resize((TILE // SCALE, image.height // SCALE), Image.BOX), 0)
    lean = lambda a, b: math.degrees(math.atan2(b - a, ENDS))
    return ((box.x + way * t.y[0] * SCALE, lean(t.y[0], t.y[ENDS])),
            (box.x + way * t.y[-1] * SCALE, lean(t.y[-1 - ENDS], t.y[-1])))


def holds(a, b):
    """Whether a line leaving at `a` carries on at `b`: each is (x, direction)."""
    return abs(a[0] - b[0]) <= GAP * TILE and abs(a[1] - b[1]) <= TURN


def settle(search, line, crops, way, levels):
    """Draw a line's photos, nudging each to meet the last. Stops at the first that won't."""
    v, done = search.v, []
    for slot, i, cy in line:
        box = search.boxes[slot]
        image = cut(crops(v["photo"][i]), v, i, cy, box.w)
        ends = measure(image, box, way)
        if done:
            at, low, high = search.slack(slot)
            k = int(np.flatnonzero(at == i)[0])
            for _ in range(2):
                off = way * (done[-1].ends[1][0] - ends[0][0]) * v["size"][i] / TILE
                to = float(np.clip(cy - off, low[k], high[k]))
                if abs(off) < 0.3 or abs(off) > 0.06 * v["size"][i] or to == cy:
                    break
                cy, image = to, cut(crops(v["photo"][i]), v, i, to, box.w)
                ends = measure(image, box, way)
            if not holds(done[-1].ends[1], ends[0]):
                return done, i
        if not levels[0][box.row] - 3 <= brightness(image) <= levels[1][box.row] + 3:
            return done, i
        done.append(Placed(slot, i, cy, image, ends))
    return done, None


def follow(search, crops, levels, way, start, beat):
    """The longest line from one row whose joins hold when measured, if over `beat` photos."""
    v, best, banned = search.v, [], set()
    for _ in range(TRIES):
        line = search.best(way, start, banned)
        if len(line) <= max(beat, len(best)):
            break
        done, broken = settle(search, line, crops, way, levels)
        if len(done) > len(best):
            best = done
        if broken is None:
            break
        alike = ((v["photo"] == v["photo"][broken]) & (v["angle"] == v["angle"][broken])
                 & (np.abs(v["cx"] - v["cx"][broken]) <= SHIFT))
        banned |= set(np.flatnonzero(alike).tolist())
    return best


class Crops:
    """Cropped photos, loaded when first needed."""

    def __init__(self, paths):
        self.paths, self.kept = paths, {}

    def __call__(self, k):
        if k not in self.kept:
            self.kept[k] = load(self.paths[k])
        return self.kept[k]


def _set_up(search, paths, levels):
    global _worker
    _worker = search, Crops(paths), levels


def _follow(job):
    way, start, beat, taken, free, lane = job
    search, crops, levels = _worker
    search.taken, search.free, search.lane = taken, free, lane
    return follow(search, crops, levels, way, start, beat), way


def find_line(search, pool, workers, tried=lambda done, jobs: None):
    """The longest line, followed from every row and in both directions."""
    best, best_way = [], CW
    jobs = [(way, start) for start in range(search.rows) for way in (CW, CCW)]
    everything = len(jobs)
    while jobs:  # a few at a time, so that hopeless ones can be skipped
        now, jobs = jobs[:workers], jobs[workers:]
        now = [(w, s, len(best), search.taken, search.free, search.lane) for w, s in now
               if search.rows - s > len(best)]
        for line, way in pool.map(_follow, now):
            if len(line) > len(best):
                best, best_way = line, way
        tried(everything - len(jobs), everything)
    return best, best_way


def by_chance(search, trials=1000):
    """Longest lines when photos of the right brightness are placed at random."""
    v, rng, out = search.v, random.Random(1), []
    clearest = {}
    for i in np.argsort(v["clear"]):
        clearest[v["photo"][i]] = int(i)
    views = np.array(sorted(clearest.values()))
    rows = [views[np.isin(views, at)] for at in search.fits]
    for _ in range(trials):
        run = longest = 1
        x = turn = None
        for r in range(search.rows):
            if not len(rows[r]):
                x = None
                continue
            i = int(rng.choice(rows[r]))
            slot = rng.choice(search.at[r]) if x is None else search.under(r, x)
            if slot is None:
                x = None
                continue
            k, mid = TILE / v["size"][i], (v["start"][i] + v["end"][i]) / 2
            come = search.boxes[slot].x - (v["start"][i] - mid) * k
            run = run + 1 if x is not None and holds((x, turn), (come, v["turn_in"][i])) else 1
            longest = max(longest, run)
            x, turn = search.boxes[slot].x - (v["end"][i] - mid) * k, v["turn_out"][i]
        out.append(longest)
    return out


def upright(p, way):
    """A line's photo the right way up."""
    return p.image.transpose(Image.ROTATE_270 if way == CW else Image.ROTATE_90)


def course(image, box, way):
    """The line through one photo, as points measured from the middle of the circle's top."""
    t = trace(image.resize((TILE // SCALE, image.height // SCALE), Image.BOX), 0)
    down = np.arange(len(t.y)) * SCALE
    down = down if way == CW else TILE - down
    return [(box.x + way * y * SCALE, box.row * TILE + d) for y, d in zip(t.y, down)]


def guide(art, side, courses):
    """A smaller copy of the finished picture with the lines drawn on it."""
    k, pad = 2400 / art.width, (art.width - side) // 2
    out = art.resize((2400, 2400), Image.BOX).convert("RGB")
    pen = ImageDraw.Draw(out)
    for points in courses:
        pen.line([((pad + side / 2 + x) * k, (pad + y) * k) for x, y in points], fill=RED, width=2)
    return out


def sketch(base, side):
    """A small copy of the circle, from `base`: [(photo, (x, y, width, height))]."""
    k = PREVIEW / side
    out = Image.new("L", (PREVIEW, PREVIEW), 255)
    for im, (x, y, w, h) in base:
        a, b, c, d = (round(q * k) for q in (x, y, x + w, y + h))
        out.paste(im.resize((c - a, d - b), Image.BOX), (a, b))
    disc = Image.new("L", out.size, 0)
    ImageDraw.Draw(disc).ellipse((0, 0, PREVIEW - 1, PREVIEW - 1), fill=255)
    return Image.composite(out, Image.new("L", out.size, 255), disc).convert("RGB")


def add_line(picture, line, way, boxes, side):
    """Put a line's photos on a sketch and draw over it where it runs."""
    k, pen = PREVIEW / side, ImageDraw.Draw(picture)
    for p in line:
        box = boxes[p.slot]
        a, c = (round((side / 2 + box.x + s * box.w / 2) * k) for s in (-1, 1))
        b, d = round(box.row * TILE * k), round((box.row + 1) * TILE * k)
        picture.paste(upright(p, way).resize((c - a, d - b), Image.BOX), (a, b))
    for p in line:
        pen.line([((side / 2 + x) * k, y * k) for x, y in course(p.image, boxes[p.slot], way)], fill=RED, width=3)


def lanes(count, side):
    """[(middle, how far to either side)] for each line, from the middle of the circle out."""
    if count == 1:
        return [None]
    wide = 0.94 * side / count  # the outermost ones would hardly fit otherwise
    middles = [(n - (count - 1) / 2) * wide for n in range(count)]
    return [(x, LANE * wide) for x in sorted(middles, key=abs)]


def trim(rest, on_line, size, level, roll):
    """Drop photos until `size` are left with those on lines, and no roll has too many.

    `on_line` is {photo: brightness as shown}; `rest` are the others.
    """
    rest = list(rest)
    many = Counter(map(roll, [*rest, *on_line]))
    extra = len(rest) + len(on_line) - size

    def drop(options, near):
        out = min(options, key=lambda i: abs(level[i] - near))
        rest.remove(out)
        many[roll(out)] -= 1

    for i, near in on_line.items():
        while extra > 0 and many[roll(i)] > PER_ROLL and (own := [q for q in rest if roll(q) == roll(i)]):
            drop(own, near)
            extra -= 1
    new = [near for i, near in on_line.items() if i not in level] or [128]
    for n in range(extra):  # the photo nearest in brightness to one that came in
        drop(rest, new[n % len(new)])
    return rest


def contrast(images, rows):
    """How much contrast each photo has next to others in its row: 0 is usual, 1 is strong."""
    a = np.log([np.asarray(im.resize((60, 60), Image.BOX)).std() + 2 for im in images])
    for r in set(rows):
        at = np.array(rows) == r
        a[at] = (a[at] - a[at].mean()) / (a[at].std() + 1e-6)
    return a.clip(-2, 2)


STAGES = ["Find lines in photos", "Join them up", "Match edges", "Draw"]
FILES = ("vertical.png", "vertical.tif", "vertical.json", "vertical.csv", "vertical-guide.png", "tiles")


def origin(project, count, spares):
    """Tells which circle and settings a picture with lines was drawn from."""
    layout = read_layout(project)
    said = json.dumps([layout["frames"], layout["edge"], layout["tile"], layout["dpi"], count, spares])
    return hashlib.sha256(said.encode()).hexdigest()[:16]


def drawn(project, count, spares):
    """Whether the lines are there already, for the circle as it is now."""
    path = project.out / "vertical.json"
    return (path.exists() and (project.out / "vertical.png").exists()
            and json.loads(path.read_text()).get("of") == origin(project, count, spares))


def put_away(project):
    """Move an earlier picture with lines to out/lines-1, -2 and so on, as photos may have been
    checked or replaced in it by hand."""
    there = [project.out / name for name in FILES if (project.out / name).exists()]
    if not there:
        return None
    n = 1
    while (folder := project.out / f"lines-{n}").exists():
        n += 1
    folder.mkdir()
    for path in there:
        path.rename(folder / path.name)
    return folder


def experiment(project, count=4, down=1.0, say=print, spares=True):
    """Put `count` lines into the circle in this folder: out/vertical.png. circle.png stays.

    `down` is how much seams between rows count, next to those side by side. `spares` lets
    lines use photos that aren't in the circle.
    """
    progress = Progress(project.out / "progress.html", f"{count} lines down the circle", say,
                        STAGES)
    try:
        found = draw_lines(project, count, down, say, progress, spares)
    except BaseException as e:
        progress.end("Stopped" + (f": {e}." if str(e) else "."))
        raise
    progress.end("Done.")
    return found


def draw_lines(project, count, down, say, progress, spares=True):
    """See `experiment`. Returns (photos in each line, photos in a row by chance)."""
    layout = read_layout(project)
    base, edge = layout["frames"], layout["edge"]
    dpi = layout["dpi"] * TILE / layout["tile"]  # photos are TILE high here, so this keeps the size
    of = origin(project, count, spares)
    edge = edge if edge in ROUND else "smooth"
    if not base:
        raise ValueError("needs a circle to start from: copy its circle.json here")
    side, places = slots(len(base), TILE, edge)
    rows = [r for r, n in enumerate(disc_rows(len(base), edge)) for _ in range(n)]
    boxes = [Box(r, x + w / 2 - side / 2, w) for r, (x, _, w, _) in zip(rows, places)]

    originals = {p.stem: p for p in project.images()}
    kept = {}
    level = {i: brightness(kept.setdefault(i, load(originals[i]))) for i in base}
    by_row = [[level[i] for i, r in zip(base, rows) if r == q] for q in range(rows[-1] + 1)]
    levels = [min(b) - LEVEL for b in by_row], [max(b) + LEVEL for b in by_row]

    others = sorted(project.candidates.glob("*.jpg")) if spares and project.candidates.is_dir() else []
    pool = read_pool(project.pool)
    rolls = {f.entity_id: f.roll for f in read_frames(project.manifest)}
    if pool:  # the same rules as for any photo that is added
        rolls = {i: m.frame.roll for i, m in pool.items()} | rolls
        good = {m.frame.entity_id for m in usable(project) if not is_plain(m)}
        others = [p for p in others if p.stem in good]
    picture = sketch([(kept[i], place) for i, place in zip(base, places)], side)
    progress.picture(picture)
    seen = lambda n: progress.show("Find lines in photos", n, len(originals) + len(others), "photos looked at")
    seen(0)
    names, v = find_views([*originals.values(), *others], seen)
    numbers = {r: n for n, r in enumerate(dict.fromkeys(rolls.get(p.stem, p.stem) for p in names))}
    v["roll"] = np.array([numbers[rolls.get(p.stem, p.stem)] for p in names])[v["photo"].astype(int)]
    say(f"{len(names)} photos with a line, {len(v['photo'])} ways to show them")

    near = nearby(places, TILE)
    search = Search(v, boxes, levels, side / 2, near)
    chance = by_chance(search)
    lines, workers = [], max(1, (os.cpu_count() or 2) // 2)
    with ProcessPoolExecutor(workers, initializer=_set_up, initargs=(search, names, levels)) as pool:
        for n, lane in enumerate(lanes(count, side)):
            search.lane = lane
            progress.show("Join them up", n, count, "lines found", "The first ones take longest")
            line, way = find_line(search, pool, workers, lambda done, jobs: progress.hint(
                f"Line {n + 1}: tried {done} of {jobs} places to start"))
            if len(line) < 3:
                say(f"Line {n + 1}: nothing found in its lane")
                continue
            lines.append((line, way))
            add_line(picture, line, way, boxes, side)
            progress.picture(picture)
            search.taken |= {p.slot: int(v["roll"][p.view]) for p in line}
            search.free &= ~np.isin(v["photo"], [v["photo"][p.view] for p in line])
            across = sorted(boxes[p.slot].row + 1 for p in line)
            say(f"Line {n + 1}: {len(line)} photos, rows {across[0]} to {across[-1]} of {search.rows}, "
                f"brightness {max(brightness(p.image) for p in line):.0f} to "
                f"{min(brightness(p.image) for p in line):.0f}")
    say(f"By chance: {np.mean(chance):.1f} photos on average, at most {max(chance)} "
        f"in {len(chance)} tries")

    progress.show("Match edges", 0, 1, "arrangements chosen", f"The best of {SEATINGS} is used")
    if old := put_away(project):
        say(f"Moved the earlier picture with lines to {old}")
    art = finish(project, base, rows, boxes, level, lines, names, v, kept, side, edge, down, say,
                 rolls, near, dpi, lambda: progress.show("Draw", 0, 1, "pictures drawn"))
    pad = (art.width - side) // 2
    done = art.crop((pad, pad, pad + side, pad + side)).resize((PREVIEW,) * 2, Image.BOX).convert("RGB")
    progress.picture(done)
    lengths = [check(art, side, boxes, line, way) for line, way in lines]
    where = json.loads((project.out / "vertical.json").read_text())
    (project.out / "vertical.json").write_text(
        json.dumps({**where, "of": of, "chance": max(chance)}, indent=1) + "\n")
    say(f"Measured in the finished picture: lines of {', '.join(map(str, lengths)) or 'none'}")
    return lengths, chance


def check(art, side, boxes, line, way):
    """How many photos a line crosses unbroken, measured in the finished picture."""
    pad, found = (art.width - side) // 2, []
    for p in line:
        box = boxes[p.slot]
        x, y = pad + round(side / 2 + box.x - box.w / 2), pad + box.row * TILE
        part = art.crop((x, y, x + box.w, y + TILE))
        found.append(measure(part.transpose(Image.ROTATE_90 if way == CW else Image.ROTATE_270), box, way))
    longest = run = 1 if found else 0
    for a, b in zip(found, found[1:]):
        run = run + 1 if holds(a[1], b[0]) else 1
        longest = max(longest, run)
    return longest


def finish(project, base, rows, boxes, level, lines, names, v, kept, side, edge, down, say,
           rolls, near, dpi, draws):
    """Fill the other slots, each row keeping its brightness, then draw everything."""
    folder = project.out / "tiles"
    folder.mkdir(parents=True, exist_ok=True)
    on_line = {p.slot: (p, way, n) for n, (line, way) in enumerate(lines) for p in line}
    used = {names[v["photo"][p.view]].stem for p, _, _ in on_line.values()}
    rest = sorted((i for i in base if i not in used), key=lambda i: -level[i])
    roll = lambda i: rolls.get(i, i)
    shown = {names[v["photo"][p.view]].stem: brightness(p.image) for p, _, _ in on_line.values()}
    rest = trim(rest, shown, len(base), level, roll)
    names_by_id = {p.stem: p for p in names}
    standing = {k: upright(p, way) for k, (p, way, _) in on_line.items()}
    photos_in = [*rest, *used]
    number = {i: n for n, i in enumerate(photos_in)}
    alike = likeness([signature(kept[i] if i in kept else kept.setdefault(i, load(names_by_id[i])))
                      for i in photos_in], [roll(i) for i in photos_in]) * APART
    row_of = {names[v["photo"][p.view]].stem: rows[k] for k, (p, _, _) in on_line.items()}
    row_of |= dict(zip(rest, (r for k, r in enumerate(rows) if k not in on_line)))
    strong = contrast([kept[i] for i in photos_in], [row_of[i] for i in photos_in])
    alike += np.outer(strong, strong) * CLUMP
    choices, seated, start = [None] * len(base), [None] * len(base), 0
    for r in range(rows[-1] + 1):
        empty = [k for k, q in enumerate(rows) if q == r and k not in on_line]
        photos = rest[start : start + len(empty)]
        start += len(empty)
        sides = {}
        for k in empty:  # boxes in a row differ by a pixel at most
            w = boxes[k].w
            if w not in sides:
                sides[w] = [edges(kept[i].rotate(90 * q), w) for i in photos for q in range(4)]
            choices[k], seated[k] = sides[w], photos
    for k, image in standing.items():
        choices[k] = [edges(image, boxes[k].w)]
    who = [[number[names[v["photo"][on_line[k][0].view]].stem]] if k in on_line
           else [number[i] for i in seated[k]] for k in range(len(base))]
    order = softest(rows, set(on_line), steps_at_seams(boxes, choices, set(on_line), down, True),
                    (who, [array("f", row.astype(np.float32).tobytes()) for row in alike], near))
    now = [who[k][c // 4] for k, c in enumerate(order)]
    close = [(k, m) for k, m, *_ in touching(boxes) if roll(photos_in[now[k]]) == roll(photos_in[now[m]])]
    many = Counter(roll(photos_in[n]) for n in now)
    say(f"{len(set(now))} photos, {len(used - set(base))} of them new; at most {max(many.values())} "
        f"from one roll, {len(close)} touching pairs from the same roll")
    draws()
    paths = [None] * len(base)
    for k, choice in enumerate(order):
        if k not in on_line:
            i = seated[k][choice // 4]
            paths[k] = folder / f"{i}.png"
            kept[i].rotate(90 * (choice % 4)).save(paths[k])
    table = []
    for k, (p, way, n) in sorted(on_line.items(), key=lambda t: (t[1][2], t[0])):
        name = names[v["photo"][p.view]].stem
        paths[k] = folder / f"{name}.png"
        standing[k].save(paths[k])
        table.append([n + 1, rows[k] + 1, name, round(TILE / SCALE / v["size"][p.view], 2),
                      round(brightness(p.image), 1), round(p.ends[0][0]), round(p.ends[1][0])])
    art = draw(paths, TILE, edge=edge)
    soft = sharpness(art, side, boxes, on_line)
    say(f"Step in tone side by side: {soft[True, True]:.0f} levels beside the lines, "
        f"{soft[True, False]:.0f} elsewhere; between rows: {soft[False, True]:.0f} and {soft[False, False]:.0f}")
    art.save(project.out / "vertical.png", dpi=(dpi, dpi))
    with open(project.out / "vertical.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["line", "row", "entity_id", "zoom", "brightness", "x_in", "x_out"])
        out.writerows(table)

    where = {"tile": TILE, "edge": edge, "dpi": dpi, "frames": [p.stem for p in paths],
             "lines": {row[2]: row[0] for row in table},
             "ways": [way for _, way in lines]}
    (project.out / "vertical.json").write_text(json.dumps(where, indent=1) + "\n")

    # The same picture with the lines drawn on it, to see where they go.
    guide(art, side, [course(p.image, boxes[p.slot], way) for line, way in lines for p in line]
          ).save(project.out / "vertical-guide.png")
    return art
