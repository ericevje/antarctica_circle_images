"""Joins photos side by side so that one long line runs across them. An experiment.

A piece is one way to show a photo: turned, zoomed in and shifted. Sliding a piece up or
down makes its line meet the one before it, and a beam search looks for long runs.
Sizes here are in halved pixels, as in lines.py; heights are shares of a tile.
"""

import csv
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .checks import problem
from .crop import crop_frame, load_grey
from .lines import SCALE, trace, traces, strength
from .project import is_photo

TILE = 540
ZOOMS = (1.0, 1.08, 1.16, 1.25)
SHIFT = 6  # step between sideways shifts
GAP = 10 / TILE  # how far apart two ends may be
TURN = 15  # how sharply the line may bend at a join, in degrees
TONE = 45  # how much each side of the line may change in brightness
CLEAR = 12  # weakest line worth using
EDGE = 0.35  # keep the line this close to the middle of the tile
ENDS = 14  # columns used to measure the direction of an end
BEAM, SAME = 400, 8  # partial runs kept, and how many may end with the same photo
TRIES = 25  # times to search again after a join turns out not to hold
PER_ROLL = 3  # neighbors on a roll look alike


@dataclass
class Pieces:
    """Every usable piece, as parallel arrays."""
    photo: np.ndarray
    angle: np.ndarray
    size: np.ndarray  # width of the window
    cx: np.ndarray
    low: np.ndarray  # how far up and down the window may slide
    high: np.ndarray
    start: np.ndarray  # height of the line at the left and right, before sliding
    end: np.ndarray
    turn_in: np.ndarray
    turn_out: np.ndarray
    light: np.ndarray  # tones on each side at the left (0) and right (1)
    dark: np.ndarray
    clear: np.ndarray

    def __getitem__(self, keep):
        return Pieces(*(v[keep] for v in vars(self).values()))


def load(path):
    c = crop_frame(load_grey(path))
    n = min(c.size) // 2 * 2
    return c.crop((0, 0, n, n))


def look(path):
    """Everything known about one photo's lines, or None if it has none or is unusable."""
    try:
        crop = load(path)
    except OSError:
        return None
    if problem(crop):
        return None
    rows = []
    for t in traces(crop):
        n, a = len(t.y), -math.radians(t.angle)
        for zoom in ZOOMS:
            w = TILE / SCALE / zoom
            room = n / 2 - w / 2 * (abs(math.cos(a)) + abs(math.sin(a)))
            if room < 0 and zoom > 1.0 or room < -4:
                continue
            room = max(room, 0)
            reach = room * (abs(math.cos(a)) + abs(math.sin(a)))
            for cx in np.arange(-(reach // SHIFT) * SHIFT, reach + 0.1, SHIFT):
                low, high = slide(cx, a, room)
                i, j = max(0, round(n / 2 + cx - w / 2)), min(n, round(n / 2 + cx + w / 2))
                y = t.y[i:j]
                low, high = max(low, y.max() - EDGE * w), min(high, y.min() + EDGE * w)
                clear = strength(t.step[i:j])
                if low > high or clear < CLEAR:
                    continue
                k = ENDS
                rows.append((t.angle, w, cx, low, high, y[0], y[-1],
                             math.degrees(math.atan2(y[k] - y[0], k)),
                             math.degrees(math.atan2(y[-1] - y[-1 - k], k)),
                             (t.light[i : i + k].mean(), t.light[j - k : j].mean()),
                             (t.dark[i : i + k].mean(), t.dark[j - k : j].mean()), clear))
    return rows or None


def slide(cx, a, room):
    """Lowest and highest center that keep a turned window inside the photo."""
    low, high = -math.inf, math.inf
    for along, across in ((math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))):
        if abs(across) < 1e-9:
            if abs(along * cx) > room + 1e-6:
                return 1, 0
            continue
        ends = sorted(((-room - along * cx) / across, (room - along * cx) / across))
        low, high = max(low, ends[0]), min(high, ends[1])
    return low, high


def find_pieces(paths, count, rolls=None):
    """The `count` photos with the clearest lines, and all their pieces."""
    paths = [p for p in paths if is_photo(p.stem)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        found = [(p, rows) for p, rows in zip(paths, pool.map(look, paths, chunksize=8)) if rows]
    found.sort(key=lambda f: -max(r[-1] for r in f[1]))
    kept, used = [], {}
    for p, rows in found:
        roll = (rolls or {}).get(p.stem, p.stem)
        if len(kept) < count and used.get(roll, 0) < PER_ROLL:
            used[roll] = used.get(roll, 0) + 1
            kept.append((p, rows))
    photo = np.concatenate([[k] * len(rows) for k, (_, rows) in enumerate(kept)])
    columns = [np.array(c) for c in zip(*(r for _, rows in kept for r in rows))]
    return [p for p, _ in kept], Pieces(photo, *columns)


def best_run(pieces, length):
    """The best run of up to `length` photos: [(piece, how far it slides)]."""
    p, n = pieces, len(pieces.photo)
    middle = np.clip((p.start + p.end) / 2, p.low, p.high)
    first = np.argsort(-p.clear)
    beam, seen = [], {}
    for i in first:
        if seen.get(p.photo[i], 0) < SAME:
            seen[p.photo[i]] = seen.get(p.photo[i], 0) + 1
            beam.append((0.0, [(int(i), float(middle[i]))]))
    longest = beam[0]
    for _ in range(length - 1):
        grown = []
        for cost, run in beam:
            i, cy = run[-1]
            height = (p.end[i] - cy) / p.size[i]
            want = p.start - height * p.size
            slid = np.clip(want, p.low, p.high)
            gap = np.abs(want - slid) / p.size
            turn = np.abs(p.turn_in - p.turn_out[i])
            tone = np.maximum(np.abs(p.light[:, 0] - p.light[i, 1]), np.abs(p.dark[:, 0] - p.dark[i, 1]))
            ok = (gap <= GAP) & (turn <= TURN) & (tone <= TONE)
            ok &= ~np.isin(p.photo, [p.photo[j] for j, _ in run])
            at = np.flatnonzero(ok)
            total = (cost + gap[at] / GAP + turn[at] / TURN + 1.5 * tone[at] / TONE
                     + 0.5 * (TILE / SCALE / p.size[at] - 1) / 0.25 - 0.01 * p.clear[at])
            for k in np.argsort(total)[:40]:
                grown.append((float(total[k]), run, int(at[k]), float(slid[at[k]])))
        if not grown:
            break
        grown.sort(key=lambda g: g[0])
        beam, seen = [], {}
        for total, run, i, cy in grown:
            if seen.get(p.photo[i], 0) < SAME:
                seen[p.photo[i]] = seen.get(p.photo[i], 0) + 1
                beam.append((total, run + [(i, cy)]))
                if len(beam) == BEAM:
                    break
        longest = beam[0]
    return longest[1]


def tile(crop, angle, size, cx, cy):
    """Cut one piece out of the photo, resampling only once."""
    a, k = -math.radians(angle), size * SCALE / TILE
    c, s, half = math.cos(a), math.sin(a), TILE / 2
    x, y = cx * SCALE - half * k, cy * SCALE - half * k
    n = crop.width / 2
    return crop.transform((TILE, TILE), Image.AFFINE,
                          (c * k, s * k, c * x + s * y + n, -s * k, c * k, -s * x + c * y + n),
                          Image.BICUBIC)


def ends(im):
    """Find the line again in a finished tile: ((height, direction) at the left, at the right)."""
    t = trace(im.resize((TILE // SCALE,) * 2, Image.BOX), 0)
    y, k = t.y / len(t.y), ENDS
    way = lambda a, b: math.degrees(math.atan2(b - a, k / len(y)))
    return (y[0], way(y[0], y[k])), (y[-1], way(y[-1 - k], y[-1]))


def joins(tiles):
    """[(gap in pixels, bend in degrees)] at each seam, measured from the tiles alone."""
    return [(abs(a[1][0] - b[0][0]) * TILE, abs(a[1][1] - b[0][1])) for a, b in zip(tiles, tiles[1:])]


def settle(pieces, run, cut):
    """Nudge each photo until its line, as measured in the finished tile, meets the last.

    Returns (the part of the run that holds, the piece that broke it or None).
    """
    done = []
    for i, cy in run:
        t = cut(i, cy)
        e = ends(t)
        if done:
            for _ in range(2):
                off = done[-1][3][1][0] - e[0][0]
                to = float(np.clip(cy - off * pieces.size[i], pieces.low[i], pieces.high[i]))
                if abs(off) * TILE < 1 or abs(off) > 0.06 or to == cy:
                    break
                cy, t = to, cut(i, to)
                e = ends(t)
            if longest(joins([done[-1][3], e])) < 2:
                return done, i
        done.append((i, cy, t, e))
    return done, None


def solid_run(pieces, usable, length, cut):
    """The longest run found whose joins all hold when measured."""
    best, left = [], usable
    for _ in range(TRIES):
        if not len(left):
            break
        run = [(int(left[i]), cy) for i, cy in best_run(pieces[left], length)]
        done, broken = settle(pieces, run, cut)
        if len(done) > len(best):
            best = done
        if broken is None and len(run) <= len(best):
            break
        # Drop this view and those like it, where the line isn't the photo's main one.
        alike = ((pieces.photo[left] == pieces.photo[broken]) & (pieces.angle[left] == pieces.angle[broken])
                 & (np.abs(pieces.cx[left] - pieces.cx[broken]) <= SHIFT))
        left = left[~alike]
    return best


def longest(seams):
    """How many photos the longest unbroken line crosses."""
    best = run = 1
    for gap, bend in seams:
        run = run + 1 if gap <= GAP * TILE and bend <= TURN else 1
        best = max(best, run)
    return best


def experiment(project, photos=60, rows=3, length=10, rolls=None, trials=1000, say=print):
    """Draw rows of joined photos to out/lines.png, and compare them with chance."""
    names, pieces = find_pieces(project.images(), photos, rolls)
    say(f"{len(names)} photos with a clear line, {len(pieces.photo)} ways to show them")
    crops = [load(p) for p in names]
    cut = lambda i, cy: tile(crops[pieces.photo[i]], pieces.angle[i], pieces.size[i], pieces.cx[i], cy)

    # Chance: each photo shown with its clearest line, in random order.
    plain = []
    for k in range(len(names)):
        i = int(np.flatnonzero(pieces.photo == k)[np.argmax(pieces.clear[pieces.photo == k])])
        plain.append(ends(cut(i, np.clip((pieces.start[i] + pieces.end[i]) / 2, pieces.low[i], pieces.high[i]))))
    rng = random.Random(1)
    chance = []
    for _ in range(trials):
        order = rng.sample(range(len(plain)), min(len(plain), rows * length))
        chance.append(max(longest(joins([plain[k] for k in order[r * length : (r + 1) * length]]))
                          for r in range(rows)))

    sheet = Image.new("L", (length * TILE, rows * TILE), 255)
    left, table, scores = np.arange(len(pieces.photo)), [], []
    for r in range(rows):
        run = []
        while len(run) < length and len(left):
            part = solid_run(pieces, left, length - len(run), cut)
            run += part
            left = left[~np.isin(pieces.photo[left], [pieces.photo[p[0]] for p in part])]
        seams = joins([ends(p[2]) for p in run])
        scores.append(longest(seams))
        for c, (i, _, t, _) in enumerate(run):
            sheet.paste(t, (c * TILE, r * TILE))
            gap, bend = seams[c - 1] if c else ("", "")
            table.append([r + 1, c + 1, names[pieces.photo[i]].stem, pieces.angle[i],
                          round(TILE / SCALE / pieces.size[i], 2), round(float(np.asarray(t).mean()), 1),
                          gap and round(gap, 1), bend and round(bend, 1)])
        good = sum(g <= GAP * TILE and b <= TURN for g, b in seams)
        say(f"Row {r + 1}: a line across {scores[-1]} of {len(run)} photos; {good} of {len(seams)} joins hold")
    project.out.mkdir(parents=True, exist_ok=True)
    sheet.save(project.out / "lines.png")
    with open(project.out / "lines.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["row", "place", "entity_id", "angle", "zoom", "brightness", "gap_px", "bend_deg"])
        out.writerows(table)
    say(f"By chance: {np.mean(chance):.1f} photos on average, at most {max(chance)} in {trials} tries")
    return scores, chance
