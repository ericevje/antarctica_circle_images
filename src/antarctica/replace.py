"""Finds a replacement for a frame, and swaps it in.

A good replacement keeps the gradient: it matches the brightness of the photo it
replaces. Among those, the most interesting come first (see interest.py), and film
rolls the circle doesn't already use are preferred, since neighbors on a roll overlap.
"""

import random
import shutil
from collections import Counter
from urllib.error import HTTPError

from . import earthexplorer as ee
from .apart import touching
from .build import crops, interest, looks, read_layout, write_layout
from .checks import detail, problem
from .circle import slots
from .crop import brightness, crop_frame, load_grey, texture
from .interest import look as look_at, rate
from .pool import Measured, is_plain, read_pool, write_pool
from .project import read_frames, write_frames
from .select import PER_ROLL

NO_ANSWER = "The USGS archive did not answer"


def measure(project, frame, photo=None):
    """Download a frame into data/candidates (once), crop it and look at it.

    `photo` is where it is, if it is already in the circle.
    """
    if photo:
        return examine(frame, crop_frame(load_grey(photo)))
    project.candidates.mkdir(parents=True, exist_ok=True)
    photo = project.candidates / f"{frame.entity_id}.jpg"
    if not photo.exists():
        photo.write_bytes(ee.download(frame))
        ee.rest()
    crop = crop_frame(load_grey(photo))
    crop.save(photo.with_suffix(".png"))
    return examine(frame, crop)


def examine(frame, crop):
    return Measured(frame, brightness(crop), texture(crop), problem(crop), look_at(crop), detail(crop))


def score(m, reference):
    """Interest from 0 to 1; a guess from texture if only a thumbnail was measured."""
    return rate(m.brightness, m.look, reference) if m.look else min(m.texture / 30, 1)


def cost(level, m, rolls, worth):
    """How poor a match `m` is for a photo of brightness `level`. Lower is better.

    `worth` is its interest score. In brightness levels: a dull photo is as bad as being 15 levels off.
    """
    return (abs(m.brightness - level) + 15 * (1 - worth)
            + 3 * min(rolls[m.frame.roll], 3))


def find(project, ids, options=4, tolerance=10, pages=8, per_page=12,
         say=lambda text: None, stop=lambda: False, rng=None):
    """Look for replacements. Returns {id: [Measured, best first]}.

    Tries frames in pool.csv first, then random pages of the archive. No photo is
    offered for two frames at once.
    """
    current = crops(project, read_layout(project)["inset"])
    missing = [i for i in ids if i not in current]
    if missing:
        raise ValueError(f"not in the circle: {', '.join(missing)}")
    frames = read_frames(project.manifest)
    skip = {f.entity_id for f in frames + read_frames(project.rejects)} | set(current)
    rolls = Counter(f.roll for f in frames)
    targets = {i: current[i][0] for i in ids}
    reference = looks(current)
    found = {i: [] for i in ids}
    offered = set()
    pool = read_pool(project.pool)
    worth = {}  # scoring takes a while, so score each frame once

    def fit(i, m):
        key = m.frame.entity_id, m.look
        if key not in worth:
            worth[key] = score(m, reference)
        return cost(targets[i], m, rolls, worth[key])

    def short():
        return [i for i in ids if len(found[i]) < options]

    def offer(m):
        """Give a measured frame to whichever short target it suits best."""
        if m.problem or is_plain(m) or m.frame.entity_id in offered:
            return
        close = [i for i in short() if abs(m.brightness - targets[i]) <= tolerance]
        if close:
            best = min(close, key=lambda i: (len(found[i]) > 0, fit(i, m)))
            found[best].append(m)
            offered.add(m.frame.entity_id)

    silent = 0  # downloads in a row that got no answer

    def look(frame):
        nonlocal silent
        try:
            pool[frame.entity_id] = m = measure(project, frame)
            silent = 0
            return m
        except (OSError, ValueError) as e:
            say(f"Skipped {frame.entity_id}: {e}")
            silent += isinstance(e, OSError) and not isinstance(e, HTTPError)
            if silent >= 3:
                raise ConnectionError("three downloads in a row failed") from e

    tried = set(skip)
    try:
        # 1. Frames measured before. Take turns, so every target gets its best match.
        progress = True
        while progress and short() and not stop():
            progress = False
            for i in short():
                near = [m for key, m in pool.items() if key not in tried and not m.problem and not is_plain(m)
                        and abs(m.brightness - targets[i]) <= tolerance]
                if near and not stop():
                    best = min(near, key=lambda m: fit(i, m))
                    tried.add(best.frame.entity_id)
                    say(f"Checking {best.frame.entity_id}")
                    if m := look(best.frame):
                        offer(m)
                    progress = True

        # 2. New frames from the archive.
        for n in range(pages):
            if not short() or stop():
                break
            say(f"Searching the archive, page {n + 1} of up to {pages} "
                f"({len(short())} still need options)")
            for frame in ee.random_frames(1, per_page, tried, rng or random.Random()):
                if not short() or stop():
                    break
                tried.add(frame.entity_id)
                if m := look(frame):
                    offer(m)
            write_pool(project.pool, pool)
    except OSError as e:  # keep what was found so far
        say(f"{NO_ANSWER} ({e}).")
    finally:
        write_pool(project.pool, pool)

    for i in ids:
        found[i].sort(key=lambda m: fit(i, m))
    return found


def swap(project, pairs, reject=True):
    """Swap frames in place: pairs is {old ID: new Frame}. Nothing else moves.

    With reject, the old frames are never offered again. Without it (for undo)
    they go back to being candidates.
    """
    frames = {f.entity_id: f for f in read_frames(project.manifest)}
    rejects = {f.entity_id: f for f in read_frames(project.rejects)}
    layout = read_layout(project)
    files = {p.stem: p for p in project.images()}
    new_ids = [f.entity_id for f in pairs.values()]
    if len(set(new_ids)) != len(new_ids):
        raise ValueError("the same photo was chosen twice")

    photos = {}
    for old, new in pairs.items():  # check everything before moving anything
        if old not in frames or old not in files:
            raise ValueError(f"{old} is not in the circle")
        if new.entity_id in frames:
            raise ValueError(f"{new.entity_id} is already in the circle")
        places = [p for d in (project.candidates, project.rejected) if d.is_dir()
                  for p in d.glob(f"{new.entity_id}.*") if p.suffix != ".png"]
        if not places:
            measure(project, new)
            places = [project.candidates / f"{new.entity_id}.jpg"]
        photos[old] = places[0]

    away = project.rejected if reject else project.candidates
    away.mkdir(parents=True, exist_ok=True)
    for old, new in pairs.items():
        shutil.move(files[old], away / files[old].name)
        shutil.move(photos[old], project.originals / photos[old].name)
        frame = frames.pop(old)
        frames[new.entity_id] = new
        rejects.pop(new.entity_id, None)
        if reject:
            rejects[old] = frame
        layout["frames"] = [new.entity_id if i == old else i for i in layout["frames"]]
    write_frames(project.manifest, frames.values())
    write_frames(project.rejects, rejects.values())
    write_layout(project, layout)


def replace_all(project, ids, say=print, **search):
    """Swap `ids` for photos of about the same brightness, getting new ones if need be.

    Nothing else in the circle moves. `search` is for gather.stock. Returns the IDs that
    nothing close enough was found for; they are never offered again, but stay for now.
    """
    from .gather import CLOSE, spares, stock  # it uses this module too

    current, layout = crops(project, read_layout(project)["inset"]), read_layout(project)
    frames, order = {f.entity_id: f for f in read_frames(project.manifest)}, layout["frames"]
    write_frames(project.rejects, {f.entity_id: f for f in read_frames(project.rejects)
                                   + [frames[i] for i in ids]}.values())
    slot, beside = {i: k for k, i in enumerate(order)}, {i: set() for i in ids}
    for a, b in touching(slots(len(order), layout["tile"], layout["edge"])[1], layout["tile"]):
        for i, other in ((order[a], order[b]), (order[b], order[a])):
            if i in beside:
                beside[i].add(other)
    staying = [i for i in order if i not in beside]
    near_rolls = {i: {frames[q].roll for q in beside[i] if q not in beside} for i in ids}
    stock(project, {i: current[i][0] for i in ids}, staying, say=say, keep_off=near_rolls, **search)

    spare, reference = spares(project, set(staying)), looks(current)
    rolls, pairs = Counter(frames[i].roll for i in staying), {}
    worth = {i: score(m, reference) for i, m in spare.items()}
    fits = {i: [m for m in spare.values() if abs(m.brightness - current[i][0]) <= CLOSE] for i in ids}
    for i in sorted(ids, key=lambda i: (len(fits[i]), slot[i])):  # least choice first
        used = {f.entity_id for f in pairs.values()}
        off = near_rolls[i] | {pairs[q].roll for q in beside[i] if q in pairs}
        left = [m for m in fits[i] if m.frame.entity_id not in used and m.frame.roll not in off
                and rolls[m.frame.roll] < PER_ROLL]
        if left:
            best = min(left, key=lambda m: cost(current[i][0], m, rolls, worth[m.frame.entity_id]))
            pairs[i] = best.frame
            rolls[best.frame.roll] += 1
            say(f"  {i} -> {best.frame.entity_id}, {abs(best.brightness - current[i][0]):.0f} levels off")
    if pairs:
        swap(project, pairs)
    return [i for i in ids if i not in pairs]


def known_frame(project, entity_id):
    """Look up a frame by ID in the pool or among the rejects."""
    for f in read_frames(project.rejects):
        if f.entity_id == entity_id:
            return f
    pool = read_pool(project.pool)
    if entity_id not in pool:
        raise ValueError(f"{entity_id} has not been looked at yet, so its address is unknown")
    return pool[entity_id].frame


def refine(project, count, margin=0.15, **search):
    """Find better photos for the `count` least interesting ones in the circle.

    Returns [(old ID, old score, Measured, new score)], only where the new photo
    scores higher by at least `margin`. Nothing is swapped.
    """
    current = crops(project, read_layout(project)["inset"])
    scores = interest(current)
    dull = sorted(scores, key=scores.get)[:count]
    reference = looks(current)
    better = []
    for old, options in find(project, dull, **search).items():
        for m in options:  # best first
            new = score(m, reference)
            if new >= scores[old] + margin:
                better.append((old, scores[old], m, new))
                break
    return better
