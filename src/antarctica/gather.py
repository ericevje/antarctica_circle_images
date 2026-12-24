"""Searches the archive for photos and chooses which go in the circle."""

import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from . import earthexplorer as ee
from .build import crops, looks, read_layout
from .checks import problem
from .crop import crop_frame, load_grey
from .pool import read_pool, write_pool
from .project import read_frames, write_frames
from .replace import measure, score
from .select import PER_ROLL, pick_even


def taken(project):
    """IDs that can't be chosen: in the circle already, or rejected."""
    return {f.entity_id for f in read_frames(project.manifest) + read_frames(project.rejects)}


def spoiled(pool):
    """Rolls where the film edge shows on several frames: the rest can't be trusted."""
    seen, bad = Counter(), Counter()
    for m in pool.values():
        seen[m.frame.roll] += 1
        bad[m.frame.roll] += m.problem == "border"
    return {r for r, n in bad.items() if n >= 2 and n >= seen[r] / 4}


def search(project, pages, per_page, say=print, find=None):
    """Measure photos from random pages, and remember them in pool.csv.

    Rolls that have plenty of photos already, or show their film edge, are passed over.
    `find` picks the photos; see scans.photo_search.
    """
    pool = read_pool(project.pool)
    plenty = Counter(m.frame.roll for m in pool.values() if not m.problem)
    avoid = spoiled(pool)
    for frame in (find or ee.random_frames)(pages, per_page, taken(project) | set(pool)):
        if plenty[frame.roll] >= 2 * PER_ROLL or frame.roll in avoid:
            continue
        plenty[frame.roll] += 1
        try:
            m = pool[frame.entity_id] = measure(project, frame)
        except (OSError, ValueError) as e:
            say(f"  skipped {frame.entity_id}: {e}")
            continue
        say(f"  {frame.entity_id}  brightness {m.brightness:.0f}"
            + (f"  looks like a {m.problem}, left out" if m.problem else ""))
        write_pool(project.pool, pool)


def usable(project, darkest=0, brightest=255):
    """Measured photos that could be added."""
    skip, pool = taken(project), read_pool(project.pool)
    avoid = spoiled(pool)
    return [m for i, m in pool.items() if i not in skip and not m.problem
            and m.frame.roll not in avoid and darkest <= m.brightness <= brightest]


def on_offer(project):
    """How many photos could really be added, with no roll going over PER_ROLL."""
    inside = Counter(f.roll for f in read_frames(project.manifest))
    ready = Counter(m.frame.roll for m in usable(project))
    return sum(min(n, max(0, PER_ROLL - inside[r])) for r, n in ready.items())


def _problem(path):
    try:
        return problem(crop_frame(load_grey(path)))
    except OSError:
        return "unreadable"


def weed(project, say=print):
    """Take out photos the checks object to, and any beyond PER_ROLL from one roll.

    Checks get better, so photos chosen before are looked at again. Files are moved, not
    deleted. Returns how many were taken out.
    """
    frames, pool = read_frames(project.manifest), read_pool(project.pool)
    files = {p.stem: p for p in project.images()}
    old = [p for p in project.candidates.glob("*.jpg")] if project.candidates.is_dir() else []
    paths = [*files.values(), *(p for p in old if p.stem in pool and not pool[p.stem].problem)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as workers:
        found = dict(zip((p.stem for p in paths), workers.map(_problem, paths, chunksize=8)))
    for f in frames:  # so that the whole roll can be judged
        if f.entity_id not in pool and f.entity_id in files:
            pool[f.entity_id] = measure(project, f, files[f.entity_id])
    for i, why in found.items():
        if why and i in pool:
            pool[i].problem = why
    write_pool(project.pool, pool)

    avoid, rolls = spoiled(pool), {}
    bad = {f.entity_id: found.get(f.entity_id) or "border on its roll" for f in frames
           if found.get(f.entity_id) or f.roll in avoid}
    for f in frames:
        if f.entity_id not in bad:
            rolls.setdefault(f.roll, []).append(f.entity_id)
    for ids in rolls.values():
        if len(ids) > PER_ROLL:  # keep the ones furthest apart on the film
            ids = sorted(ids, key=lambda i: (i[-4:], i))
            keep = {ids[round(k * (len(ids) - 1) / (PER_ROLL - 1))] for k in range(PER_ROLL)}
            bad |= {i: "too many from its roll" for i in ids if i not in keep}
    for i, why in bad.items():
        folder = project.candidates if why.startswith("too many") else project.rejected
        folder.mkdir(parents=True, exist_ok=True)
        if i in files:
            shutil.move(files[i], folder / files[i].name)
    write_frames(project.manifest, [f for f in frames if f.entity_id not in bad])
    for why, n in Counter(bad.values()).most_common():
        say(f"  took out {n}: {why}")
    return len(bad)


def choose(project, count, darkest=0, brightest=255, say=print):
    """Add up to `count` of the best measured photos. Returns how many were added.

    Each is downloaded if need be and checked again first, since some have only been
    seen as thumbnails. So fewer may be added than asked for.
    """
    candidates = usable(project, darkest, brightest)
    current = crops(project, read_layout(project)["inset"]) if project.images() else {}
    # Rank against the circle, or against each other if there is no circle yet.
    reference = (looks(current) if len(current) >= 30
                 else [(m.brightness, m.look) for m in candidates if m.look])
    found = [(m.brightness, score(m, reference), m.frame) for m in candidates]
    pool = read_pool(project.pool)
    frames = read_frames(project.manifest)
    project.originals.mkdir(parents=True, exist_ok=True)
    added = silent = 0
    for _, _, frame in pick_even(found, [b for b, _ in current.values()], count,
                                 [f.roll for f in frames]):
        photo = project.candidates / f"{frame.entity_id}.jpg"
        try:
            m = pool[frame.entity_id] = measure(project, frame)
            if m.problem or not darkest <= m.brightness <= brightest:
                say(f"  {frame.entity_id} left out: {m.problem or 'wrong brightness'}")
                write_pool(project.pool, pool)
                continue
            shutil.move(photo, project.originals / photo.name)
        except (OSError, ValueError) as e:
            say(f"  skipped {frame.entity_id}: {e}")
            silent += isinstance(e, OSError)
            if silent == 3:
                raise ConnectionError("three downloads in a row failed") from e
            continue
        silent = 0
        frames.append(frame)
        added += 1
        write_frames(project.manifest, frames)  # after each, so it can be stopped
    write_pool(project.pool, pool)
    return added
