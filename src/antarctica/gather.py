"""Searches the archive for photos and chooses which go in the circle."""

import os
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from . import earthexplorer as ee
from .build import crops, looks, read_layout
from .checks import problem
from .crop import crop_frame, load_grey
from .pool import is_plain, read_pool, write_pool
from .project import approved, read_frames, write_frames
from .replace import measure, score
from .scans import M2MError, photo_search
from .select import BINS, PER_ROLL, pick_even, tone

ROUND = 10  # archive pages to search at a time
CLOSE = 10  # how far a replacement may be from the photo it replaces, in brightness levels
CHOICES = 3  # replacements to have for each gap, so that the best can be picked
EXTRA = 3  # rounds to go on for more choices, once every gap has one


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


def goals(project, count):
    """How many photos of each tone a circle of `count` should have.

    If one that size was built here before, it keeps its tones, so that replacing photos
    doesn't darken it. If not, every tone gets the same.
    """
    pool = read_pool(project.pool)
    before = read_layout(project).get("frames") or []
    if len(before) == count and all(i in pool for i in before):
        return dict(Counter(tone(pool[i].brightness) for i in before))
    return {t: count // BINS + (t < count % BINS) for t in range(BINS)}


def tones_in(project):
    """How many photos of each tone are in the circle."""
    pool = read_pool(project.pool)
    return Counter(tone(pool[f.entity_id].brightness) for f in read_frames(project.manifest)
                   if f.entity_id in pool)


def ready(project, wanted, plain=False, skip=()):
    """Measured photos that would fill gaps, as a count for each tone."""
    pool, frames = read_pool(project.pool), read_frames(project.manifest)
    found = [(m.brightness, 0, m.frame) for m in usable(project)
             if m.frame.entity_id not in skip and (plain or not is_plain(m))]
    have = [pool[f.entity_id].brightness for f in frames if f.entity_id in pool]
    return Counter(tone(b) for b, _, _ in
                   pick_even(found, have, len(found), [f.roll for f in frames], wanted))


def spill(wanted, have, spare):
    """New goals, where gaps nobody can fill move to the nearest tone with photos to spare.

    The lightest gaps go first, and of two tones equally near the lighter is used, so the
    circle stays as light as the good photos allow.
    """
    spare, get = Counter(spare), Counter(have)
    left = {}
    for t in range(BINS):
        gap = max(0, wanted.get(t, 0) - get[t])
        n = min(gap, spare[t])
        get[t] += n
        spare[t] -= n
        left[t] = gap - n
    for t in reversed(range(BINS)):
        for near in sorted(range(BINS), key=lambda u: (abs(u - t), -u)):
            n = min(left[t], spare[near])
            get[near] += n
            spare[near] -= n
            left[t] -= n
    return dict(get)


def good_rolls(project, short, done=()):
    """A photo from each roll likely to have more photos with features in the tones that are
    `short`, best first. Rolls that have given little for their size are left alone."""
    pool, inside = read_pool(project.pool), Counter(f.roll for f in read_frames(project.manifest))
    taken_, avoid, rolls = taken(project), spoiled(pool), {}
    for m in pool.values():
        rolls.setdefault(m.frame.roll, []).append(m)
    ranked = []
    for roll, photos in rolls.items():
        good = [m for m in photos if not m.problem and not is_plain(m) and m.look]
        hits = [m for m in good if tone(m.brightness) in short]
        room = PER_ROLL - inside[roll] - sum(m.frame.entity_id not in taken_ for m in good)
        worth = len(hits) / (len(photos) + 2)
        if hits and room > 0 and worth > 0.12 and roll not in avoid and roll not in done:
            ranked.append((worth, roll, max(hits, key=lambda m: m.look.outlines).frame))
    return [f for _, _, f in sorted(ranked, key=lambda r: r[:2], reverse=True)]


def look_near(project, seeds, per_roll, near, done, say=print, seen=None):
    """Measure more photos from the rolls that `seeds` are on. `done` collects used-up rolls."""
    pool = read_pool(project.pool)
    for seed in seeds:
        found = near(seed, per_roll, taken(project) | set(pool))
        if len(found) < per_roll:
            done.add(seed.roll)
        for frame in found:
            keep(project, pool, frame, say, seen)


def keep(project, pool, frame, say, seen=None):
    """Measure one photo and remember it."""
    try:
        m = pool[frame.entity_id] = measure(project, frame)
    except (OSError, ValueError) as e:
        say(f"  skipped {frame.entity_id}: {e}")
        return
    why = m.problem or ("plain" if is_plain(m) else "")
    say(f"  {frame.entity_id}  brightness {m.brightness:.0f}" + (f"  {why}, left out" if why else ""))
    write_pool(project.pool, pool)
    if seen:
        seen(frame.entity_id, m.brightness, why, project.candidates / f"{frame.entity_id}.png")


def search(project, pages, per_page, say=print, find=None, seen=None):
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
        keep(project, pool, frame, say, seen)


def look_further(project, n, per_page, short, find, done, say=print, seen=None):
    """One round of `n` searches: mostly on rolls that gave good photos of the tones that are
    `short`, the rest at random."""
    near = getattr(find, "near", None)
    seeds = good_rolls(project, short, done)[: n - n // 5] if near else []
    if seeds:
        look_near(project, seeds, per_page, near, done, say, seen)
    search(project, n - len(seeds), per_page, say, find, seen)


def spares(project, inside):
    """Good photos with room on their roll that aren't in the picture: {ID: Measured}."""
    pool = read_pool(project.pool)
    rolls = Counter(pool[i].frame.roll for i in inside if i in pool)
    return {m.frame.entity_id: m for m in usable(project)
            if m.frame.entity_id not in inside and m.look and m.detail is not None
            and not is_plain(m) and rolls[m.frame.roll] < PER_ROLL}


def match(gaps, spare, rolls=(), keep_off=None, options=1):
    """Share `spare` photos out over gaps: {gap: [Measured, closest first]}.

    `gaps` is {gap: brightness}. None is further off than CLOSE, no photo goes to two gaps,
    no roll goes over PER_ROLL (`rolls` lists those of the photos staying), and a gap gets
    nothing from the rolls in `keep_off[gap]`, which its neighbors are from.
    """
    keep_off, many = keep_off or {}, Counter(rolls)
    fits = {k: sorted((m for m in spare.values() if abs(m.brightness - level) <= CLOSE
                       and m.frame.roll not in keep_off.get(k, ())),
                      key=lambda m: abs(m.brightness - level)) for k, level in gaps.items()}
    got, used = {k: [] for k in gaps}, set()
    for n in range(options):
        for k in sorted(gaps, key=lambda k: len(fits[k])):
            for m in fits[k]:
                if m.frame.entity_id not in used and many[m.frame.roll] < PER_ROLL:
                    got[k].append(m)
                    used.add(m.frame.entity_id)
                    many[m.frame.roll] += n == 0  # only one of the choices will be used
                    break
    return got


def finish_measuring(project, gaps, say=print):
    """Look again at photos close to a gap that were measured before every check existed."""
    pool = read_pool(project.pool)
    old = [m.frame for m in usable(project) if (m.detail is None or not m.look) and not is_plain(m)
           and any(abs(m.brightness - level) <= CLOSE for level in gaps.values())]
    if old:
        say(f"  measuring {len(old)} photos found before")
    for frame in old:
        try:
            pool[frame.entity_id] = measure(project, frame)
        except (OSError, ValueError) as e:
            say(f"  skipped {frame.entity_id}: {e}")
    if old:
        write_pool(project.pool, pool)


def stock(project, gaps, inside, pages=300, per_page=3, say=print, seen=None, show=None, keep_off=None):
    """Search the archive until every gap has photos close to it in brightness.

    `gaps` is {gap: brightness}, `inside` the IDs that stay in the picture. Goes on until
    each gap has one, or `pages` run out, and a little longer to have some choice. Returns
    the gaps that still have none.
    """
    inside, done = set(inside), set()

    def look():
        pool = read_pool(project.pool)
        return match(gaps, spares(project, inside), [pool[i].frame.roll for i in inside if i in pool],
                     keep_off, CHOICES)

    finish_measuring(project, gaps, say)
    got = look()
    empty = lambda: [k for k in gaps if not got[k]]
    if pages <= 0 or all(len(g) == CHOICES for g in got.values()):
        return empty()
    with photo_search(project.root, say) as find:
        best, dry, failures = sum(map(len, got.values())), 0, 0
        while pages > 0 and any(len(g) < CHOICES for g in got.values()):
            if not empty() and dry >= EXTRA:
                break
            if show:
                show(len(gaps) - len(empty()), len(gaps), pages)
            n = min(ROUND, pages)
            short = {tone(max(0, min(255, gaps[k] + d))) for k, g in got.items()
                     if len(g) < (CHOICES if not empty() else 1) for d in (-CLOSE / 2, CLOSE / 2)}
            try:
                look_further(project, n, per_page, short, find, done, say, seen)
                failures = 0
            except (OSError, M2MError) as e:
                failures += 1
                if failures == 3:
                    raise
                say(f"USGS did not answer ({e}). Trying again in a minute.")
                time.sleep(60)
                continue
            pages -= n
            got = look()
            now = sum(map(len, got.values()))
            best, dry = max(best, now), 0 if now > best else dry + 1
    return empty()


def usable(project, darkest=0, brightest=255):
    """Measured photos that could be added."""
    skip, pool = taken(project), read_pool(project.pool)
    avoid = spoiled(pool)
    return [m for i, m in pool.items() if i not in skip and not m.problem
            and m.frame.roll not in avoid and darkest <= m.brightness <= brightest]


def _problem(path):
    try:
        return problem(crop_frame(load_grey(path)))
    except OSError:
        return "unreadable"


def weed(project, say=print):
    """Take out photos the checks object to, plain ones, and any beyond PER_ROLL from one roll.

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
        if f.entity_id in files and (f.entity_id not in pool or pool[f.entity_id].detail is None):
            pool[f.entity_id] = measure(project, f, files[f.entity_id])
    for i, why in found.items():
        if why and i in pool:
            pool[i].problem = why
    write_pool(project.pool, pool)

    avoid, rolls = spoiled(pool), {}
    bad = {f.entity_id: found.get(f.entity_id) or "border on its roll" for f in frames
           if found.get(f.entity_id) or f.roll in avoid}
    liked = approved(project)  # someone's eyes beat the check, which takes a good photo now and then
    bad |= {f.entity_id: "plain" for f in frames
            if f.entity_id not in bad and f.entity_id not in liked and f.entity_id in pool and is_plain(pool[f.entity_id])}
    for f in frames:
        if f.entity_id not in bad:
            rolls.setdefault(f.roll, []).append(f.entity_id)
    for ids in rolls.values():
        if len(ids) > PER_ROLL:  # keep the ones furthest apart on the film
            ids = sorted(ids, key=lambda i: (i[-4:], i))
            keep = {ids[round(k * (len(ids) - 1) / (PER_ROLL - 1))] for k in range(PER_ROLL)}
            bad |= {i: "too many from its roll" for i in ids if i not in keep}
    for i, why in bad.items():
        folder = project.candidates if why.startswith(("too many", "plain")) else project.rejected
        folder.mkdir(parents=True, exist_ok=True)
        if i in files:
            shutil.move(files[i], folder / files[i].name)
    write_frames(project.manifest, [f for f in frames if f.entity_id not in bad])
    for why, n in Counter(bad.values()).most_common():
        say(f"  took out {n}: {why}")
    return len(bad)


def choose(project, count, darkest=0, brightest=255, say=print, wanted=None, plain=False,
           failed=None, seen=None):
    """Add up to `count` of the best measured photos. Returns how many were added.

    Each is downloaded if need be and checked again first, since some have only been
    seen as thumbnails. So fewer may be added than asked for. `wanted` is from goals();
    Brightness is compared as pool.csv has it, to one decimal, or a photo right between two
    tones would be picked and refused forever. `plain` lets plain photos in; `failed`
    collects the IDs that couldn't be downloaded.
    """
    failed = set() if failed is None else failed
    candidates = [m for m in usable(project, darkest, brightest)
                  if m.frame.entity_id not in failed and (plain or not is_plain(m))]
    current = crops(project, read_layout(project)["inset"]) if project.images() else {}
    # Rank against the circle, or against each other if there is no circle yet.
    reference = (looks(current) if len(current) >= 30
                 else [(m.brightness, m.look) for m in candidates if m.look])
    found = [(m.brightness, score(m, reference), m.frame) for m in candidates]
    pool = read_pool(project.pool)
    frames = read_frames(project.manifest)
    project.originals.mkdir(parents=True, exist_ok=True)
    added = silent = 0
    # As pool.csv has it, like ready() and tones_in(), or they could disagree on what is full.
    inside = [pool[i].brightness if i in pool else b for i, (b, _) in current.items()]
    for _, _, frame in pick_even(found, inside, count,
                                 [f.roll for f in frames], wanted):
        thought = pool[frame.entity_id].brightness
        photo = project.candidates / f"{frame.entity_id}.jpg"
        try:
            m = pool[frame.entity_id] = measure(project, frame)
            why = (m.problem or ("plain" if is_plain(m) and not plain else "")
                   or ("" if darkest <= m.brightness <= brightest
                       and (not wanted or tone(round(m.brightness, 1)) == tone(round(thought, 1))) else "wrong brightness"))
            if why:
                say(f"  {frame.entity_id} left out: {why}")
                write_pool(project.pool, pool)
                continue
            shutil.move(photo, project.originals / photo.name)
        except (OSError, ValueError) as e:
            say(f"  skipped {frame.entity_id}: {e}")
            failed.add(frame.entity_id)
            silent += isinstance(e, OSError)
            if silent == 3:
                raise ConnectionError("three downloads in a row failed") from e
            continue
        silent = 0
        frames.append(frame)
        added += 1
        write_frames(project.manifest, frames)  # after each, so it can be stopped
        if seen:
            seen(added)
    write_pool(project.pool, pool)
    return added
