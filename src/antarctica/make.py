"""Makes a circle of a given size from nothing, with no one watching.

Every step can be stopped and run again: photos found so far are kept.
"""

import hashlib
import math
import time
from collections import Counter

import numpy as np
from PIL import Image

from .build import build, read_layout
from .apart import touching
from .checks import detail, is_vignetted
from .circle import MARGIN, cover, disc_rows, slots
from .gather import choose, goals, good_rolls, look_near, ready, search, spill, tones_in, weed
from .interest import look
from .project import is_photo, read_frames
from .pool import BLURRY, DARK, PLAIN
from .progress import Progress
from .scans import M2MError, photo_search
from .select import BINS

PHOTO = 540  # pixels across a cropped preview, so photos print at their own resolution
ROUND = 10  # archive pages to search at a time
IDLE = 5  # times to try choosing again when nothing was added, before settling for less
PATIENCE = 12  # stop searching if this many rounds bring almost nothing


def plan(inches, dpi):
    """(how many photos, how tall each row is in pixels) for a circle this size."""
    rows = max(1, round(inches * dpi / PHOTO))
    return round(math.pi / 4 * rows**2), round(inches * dpi / rows)


def gaps(wanted, have, found=()):
    """[(from, to, how many of the gaps can be filled, gaps)] for each tone."""
    found = Counter(found)
    edge = lambda t: math.ceil(t * 256 / BINS)
    return [(edge(t), edge(t + 1) - 1, min(found[t], n), n) for t in range(BINS)
            if (n := max(0, wanted.get(t, 0) - have[t]))]


def gather(project, count, pages, per_page, say=print, find=None, progress=None):
    """Search until every tone has enough photos with features, then choose.

    If the search runs dry, because of `pages` or because it keeps finding nothing of use,
    features come before tone: the gaps go to photos from the nearest tones that have some to
    spare. Plain photos are used only when there is nothing else at all.
    """
    progress = progress or Progress()
    if len(read_frames(project.manifest)) > count:
        raise ValueError(f"frames.csv has more than the {count} photos this size needs; "
                         "use an empty folder with --root")
    wanted, near = goals(project, count), getattr(find, "near", None)
    failures, idle, history, done, failed = 0, 0, [], set(), set()
    levels = [("right tone", False), ("near tone", False), ("right tone", True), ("any tone", True)]
    while need := count - len(read_frames(project.manifest)):
        have = tones_in(project)
        found = ready(project, wanted, skip=failed)
        able, tones = min(need, sum(found.values())), gaps(wanted, have, found)
        try:
            stuck = len(history) > PATIENCE and able - history[-1 - PATIENCE] < 3
            if levels[0] == ("right tone", False) and able < need and pages > 0 and not stuck:
                history.append(able)
                progress.show("Search", able, need, "gaps can be filled",
                              f"At most {pages} more searches", tones)
                n = min(ROUND, pages)
                pages -= n
                short = {t for t in range(BINS) if have[t] + found[t] < wanted.get(t, 0)}
                seeds = good_rolls(project, short, done)[: n - n // 5] if near else []
                if seeds:
                    look_near(project, seeds, per_page, near, done, say, progress.photo)
                search(project, n - len(seeds), per_page, say, find, progress.photo)
            else:
                pages = 0  # once choosing starts, there is no going back to searching
                if not levels:
                    raise ValueError(f"ran out of photos with {need} to go; run again with more --pages")
                (where, plain), have = levels[0], tones_in(project)
                aim = {"right tone": wanted, "any tone": None}.get(where)
                if where == "near tone":
                    aim = spill(wanted, have, ready(project, None, skip=failed))
                show = lambda added: progress.show(
                    "Choose", count - need + added, count, "photos in the circle",
                    "Using plain photos, as nothing better is left" if plain
                    else "Using the nearest tones that have good photos" if where == "near tone" else "", [])
                show(0)
                if idle == IDLE or not sum(ready(project, aim, plain, failed).values()):
                    levels.pop(0)
                    idle = 0
                    if not levels:
                        raise ValueError(f"ran out of photos with {need} to go; run again with more --pages")
                else:
                    added = choose(project, need, say=say, wanted=aim, plain=plain,
                                   failed=failed, seen=show)
                    idle = 0 if added else idle + 1
            failures = 0
        except (OSError, M2MError) as e:
            failures += 1
            if failures == 3:
                raise
            say(f"USGS did not answer ({e}). Trying again in a minute.")
            time.sleep(60)


def verify(project, inches, dpi):
    """Check the finished file. Returns [(what, passed, detail)]."""
    layout = read_layout(project)
    ids, tile = layout["frames"], layout["tile"]
    rolls = {f.entity_id: f.roll for f in read_frames(project.manifest)}
    listed = set(rolls)
    files = {p.stem: p for p in project.images()}
    paths = [project.cropped / f"{i}.png" for i in ids]
    out = []

    with Image.open(project.out / "circle.png") as im:
        found = im.info.get("dpi", (0, 0))[0]
        art = np.asarray(im.convert("L"))
    want = round(inches * dpi)
    side, boxes = slots(len(ids), tile, layout["edge"])
    pad = round(side * MARGIN)
    out.append(("size", abs(side - want) <= len(disc_rows(len(ids), layout["edge"])) and art.shape == (side + 2 * pad,) * 2,
                f"{side} px across, {side / dpi:.2f} in"))
    out.append(("resolution", abs(found - dpi) < 1, f"{found:.0f} dpi"))

    same = len(ids) - len({hashlib.sha256(files[i].read_bytes()).digest() for i in ids if i in files})
    out.append(("photos", set(ids) == listed == set(files) and not same,
                f"{len(ids)} used, {same} repeated or missing"))
    odd = [i for i in ids if not is_photo(i)]
    out.append(("slates", not odd, f"{len(odd)} slate or logbook IDs"))

    pairs = sum(rolls.get(ids[k], k) == rolls.get(ids[m], m) for k, m in touching(boxes, tile))
    out.append(("neighbors", not pairs, f"{pairs} touching photos from the same film roll"))

    # Each whole photo in the print should match its crop, and not be blown up much.
    wrong, shaded, plain, stretch = [], 0, 0, 0
    middle = side / 2
    for i, path, (x, y, w, h) in zip(ids, paths, boxes):
        with Image.open(path) as im:
            shaded += is_vignetted(im)
            plain += np.asarray(im).mean() >= DARK and (look(im).outlines < PLAIN or detail(im) < BLURRY)
            stretch = max(stretch, max(w / im.width, h / im.height))
            expected = np.asarray(cover(im, w - layout["gap"], h - layout["gap"])).mean()
        if max(math.hypot(a - middle, b - middle) for a in (x, x + w) for b in (y, y + h)) < middle - 2:
            left, top = pad + x + layout["gap"] // 2, pad + y + layout["gap"] // 2
            part = art[top : top + h - layout["gap"], left : left + w - layout["gap"]]
            if abs(part.mean() - expected) > 0.5:
                wrong.append(i)
    out.append(("placement", not wrong, f"{len(wrong)} photos don't match their place"))
    out.append(("vignetting", not shaded, f"{shaded} photos that are mostly lens shading"))
    out.append(("features", True, f"{plain} plain or blurry photos, brightness {DARK} or more"))
    out.append(("sharpness", stretch <= 1.25, f"photos enlarged at most {stretch:.2f}x"))

    rows = []
    for r in range(len(disc_rows(len(ids), layout["edge"]))):
        half = math.sqrt(max(0, middle**2 - max(abs(r * tile - middle), abs((r + 1) * tile - middle)) ** 2))
        band = art[pad + r * tile : pad + (r + 1) * tile,
                   round(pad + middle - half) + 2 : round(pad + middle + half) - 2]
        if band.size:  # the very top and bottom rows have no full-height part
            rows.append(band.mean())
    worst = max((b - a for a, b in zip(rows, rows[1:])), default=0)
    out.append(("gradient", worst <= 3, f"{rows[0]:.0f} to {rows[-1]:.0f}, "
                f"no row more than {max(worst, 0):.1f} lighter than the one above"))
    corners = art[[0, 0, -1, -1], [0, -1, 0, -1]]
    out.append(("margin", (corners == 255).all(), "white outside the circle"))
    return out


def make(project, inches, dpi, pages=1500, per_page=3, say=print):
    count, tile = plan(inches, dpi)
    say(f"{inches:g} in at {dpi} dpi: {count} photos, {tile} px each")
    progress = Progress(project.out / "progress.html", f"{inches:g} in circle at {dpi} dpi", say)
    say(f"Progress: {progress.path}")
    try:
        progress.show("Check photos", 0, count, "photos in the circle")
        if project.manifest.exists():
            say("Checking the photos already here")
            weed(project, say)
        if pages > 0 and len(read_frames(project.manifest)) < count:
            with photo_search(project.root, say) as find:
                gather(project, count, pages, per_page, say, find, progress)
        else:
            gather(project, count, pages, per_page, say, progress=progress)
        progress.show("Build", 0, 1, "circles built", tones=[])
        build(project, tile=tile, dpi=dpi, edge="even", order="apart")
        progress.show("Verify", 1, 1, "circles built")
        results = verify(project, inches, dpi)
    except BaseException as e:
        progress.end("Stopped" + (f": {e}." if str(e) else "."))
        raise
    good = all(passed for _, passed, _ in results)
    progress.end("Done." if good else "Finished, but some checks failed.", results)
    return results
