"""Makes a circle of a given size from nothing.

Only the look at every photo before the lines are drawn needs someone, and it can be skipped.

Every step can be stopped and run again: photos found so far are kept.
"""

import hashlib
import math
import threading
import time
from collections import Counter

import numpy as np
from PIL import Image

from . import qa
from .apart import touching
from .build import build, read_layout
from .checks import detail, is_vignetted
from .circle import MARGIN, cover, disc_rows, slots
from .gather import CLOSE, ROUND, choose, goals, look_further, ready, spill, tones_in, weed
from .interest import look as look_at
from .mend import Picture
from .project import is_photo, read_frames
from .pool import BLURRY, DARK, PLAIN, read_pool
from .progress import STEPS, Progress
from .replace import replace_all
from .runs import TILE
from .scans import M2MError, photo_search
from .select import BINS
from .vertical import CW, STAGES, Placed, check, draw_lines, drawn

PHOTO = 540  # pixels across a cropped preview, so photos print at their own resolution
IDLE = 5  # times to try choosing again when nothing was added, before settling for less
LINE_ROWS = 5  # one line down the circle for this many rows
PATIENCE = 30  # stop searching if this many rounds bring almost nothing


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
    wanted = goals(project, count)
    failures, idle, history, done, failed = 0, 0, [], set(), set()
    levels = [("right tone", False), ("near tone", False), ("right tone", True), ("any tone", True)]
    while need := count - len(read_frames(project.manifest)):
        have = tones_in(project)
        found = ready(project, wanted, skip=failed)
        able, tones = min(need, sum(found.values())), gaps(wanted, have, found)
        try:
            reach = count - need + able  # photos there would be, if choosing went well
            stuck = len(history) > PATIENCE and reach - history[-1 - PATIENCE] < 3
            if levels[0] == ("right tone", False) and able < need and pages > 0 and not stuck:
                history.append(reach)
                progress.show("Search", able, need, "gaps can be filled",
                              f"At most {pages} more searches", tones)
                n = min(ROUND, pages)
                pages -= n
                short = {t for t in range(BINS) if have[t] + found[t] < wanted.get(t, 0)}
                look_further(project, n, per_page, short, find, done, say, progress.photo)
            else:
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
            plain += np.asarray(im).mean() >= DARK and (look_at(im).outlines < PLAIN or detail(im) < BLURRY)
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

    rows = row_tones(art, len(ids), tile, layout["edge"])
    worst = max((b - a for a, b in zip(rows, rows[1:])), default=0)
    out.append(("gradient", worst <= 3, f"{rows[0]:.0f} to {rows[-1]:.0f}, "
                f"no row more than {max(worst, 0):.1f} lighter than the one above"))
    corners = art[[0, 0, -1, -1], [0, -1, 0, -1]]
    out.append(("margin", (corners == 255).all(), "white outside the circle"))
    return out


def row_tones(art, count, tile, edge):
    """Average brightness of each row of a finished picture, without the paper around it."""
    side, _ = slots(count, tile, edge)
    pad, middle, rows = round(side * MARGIN), side / 2, []
    for r in range(len(disc_rows(count, edge))):
        half = math.sqrt(max(0, middle**2 - max(abs(r * tile - middle), abs((r + 1) * tile - middle)) ** 2))
        band = art[pad + r * tile : pad + (r + 1) * tile,
                   round(pad + middle - half) + 2 : round(pad + middle + half) - 2]
        if band.size:  # the very top and bottom rows have no full-height part
            rows.append(band.mean())
    return rows


def verify_lines(project, inches, chance=None):
    """Check the finished picture with lines, like `verify`."""
    pic, out = Picture(project), []
    ids, dpi = pic.ids, pic.where["dpi"]
    pool = read_pool(project.pool)
    rolls = {i: m.frame.roll for i, m in pool.items()} | {f.entity_id: f.roll for f in read_frames(project.manifest)}
    with Image.open(project.out / "vertical.png") as im:
        found, art = im.info.get("dpi", (0, 0))[0], im.convert("L")
    wide, edges = pic.side / dpi, 2 * round(pic.side * MARGIN)
    out.append(("size with lines", abs(wide - inches) <= inches / 100 and abs(found - dpi) < 1
                and art.size == (pic.side + edges,) * 2, f"{pic.side} px across, {wide:.2f} in"))
    bad = {f.entity_id for f in read_frames(project.rejects)} & set(ids)
    out.append(("photos with lines", len(set(ids)) == len(ids) and not bad,
                f"{len(ids)} used, {len(ids) - len(set(ids))} repeated, {len(bad)} rejected"))
    pairs = sum(rolls.get(ids[k], k) == rolls.get(ids[m], m) for k, m in touching(pic.places, TILE))
    out.append(("neighbors with lines", not pairs, f"{pairs} touching photos from the same film roll"))
    lengths = []
    for n in sorted(set(pic.lines.values())):
        way = pic.way(n)
        on = [k for k, i in enumerate(ids) if pic.lines.get(i) == n]
        placed = [Placed(k, 0, 0, None, ()) for k in (on if way == CW else on[::-1])]
        lengths.append(check(art, pic.side, pic.boxes, placed, way))
    chance = pic.where.get("chance", 0) if chance is None else chance
    out.append(("lines", bool(lengths) and max(lengths) >= max(5, chance + 1),
                f"{', '.join(map(str, lengths)) or 'no'} photos in a row; {chance} by chance"))
    rows = row_tones(np.asarray(art), len(ids), TILE, pic.where["edge"])
    worst = max((b - a for a, b in zip(rows, rows[1:])), default=0)
    out.append(("gradient with lines", worst <= 3, f"{rows[0]:.0f} to {rows[-1]:.0f}, "
                f"no row more than {max(worst, 0):.1f} lighter than the one above"))
    return out


def review(project, inches, dpi, progress, pages, per_page, look, port, say=print):
    """The final check. Photos flagged on the page, or rejected before, are replaced, and only
    the new ones have to be looked at. Goes round until every photo is good.

    Without `look`, nobody is waited for, and only photos rejected before are replaced.
    Returns the results of `verify` for the circle that came out.
    """
    server = None
    try:
        while True:
            inside = read_layout(project)["frames"]
            rejected = {f.entity_id for f in read_frames(project.rejects)}
            bad = [i for i in inside if i in rejected]
            if look and not bad:
                if server is None:
                    server = open_page(project, port)
                    where = f"http://localhost:{server.server_address[1]}"
                    say(f"Look at every photo before the lines are drawn: {where}")
                else:
                    server.desk.open()
                server.desk.wait(lambda done, of: progress.show(
                    "Final check", done, of, "photos checked", f"Waiting for you at {where}"))
                bad = server.desk.check.given("flag")
            if not bad:
                return verify(project, inches, dpi)
            say(f"Replacing {len(bad)} photos")
            left = replace_all(project, bad, say, pages=pages, per_page=per_page, seen=progress.photo,
                               show=lambda have, of, n: progress.show(
                                   "Final check", have, of, "gaps can be filled",
                                   f"Getting new photos close enough in brightness, at most {n} more searches"))
            build(project)
            if left:
                raise ValueError(f"nothing found within {CLOSE} brightness levels of {', '.join(left)}; "
                                 "run the same command again to search for more")
            results = verify(project, inches, dpi)
            if not all(passed for _, passed, _ in results):
                return results
    finally:
        if server:
            server.shutdown()
            server.server_close()


def open_page(project, port):
    """Start the check page, on another port if this one is taken."""
    try:
        server = qa.serve(project, port, "circle", making=True)
    except OSError:
        server = qa.serve(project, 0, "circle", making=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def make(project, inches, dpi, pages=1500, per_page=3, say=print, look=True, lines=None, port=8002):
    """Everything, in order: photos, circle, checks, a look at every photo, then lines.

    `look` waits for someone to go through the photos; without it nobody is needed. `lines`
    is how many to draw, by default one for every five rows.
    """
    count, tile = plan(inches, dpi)
    say(f"{inches:g} in at {dpi} dpi: {count} photos, {tile} px each")
    lines = max(1, round(inches * dpi / tile / LINE_ROWS)) if lines is None else lines
    progress = Progress(project.out / "progress.html", f"{inches:g} in circle at {dpi} dpi", say,
                        STEPS + (STAGES if lines else []))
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
        if all(passed for _, passed, _ in results):
            results = review(project, inches, dpi, progress, pages, per_page, look, port, say)
        if lines and all(passed for _, passed, _ in results):
            if drawn(project, lines, not look):
                say("The lines are drawn already")
            else:  # after a look at every photo, none that wasn't seen may come in
                draw_lines(project, lines, 1.0, say, progress, spares=not look)
            results += verify_lines(project, inches)
    except BaseException as e:
        progress.end("Stopped" + (f": {e}." if str(e) else "."))
        raise
    good = all(passed for _, passed, _ in results)
    progress.end("Done." if good else "Finished, but some checks failed.", results)
    return results
