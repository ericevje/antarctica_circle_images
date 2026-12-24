"""Makes a circle of a given size from nothing, with no one watching.

Every step can be stopped and run again: photos found so far are kept.
"""

import hashlib
import math
import time

import numpy as np
from PIL import Image

from .build import build, read_layout
from .apart import touching
from .checks import is_vignetted
from .circle import MARGIN, cover, disc_rows, slots
from .gather import choose, on_offer, search, weed
from .project import is_photo, read_frames
from .scans import M2MError, photo_search

PHOTO = 540  # pixels across a cropped preview, so photos print at their own resolution
ROUND = 10  # archive pages to search at a time
SPARE = 2  # photos to choose from, for each one needed


def plan(inches, dpi):
    """(how many photos, how tall each row is in pixels) for a circle this size."""
    rows = max(1, round(inches * dpi / PHOTO))
    return round(math.pi / 4 * rows**2), round(inches * dpi / rows)


def gather(project, count, pages, per_page, say=print, find=None):
    """Search and choose until the circle has `count` photos."""
    if len(read_frames(project.manifest)) > count:
        raise ValueError(f"frames.csv has more than the {count} photos this size needs; "
                         "use an empty folder with --root")
    failures = 0
    while need := count - len(read_frames(project.manifest)):
        ready = on_offer(project)
        say(f"{need} photos needed, {ready} to choose from")
        try:
            if ready < SPARE * need and pages > 0:
                n = min(ROUND, pages)
                pages -= n
                search(project, n, per_page, say, find)
            elif not choose(project, need, say=say) and pages <= 0:
                raise ValueError(f"ran out of photos with {need} to go; run again with more --pages")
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
    wrong, shaded, stretch = [], 0, 0
    middle = side / 2
    for i, path, (x, y, w, h) in zip(ids, paths, boxes):
        with Image.open(path) as im:
            shaded += is_vignetted(im)
            stretch = max(stretch, max(w / im.width, h / im.height))
            expected = np.asarray(cover(im, w - layout["gap"], h - layout["gap"])).mean()
        if max(math.hypot(a - middle, b - middle) for a in (x, x + w) for b in (y, y + h)) < middle - 2:
            left, top = pad + x + layout["gap"] // 2, pad + y + layout["gap"] // 2
            part = art[top : top + h - layout["gap"], left : left + w - layout["gap"]]
            if abs(part.mean() - expected) > 0.5:
                wrong.append(i)
    out.append(("placement", not wrong, f"{len(wrong)} photos don't match their place"))
    out.append(("vignetting", not shaded, f"{shaded} photos that are mostly lens shading"))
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


def make(project, inches, dpi, pages=300, per_page=3, say=print):
    count, tile = plan(inches, dpi)
    say(f"{inches:g} in at {dpi} dpi: {count} photos, {tile} px each")
    if project.manifest.exists():
        say("Checking the photos already here")
        weed(project, say)
    if len(read_frames(project.manifest)) < count:
        with photo_search(project.root, say) as find:
            gather(project, count, pages, per_page, say, find)
    else:
        gather(project, count, pages, per_page, say)
    say("Building")
    build(project, tile=tile, dpi=dpi, edge="even", order="apart")
    return verify(project, inches, dpi)
