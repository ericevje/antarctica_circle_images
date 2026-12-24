"""Crops, arranges and draws the circle, and remembers how it was done.

circle.json holds the settings and the slot order of the last build. Building again
repeats it exactly, which is what lets one photo be swapped without moving the rest.
"""

import csv
import json

from PIL import Image

from .apart import likeness, signature, spread
from .circle import arrange, disc_rows, draw, slots
from .crop import INSET, brightness, crop_frame, load_grey
from .interest import look, rate
from .project import read_frames

DEFAULTS = {"tile": 600, "gap": 0, "edge": "smooth", "order": "shuffle", "seed": 7,
            "inset": INSET, "dpi": 150}


def read_layout(project):
    if not project.layout.exists():
        return {**DEFAULTS, "frames": []}
    return {**DEFAULTS, "frames": [], **json.loads(project.layout.read_text())}


def write_layout(project, layout):
    project.layout.write_text(json.dumps(layout, indent=1) + "\n")


def crops(project, inset=INSET, redo=False):
    """Crop anything new and return {entity ID: (brightness, cropped file)}."""
    files = project.images()
    if not files:
        raise ValueError("no photos in data/originals; run `antarctica fetch` first")
    project.cropped.mkdir(parents=True, exist_ok=True)
    out = {}
    for p in files:
        crop = project.cropped / f"{p.stem}.png"
        if redo or not crop.exists() or crop.stat().st_mtime < p.stat().st_mtime:
            crop_frame(load_grey(p), inset).save(crop)
        with Image.open(crop) as im:
            out[p.stem] = (brightness(im), crop)
    return out


def looks(items):
    """What `rate` compares against: [(brightness, Look)] for each cropped photo."""
    out = []
    for level, path in items.values():
        with Image.open(path) as im:
            out.append((level, look(im)))
    return out


def interest(items):
    """Score every photo in the circle against the others: {entity ID: 0 to 1}."""
    reference = looks(items)
    return {i: rate(level, seen, reference) for i, (level, seen) in zip(items, reference)}


def set_apart(project, items, ids, tile, edge, seed):
    """Reorder photos within their rows so that look-alikes don't end up together."""
    rolls = {f.entity_id: f.roll for f in read_frames(project.manifest)}
    signatures = []
    for i in ids:
        with Image.open(items[i][1]) as im:
            signatures.append(signature(im))
    alike = likeness(signatures, [rolls.get(i, i) for i in ids])
    return [ids[k] for k in spread(slots(len(ids), tile, edge)[1], tile, alike, seed)]


def build(project, redo=False, **changes):
    """Build out/circle.png. `changes` override the settings of the last build."""
    old = read_layout(project)
    new = {**old, **{k: v for k, v in changes.items() if v is not None}}
    items = crops(project, new["inset"], redo or new["inset"] != old["inset"])
    same_order = all(new[k] == old[k] for k in ("order", "seed"))
    same_order &= disc_rows(len(items), new["edge"]) == disc_rows(len(items), old["edge"])
    if not same_order or set(new["frames"]) != set(items) or len(new["frames"]) != len(items):
        new["frames"] = arrange([(b, i) for i, (b, _) in items.items()], new["order"], new["seed"],
                                new["edge"])
        if new["order"] == "apart":
            new["frames"] = set_apart(project, items, new["frames"], new["tile"], new["edge"], new["seed"])

    art = draw([items[i][1] for i in new["frames"]], new["tile"], new["gap"], edge=new["edge"])
    project.out.mkdir(exist_ok=True)
    art.save(project.out / "circle.png", dpi=(new["dpi"], new["dpi"]))
    write_layout(project, new)
    with open(project.out / "brightness.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["rank", "entity_id", "brightness"])
        ranked = sorted(((b, i) for i, (b, _) in items.items()), reverse=True)
        out.writerows([n, i, round(b, 1)] for n, (b, i) in enumerate(ranked, 1))
    return art, new, items
