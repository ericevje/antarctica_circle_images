"""Remembers every frame that has been measured, so searches get faster.

Finding a frame of a given brightness means downloading it to look. pool.csv keeps
the answers for frames that were looked at but not used.
"""

import csv
from dataclasses import dataclass

from .interest import Look
from .project import COLUMNS, ENTITY_ID, Frame, is_photo, replacing

EXTRA = ["brightness", "texture", "problem", *Look._fields]
PLAIN = 0.3  # outlines under this: by eye, about where cracks, ridges and rocks start to show
DARK = 45  # darker photos may be plain, since open water looks right at the bottom


@dataclass
class Measured:
    frame: Frame
    brightness: float
    texture: float  # detail, from crop.texture; under about 7 looks blank
    problem: str = ""
    look: Look | None = None  # None until the full preview has been seen


def is_plain(m):
    """True for a photo with next to nothing in it, however it ranks for its brightness."""
    if m.brightness < DARK:
        return False
    return m.look.outlines < PLAIN if m.look else m.texture < 7


def read_pool(path):
    pool = {}
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if ENTITY_ID.fullmatch(row["entity_id"]):
                    pool[row["entity_id"]] = Measured(
                        Frame(**{k: row[k] or "" for k in COLUMNS}),
                        float(row["brightness"]), float(row["texture"]), 
                        row.get("problem") or ("" if is_photo(row["entity_id"]) else "slate"),
                        Look(*(float(row[k]) for k in Look._fields)) if row.get("outlines") else None)
    return pool


def write_pool(path, pool):
    with replacing(path) as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(COLUMNS + EXTRA)
        for key in sorted(pool):
            m = pool[key]
            out.writerow([getattr(m.frame, c) for c in COLUMNS]
                         + [round(m.brightness, 1), round(m.texture, 1), m.problem]
                         + ([round(v, 3) for v in m.look] if m.look else [""] * 3))
