"""Remembers every frame that has been measured, so searches get faster.

Finding a frame of a given brightness means downloading it to look. pool.csv keeps
the answers for frames that were looked at but not used.
"""

import csv
from dataclasses import dataclass

from .interest import Look
from .project import COLUMNS, ENTITY_ID, Frame, is_photo, replacing

EXTRA = ["brightness", "texture", "problem", *Look._fields]


@dataclass
class Measured:
    frame: Frame
    brightness: float
    texture: float  # detail, from crop.texture; under about 7 looks blank
    problem: str = ""
    look: Look | None = None  # None until the full preview has been seen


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
