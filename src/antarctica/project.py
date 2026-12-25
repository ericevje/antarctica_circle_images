"""Where things live, and the CSV files that list frames."""

import csv
import re
from contextlib import contextmanager
from dataclasses import astuple, dataclass, fields
from pathlib import Path

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
ENTITY_ID = re.compile(r"[A-Z0-9]{8,24}")  # also keeps IDs safe as file names



def is_photo(entity_id):
    """False for IDs like ARCA035232VX002. Film slates, maps and logbook pages are all
    numbered this way; a few real photos are too, and are not worth the risk."""
    return re.match(r"ARCA\d+[A-Z]X", entity_id) is None


@dataclass(frozen=True)
class Frame:
    entity_id: str
    acquired: str = ""
    coordinates: str = ""
    preview_url: str = ""

    @property
    def roll(self):
        """Film roll folder, used to avoid picking too many neighbors."""
        parts = self.preview_url.split("/")
        return parts[-2] if len(parts) > 1 else self.entity_id


class Project:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest = self.root / "frames.csv"  # frames in the artwork
        self.rejects = self.root / "rejected.csv"  # never offer these again
        self.pool = self.root / "pool.csv"  # other frames already measured
        self.layout = self.root / "circle.json"  # how the circle was last built
        self.originals = self.root / "data" / "originals"
        self.cropped = self.root / "data" / "cropped"
        self.rejected = self.root / "data" / "rejected"
        self.candidates = self.root / "data" / "candidates"
        self.scans = self.root / "data" / "scans"  # full scans, not used by build
        self.out = self.root / "out"
        self.web = self.root / "web"

    def page(self, name):
        """A web page: this project's own, or else the one that comes with the code."""
        places = [self.web, *(p / "web" for p in self.root.parents), Path(__file__).parents[2] / "web"]
        found = next((p / name for p in places if (p / name).exists()), None)
        if not found:
            raise FileNotFoundError(f"{name} is missing from the web folder")
        return found

    def images(self):
        if not self.originals.is_dir():
            return []
        return sorted(p for p in self.originals.iterdir()
                      if p.suffix.lower() in IMAGE_TYPES and not p.name.startswith("."))


def approved(project):
    """IDs of photos someone looked at in the final check and found good."""
    path = project.root / "qa.csv"
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        marks = [(r["entity_id"], r["verdict"]) for r in csv.DictReader(f)]
    return {i for i, verdict in marks if verdict == "good"} - {i for i, verdict in marks if verdict == "flag"}


def read_frames(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        frames = [Frame(**{k: row.get(k) or "" for k in COLUMNS}) for row in csv.DictReader(f)]
    for frame in frames:
        if not ENTITY_ID.fullmatch(frame.entity_id):
            raise ValueError(f"{path.name}: bad entity ID {frame.entity_id!r}")
    return frames


@contextmanager
def replacing(path):
    """Write a CSV beside the old one, then swap it in, so stopping halfway loses nothing."""
    part = path.with_suffix(".part")
    with open(part, "w", newline="") as f:
        yield f
    part.replace(path)


def write_frames(path, frames):
    with replacing(path) as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(COLUMNS)
        out.writerows(astuple(frame) for frame in sorted(frames, key=lambda x: x.entity_id))


COLUMNS = [f.name for f in fields(Frame)]
