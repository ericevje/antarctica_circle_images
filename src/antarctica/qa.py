"""The final check: a page on this computer for looking at every photo of a finished print.

Photos are cut out of the print file itself, not taken from the originals, so what is
checked is what gets printed. Verdicts go to qa.csv, and count only while that part of the
print stays the same.
"""

import csv
import ctypes
import hashlib
import io
import json
import re
import sys
import threading
import time
from contextlib import suppress

from PIL import Image

from .build import read_layout
from .circle import MARGIN, slots
from .picker import Handler, serving
from .pool import read_pool
from .project import read_frames, replacing

COLUMNS = ["picture", "entity_id", "verdict", "note", "pixels"]
VERDICTS = ("good", "flag")
PICTURES = ("vertical", "circle")  # the lines version first, where there is one
MAP = 900  # width of the small picture of the whole circle
NOTE = 500  # letters in a note
SETTLE = 15  # seconds to wait after the last verdict, in case it is changed


def pixels_per_inch():
    """How fine this Mac's main screen is, or None if it can't tell. The page lets you correct it."""
    if sys.platform != "darwin":
        return None
    with suppress(OSError, AttributeError, ZeroDivisionError):
        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")

        class Size(ctypes.Structure):
            _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]

        cg.CGDisplayScreenSize.restype = Size
        cg.CGDisplayCopyDisplayMode.restype = ctypes.c_void_p
        cg.CGDisplayModeGetPixelWidth.argtypes = [ctypes.c_void_p]
        cg.CGDisplayModeGetPixelWidth.restype = ctypes.c_size_t
        screen = cg.CGMainDisplayID()
        mode = cg.CGDisplayCopyDisplayMode(screen)
        if mode:
            found = cg.CGDisplayModeGetPixelWidth(mode) / (cg.CGDisplayScreenSize(screen).width / 25.4)
            return round(found, 1) if 50 < found < 600 else None
    return None


def layout_of(project, picture):
    """How the photos are placed in out/<picture>.png."""
    if picture == "circle":
        return read_layout(project)
    return json.loads((project.out / f"{picture}.json").read_text())


class Check:
    def __init__(self, project, picture=None, carry=False):
        """`carry` accepts verdicts given in the version with lines, for the plain circle."""
        self.project, self.carry = project, carry
        there = [p for p in PICTURES if (project.out / f"{p}.png").exists()
                 and (p == "circle" or (project.out / f"{p}.json").exists())]
        self.picture = picture or (there[0] if there else None)
        if self.picture not in there:
            raise ValueError(f"no finished {self.picture or 'print'} in {project.out}")
        layout = layout_of(project, self.picture)
        self.ids, self.dpi, self.lines = layout["frames"], layout["dpi"], layout.get("lines", {})
        self.side, self.boxes = slots(len(self.ids), layout["tile"], layout["edge"])
        with Image.open(project.out / f"{self.picture}.png") as im:
            self.art = im.convert("L")
        self.pad = round(self.side * MARGIN)
        if self.art.size != (self.side + 2 * self.pad,) * 2:
            raise ValueError(f"{self.picture}.png doesn't match its list of photos; build it again")
        self.lock = threading.Lock()
        self.pixels = [hashlib.sha256(self.cut(k).tobytes()).hexdigest()[:16] for k in range(len(self.ids))]
        self.path = project.root / "qa.csv"
        self.touched = 0.0  # when the last verdict was given
        self.marks = {}
        if self.path.exists():
            with open(self.path, newline="") as f:
                self.marks = {(r["picture"], r["entity_id"]): r for r in csv.DictReader(f)
                              if r.get("verdict") in VERDICTS}

    def verdict(self, slot):
        """(verdict, note), if it still counts."""
        mark = self.marks.get((self.picture, self.ids[slot]))
        if mark and mark["pixels"] == self.pixels[slot]:
            return mark["verdict"], mark["note"]
        before = self.marks.get(("vertical", self.ids[slot])) if self.carry else None
        return (before["verdict"], before["note"]) if before else ("", "")

    def given(self, verdict):
        """IDs with this verdict; "" for those not checked yet."""
        return [i for k, i in enumerate(self.ids) if self.verdict(k)[0] == verdict]

    def cut(self, slot, around=0):
        """One photo as printed, with `around` photo widths of the print on each side."""
        x, y, w, h = self.boxes[slot]
        out = Image.new("L", (round(w * (1 + 2 * around)), round(h * (1 + 2 * around))), 255)
        x, y = self.pad + x - round(w * around), self.pad + y - round(h * around)
        out.paste(self.art.crop((max(x, 0), max(y, 0), min(x + out.width, self.art.width),
                                 min(y + out.height, self.art.height))), (max(-x, 0), max(-y, 0)))
        return out

    def picture_of(self, slot, around=0):
        out = io.BytesIO()
        self.cut(slot, around).save(out, "PNG", compress_level=1)
        return out.getvalue()

    def map(self):
        disc = self.art.crop((self.pad, self.pad, self.pad + self.side, self.pad + self.side))
        out = io.BytesIO()
        disc.resize((MAP, MAP), Image.BOX).save(out, "JPEG", quality=85)
        return out.getvalue()

    def state(self):
        frames = {i: m.frame for i, m in read_pool(self.project.pool).items()}
        frames |= {f.entity_id: f for f in read_frames(self.project.manifest)}
        tops = sorted({b[1] for b in self.boxes})
        rows, photos = {y: r + 1 for r, y in enumerate(tops)}, []
        for k, (i, box) in enumerate(zip(self.ids, self.boxes)):
            f, (verdict, note) = frames.get(i), self.verdict(k)
            photos.append({"id": i, "box": box, "row": rows[box[1]], "line": self.lines.get(i),
                           "roll": f.roll if f else "", "acquired": f.acquired if f else "",
                           "coordinates": f.coordinates if f else "",
                           "verdict": verdict, "note": note})
        return {"name": self.project.root.name, "picture": f"{self.picture}.png", "side": self.side,
                "dpi": self.dpi, "rows": len(tops), "screen": pixels_per_inch(), "photos": photos}

    def mark(self, slot, verdict, note=""):
        """Save a verdict: "good", "flag", or "" to take it back."""
        if type(slot) is not int or not 0 <= slot < len(self.ids):
            raise ValueError("no such photo")
        if verdict not in ("", *VERDICTS) or not isinstance(note, str):
            raise ValueError("no such verdict")
        with self.lock:
            key = self.picture, self.ids[slot]
            self.marks.pop(key, None)
            if verdict:
                self.marks[key] = dict(zip(COLUMNS, [*key, verdict, " ".join(note.split())[:NOTE], self.pixels[slot]]))
            with replacing(self.path) as f:
                out = csv.DictWriter(f, COLUMNS, lineterminator="\n")
                out.writeheader()
                out.writerows(self.marks[k] for k in sorted(self.marks))
            self.touched = time.time()


class Desk:
    """What the page shows. `make` keeps it open while it replaces photos."""

    def __init__(self, project, picture=None, making=False):
        self.project, self.picture, self.making = project, picture, making
        self.round, self.busy = 0, False
        self.open()

    def open(self):
        """Show the print as it is now."""
        self.check = Check(self.project, self.picture, self.making)
        self.disc = self.check.map()
        self.round, self.busy = self.round + 1, False

    def wait(self, show=lambda done, total: None):
        """Until every photo has a verdict, and has had it for a moment."""
        shown = None
        while (left := len(self.check.given(""))) or time.time() - self.check.touched < SETTLE:
            if left != shown:
                show(len(self.check.ids) - left, len(self.check.ids))
                shown = left
            time.sleep(min(1, SETTLE))
        self.busy = True  # no more verdicts until the print is drawn again


def serve(project, port=8002, picture=None, making=False):
    desk = Desk(project, picture, making)
    page = project.page("qa.html")

    class Pages(Handler):
        def get(self, path):
            photo = re.fullmatch(r"/(photo|around)/(\d{1,6})\.png", path)
            if path == "/":
                self.reply(page.read_bytes(), "text/html; charset=utf-8")
            elif path == "/state.json":
                self.reply({**desk.check.state(), "round": desk.round, "making": desk.making})
            elif path == "/round.json":
                self.reply({"round": desk.round, "busy": desk.busy})
            elif path == "/map.jpg":
                self.reply(desk.disc, "image/jpeg")
            elif photo and int(photo[2]) < len(desk.check.ids):
                self.reply(desk.check.picture_of(int(photo[2]), 1 if photo[1] == "around" else 0), "image/png")
            else:
                self.reply({"error": "not found"}, status=404)

        def post(self, path, body):
            if path != "/mark":
                return False
            if desk.busy or body.get("round", desk.round) != desk.round:
                raise ValueError("the photos are being replaced")
            desk.check.mark(body["slot"], body["verdict"], body.get("note", ""))

    server = serving(Pages, port)
    server.desk = desk
    return server
