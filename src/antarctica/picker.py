"""The picker: a page on this computer for choosing frames to replace.

Only answers this computer. The Host and Content-Type checks stop other websites
open in the same browser from sending it commands.
"""

import io
import json
import re
import threading
from contextlib import suppress
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

from .build import build, crops, read_layout
from .circle import MARGIN, ROUND, slots
from .project import ENTITY_ID, read_frames
from .replace import NO_ANSWER, find, known_frame, swap

VIEW = 4320  # width of the circle picture sent to the page


def describe(project):
    """Everything the page needs to know about the circle as it stands."""
    layout = read_layout(project)
    items = crops(project, layout["inset"])
    frames = {f.entity_id: f for f in read_frames(project.manifest)}
    side, boxes = slots(len(layout["frames"]), layout["tile"], layout["edge"])
    return {"size": side, "round": layout["edge"] in ROUND, "slots": [
        {"id": i, "box": box, "brightness": round(items[i][0]),
         "acquired": frames[i].acquired if i in frames else "",
         "coordinates": frames[i].coordinates if i in frames else ""}
        for i, box in zip(layout["frames"], boxes)]}


def picture(project):
    """The circle without its white margin, as a JPEG."""
    with Image.open(project.out / "circle.png") as art:
        side = round(art.width / (1 + 2 * MARGIN))
        pad = (art.width - side) // 2
        disc = art.crop((pad, pad, pad + side, pad + side))
    out = io.BytesIO()
    disc.resize((min(VIEW, side),) * 2, Image.LANCZOS).save(out, "JPEG", quality=88)
    return out.getvalue()


class Picker:
    def __init__(self, project, **search):
        self.project = project
        self.options = search
        self.lock = threading.Lock()  # one change to the project at a time
        self.version = 0
        self.undo_stack = []
        self.search = {"running": False, "message": "", "results": {}}
        self.stopping = threading.Event()
        layout = read_layout(project)
        # Start from a circle that matches the photos, whatever changed since.
        if set(layout["frames"]) != set(crops(project, layout["inset"])) \
                or not (project.out / "circle.png").exists():
            build(project)
        self.image = picture(project)

    def state(self):
        return {**describe(self.project), "live": True, "version": self.version,
                "can_undo": bool(self.undo_stack)}

    def rebuild(self):
        build(self.project)
        self.image = picture(self.project)
        self.version += 1

    def start_search(self, ids):
        if self.search["running"]:
            raise ValueError("a search is already running")
        if not ids:
            raise ValueError("no photos selected")
        self.stopping.clear()
        self.search = mine = {"running": True, "message": "Starting", "results": {}}

        def run():
            try:
                with self.lock:
                    found = find(self.project, ids, stop=self.stopping.is_set,
                                 say=lambda text: mine.update(message=text), **self.options)
                mine["results"] = {i: [
                    {**asdict(m.frame), "brightness": round(m.brightness)} for m in ms]
                    for i, ms in found.items()}
                short = sum(not ms for ms in found.values())
                if not mine["message"].startswith(NO_ANSWER):
                    mine["message"] = "" if not short else \
                        f"Nothing close enough for {short} of {len(ids)}. " \
                        "Search again to look at more of the archive."
            except Exception as e:  # shown on the page; the thread has no other way out
                mine["message"] = f"The search stopped: {e}"
            mine["running"] = False

        threading.Thread(target=run, daemon=True).start()

    def swap(self, pairs):
        if not pairs:
            raise ValueError("no replacements chosen")
        with self.lock:
            old = {f.entity_id: f for f in read_frames(self.project.manifest)}
            swap(self.project, {a: known_frame(self.project, b) for a, b in pairs.items()})
            self.undo_stack.append({b: old[a] for a, b in pairs.items()})
            self.rebuild()

    def undo(self):
        with self.lock:
            if not self.undo_stack:
                raise ValueError("nothing to undo")
            swap(self.project, self.undo_stack[-1], reject=False)
            self.undo_stack.pop()
            self.rebuild()

    def photo(self, entity_id):
        path = self.project.candidates / f"{entity_id}.png"
        return path.read_bytes() if path.exists() else None


def ids_in(value):
    ok = isinstance(value, str) and ENTITY_ID.fullmatch(value)
    if not ok:
        raise ValueError("bad entity ID")
    return value


class Handler(BaseHTTPRequestHandler):
    """Answers this computer only. Pages fill in `get` and `post`."""

    def reply(self, body, kind="application/json", status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        here = self.server.server_address[1]
        if self.headers.get("Host") in (f"localhost:{here}", f"127.0.0.1:{here}"):
            return True
        self.reply({"error": "local use only"}, status=403)
        return False

    def do_GET(self):
        if self.local():
            with suppress(BrokenPipeError, ConnectionResetError):  # the page moved on
                self.get(self.path.split("?")[0])

    def do_POST(self):
        if not self.local():
            return
        try:
            if self.headers.get("Content-Type") != "application/json":
                raise ValueError("expected JSON")
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.post(self.path, body) is False:
                return self.reply({"error": "not found"}, status=404)
            self.reply({"ok": True})
        except (ValueError, KeyError, AttributeError, TypeError, OSError) as e:
            self.reply({"error": str(e)}, status=400)

    def log_message(self, *args):
        pass


def serving(handler, port):
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def serve(project, port=8001, **search):
    page = project.page("picker.html")
    picker = Picker(project, **search)

    class Pages(Handler):
        def get(self, path):
            photo = re.fullmatch(r"/photo/([A-Z0-9]{8,24})\.png", path)
            if path == "/":
                self.reply(page.read_bytes(), "text/html; charset=utf-8")
            elif path == "/state.json":
                self.reply(picker.state())
            elif path == "/circle.jpg":
                self.reply(picker.image, "image/jpeg")
            elif path == "/search.json":
                self.reply(picker.search)
            elif photo and (data := picker.photo(photo[1])):
                self.reply(data, "image/png")
            else:
                self.reply({"error": "not found"}, status=404)

        def post(self, path, body):
            if path == "/search":
                picker.start_search([ids_in(i) for i in body["ids"]])
            elif path == "/stop":
                picker.stopping.set()
            elif path == "/swap":
                picker.swap({ids_in(a): ids_in(b) for a, b in body["pairs"].items()})
            elif path == "/undo":
                picker.undo()
            else:
                return False

    return serving(Pages, port)
