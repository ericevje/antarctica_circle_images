"""Searches for photos, and lists and downloads full scans, through the USGS M2M API.

The previews need no login, but the full scans do. The token is read from .env,
which git ignores, and is only ever sent to the M2M login. Everything here goes one
request at a time, with a rest after each.
"""

import json
import os
import random
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass

from . import earthexplorer as ee
from .project import ENTITY_ID, Frame

API = "https://m2m.cr.usgs.gov/api/api/json/stable/"
ACCESS = "https://ers.cr.usgs.gov/profile/access"
USERNAME, TOKEN = "USGS_USERNAME", "USGS_M2M_TOKEN"
KEY_LIFE = 100 * 60  # seconds; USGS drops a login after two hours
ROLL = "5e83d8bb390bb66d"  # the search filter for roll numbers
ENTITY = "5e83d8bbe5974557"  # and the one for entity IDs
VERTICAL = ("00032V", "00000V")  # the roll numbers of nearly all straight-down photos
BATCH = 100  # photos to ask about at once
FLIGHT = 500  # more than there are in one flight
WAIT, WAITS = 10, 60  # seconds between checks on a scan being prepared, and how many
KINDS = {b"II*\0": ".tif", b"MM\0*": ".tif", b"II+\0": ".tif", b"MM\0+": ".tif",
         b"\xff\xd8\xff": ".jpg"}


class M2MError(ValueError):
    pass


@dataclass(frozen=True)
class Scan:
    entity_id: str
    product_id: str
    product: str
    size: int  # bytes, 0 if USGS doesn't say
    available: bool

    @property
    def folder(self):
        return re.sub(r"[^a-z0-9]+", "-", self.product.lower()).strip("-") or "scan"


def credentials(root):
    """The USGS username and token, from the environment or else .env in the project's
    folder or one above it."""
    path = next((p / ".env" for p in (root, *root.parents) if (p / ".env").exists()), root / ".env")
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            name, equals, value = line.partition("=")
            if equals and not name.lstrip().startswith("#"):
                values[name.strip()] = value.strip().strip("\"'")
    found = [os.environ.get(n) or values.get(n) for n in (USERNAME, TOKEN)]
    if not all(found):
        raise M2MError(f"put {USERNAME} and {TOKEN} in {path}; see README.md")
    return found


class Session:
    """A login. Use it in a `with` block, so that it is logged out afterwards."""

    def __init__(self, username, token):
        self.username, self.token = username, token
        self.key, self.since = None, 0.0

    def __enter__(self):
        self.login()
        return self

    def __exit__(self, *_):
        try:
            self.call("logout")
        except (OSError, ValueError):
            pass  # it runs out by itself

    def login(self):
        self.key = None
        self.key = self._send("login-token", {"username": self.username, "token": self.token})
        self.since = time.monotonic()

    def call(self, endpoint, **values):
        if time.monotonic() - self.since > KEY_LIFE:
            self.login()
        return self._send(endpoint, values)

    def _send(self, endpoint, values):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["X-Auth-Token"] = self.key
        try:
            raw = ee.request(API + endpoint, json.dumps(values).encode(), headers)
        except urllib.error.HTTPError as e:  # the reason is in the body
            raw = e.read()
            if not raw.lstrip().startswith(b"{"):
                if e.code == 403 and endpoint.startswith("download"):
                    raise M2MError("this USGS account can search but not download; "
                                   "ask for M2M access at " + ACCESS) from None
                raise M2MError(f"{endpoint}: USGS answered {e.code}") from None
        finally:
            ee.rest()
        try:
            answer = json.loads(raw)
        except ValueError:
            raise M2MError(f"{endpoint}: USGS sent something that isn't JSON") from None
        if answer.get("errorCode"):
            raise M2MError(f"{endpoint}: {answer['errorCode']}: {answer.get('errorMessage')}")
        return answer.get("data")


def dataset_name(session):
    """The API's name for the dataset the previews come from."""
    for d in session.call("dataset-search", datasetName="Antarctic") or []:
        if ee.DATASET in (d.get("datasetId"), d.get("collectionId")):
            return d["datasetAlias"]
    raise M2MError("the Antarctic photos are not among the datasets this account can see")


def frame_from(scene):
    """A Frame from one search result, or None if it can't be used."""
    images = [b.get("browsePath") or "" for b in scene.get("browse") or []]
    entity = scene.get("entityId") or ""
    if not images or not images[0].startswith(ee.IMAGES) or not ENTITY_ID.fullmatch(entity):
        return None
    facts = {m.get("fieldName"): str(m.get("value")) for m in scene.get("metadata") or []}
    place = [p.strip() for p in facts.get("Coordinates", "").split(",")]
    known = len(place) == 2 and any(re.search("[1-9]", p) for p in place)
    return Frame(entity, facts.get("Acquisition Date", "").replace("/", "-"),
                 ", ".join(place) if known else "", images[0])


class Finder:
    """Picks random straight-down photos. Works like `earthexplorer.random_frames`, but
    every page is of use, and answers take seconds."""

    def __init__(self, session):
        self.session, self.dataset, self.totals = session, dataset_name(session), None

    def page(self, roll, start, count=BATCH, field=ROLL, operand="="):
        only = {"filterType": "value", "filterId": field, "value": roll, "operand": operand}
        return self.session.call("scene-search", datasetName=self.dataset, maxResults=count,
                                 startingNumber=start, metadataType="summary",
                                 sceneFilter={"metadataFilter": only}) or {}

    def __call__(self, pages, per_page, skip, rng=None):
        rng = rng or random.Random()
        if self.totals is None:
            self.totals = [int(self.page(r, 1, 1).get("totalHits") or 0) for r in VERTICAL]
        if not sum(self.totals):
            raise M2MError("the search found no straight-down photos")
        for _ in range(pages):
            roll, total = rng.choices(list(zip(VERTICAL, self.totals)), self.totals)[0]
            scenes = self.page(roll, 1 + int(rng.random() * max(1, total - BATCH))).get("results") or []
            found = self.fresh(scenes, skip)
            n = min(per_page, len(found))
            for k in range(n):
                yield found[int((k + rng.random()) * len(found) / n)]


    def fresh(self, scenes, skip):
        return [f for f in map(frame_from, scenes)
                if f and ee.is_vertical(f) and f.entity_id not in skip]

    def near(self, frame, count, skip, rng=None):
        """Random photos from the same flight as `frame`: their IDs start the same."""
        start = frame.entity_id[:-4]
        found = self.fresh(self.page(start, 1, FLIGHT, ENTITY, "like").get("results") or [], skip)
        found = [f for f in found if f.entity_id.startswith(start)]
        return (rng or random).sample(found, min(count, len(found)))


@contextmanager
def photo_search(root, say=print):
    """The best way to find random photos: the API with a token, or else EarthExplorer."""
    try:
        session = Session(*credentials(root))
        session.login()
        find = Finder(session)
    except (OSError, ValueError) as e:
        say(f"Searching without the USGS API, which is slower ({e})")
        yield lambda *args: ee.random_frames(*args)
        return
    try:
        yield find
    finally:
        session.__exit__()


def find_scans(session, dataset, ids):
    """Every scan USGS offers for these photos."""
    scans = []
    for i in range(0, len(ids), BATCH):
        for o in session.call("download-options", datasetName=dataset,
                              entityIds=ids[i : i + BATCH]) or []:
            if o.get("entityId") in ids:
                scans.append(Scan(o["entityId"], str(o["id"]), o.get("productName") or "unnamed",
                                  int(o.get("filesize") or 0), bool(o.get("available"))))
    return scans


def address(session, scan):
    """Ask for one scan, and wait until USGS has it ready. Returns its URL."""
    label = f"antarctica-{scan.entity_id}-{scan.product_id}"
    answer = session.call("download-request", label=label, downloads=[
        {"entityId": scan.entity_id, "productId": scan.product_id}]) or {}
    ready = answer.get("availableDownloads") or []
    if not ready and answer.get("failed"):
        raise M2MError(f"USGS refused it: {answer['failed'][0].get('errorMessage')}")
    for n in range(WAITS):
        if ready:
            return ready[0]["url"]
        if n:
            time.sleep(WAIT)
        ready = (session.call("download-retrieve", label=label) or {}).get("available") or []
    raise M2MError("USGS has not prepared it yet; run the command again later")


def save(url, path):
    """Download to `path`, without an extension: it is added from what arrives."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or not (parts.hostname or "").endswith(".usgs.gov"):
        raise M2MError(f"not a USGS address: {parts.hostname}")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=ee.AGENT), timeout=300) as r:
            with open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            expected = r.headers.get("Content-Length")
        if expected and part.stat().st_size != int(expected):
            raise OSError("the download was cut short")
        with open(part, "rb") as f:
            start = f.read(4)
        kind = next((ext for magic, ext in KINDS.items() if start.startswith(magic)), None)
        if not kind:
            raise M2MError("what arrived is not a TIFF or JPEG")
        return part.replace(path.with_suffix(kind))
    finally:
        part.unlink(missing_ok=True)
        ee.rest()


def saved(project, scan):
    folder = project.scans / scan.folder
    return any((folder / f"{scan.entity_id}{ext}").exists() for ext in set(KINDS.values()))
