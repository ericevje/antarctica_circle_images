"""Finds and downloads frames from USGS EarthExplorer.

Only the 800 px previews are used: they need no login. The search is the same
request EarthExplorer's own Results tab makes. It is not a documented API, so if
searching breaks after a site update, `parse_results` is the place to look.
"""

import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from html import unescape

from .project import ENTITY_ID, Frame, is_photo

SEARCH = "https://earthexplorer.usgs.gov/scene/search"
DATASET = "5e83d8ba165cbcc3"  # Antarctic Single Frames
PAGE_SIZE = 100
PAGES = 3725  # 372,505 records when this was written
IMAGES = "https://ims.cr.usgs.gov/"
AGENT = {"User-Agent": "antarctica-art-project/0.1"}
PAUSE = 1.0  # seconds after each request; USGS refuses bursts


def rest():
    time.sleep(PAUSE)


def request(url, data=None, headers=None, tries=3, timeout=90):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={**AGENT, **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                raise
            error = e
        except (urllib.error.URLError, TimeoutError) as e:
            error = e
        if attempt < tries - 1:
            time.sleep(2 ** (attempt + 1))
    raise error


def parse_results(html):
    """Read the frames out of one page of search results."""
    frames = []
    for row in re.split(r"<tr\b", html, flags=re.I)[1:]:
        entity = re.search(r'data-entityid="([^"]+)"', row, re.I)  # sent as entityId
        image = re.search(re.escape(IMAGES) + r'thumbnail/[^"]+', row)
        if not entity or not image or not ENTITY_ID.fullmatch(entity[1]):
            continue
        text = re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", row)))
        date = re.search(r"Acquisition Date:\s*([\d-]+)", text)
        where = re.search(r"Coordinates:\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)", text)
        # EarthExplorer shows "0 , 0" for frames that were never located.
        known = where and (float(where[1]) or float(where[2]))
        frames.append(Frame(entity[1], date[1] if date else "",
                            f"{where[1]}, {where[2]}" if known else "",
                            unescape(image[0]).replace("/thumbnail/", "/browse/")))
    return frames


def search_page(page):
    form = {"datasetId": DATASET, "resultsPerPage": PAGE_SIZE, "pageNum": page}
    return parse_results(request(SEARCH, urllib.parse.urlencode(form).encode(),
                                 {"X-Requested-With": "XMLHttpRequest"}).decode("utf-8", "replace"))


def is_vertical(frame):
    """Straight-down photos have a V after the roll number; L and R are oblique."""
    return re.match(r"ARCA\d+V", frame.entity_id) is not None and is_photo(frame.entity_id)


def download(frame):
    if not frame.preview_url.startswith(IMAGES):
        raise ValueError(f"{frame.entity_id}: not a USGS image address")
    data = request(frame.preview_url)
    if not data.startswith(b"\xff\xd8"):
        raise ValueError(f"{frame.entity_id}: the server did not return a JPEG")
    return data


def random_frames(pages, per_page, skip, rng=None):
    """Yield vertical frames from random pages spread across the archive."""
    rng = rng or random.Random()
    for i in range(pages):
        page = 1 + int((i + rng.random()) * PAGES / pages)
        results = search_page(page)
        rest()
        found = [f for f in results if is_vertical(f) and f.entity_id not in skip]
        n = min(per_page, len(found))
        for k in range(n):  # one from each part of the page, since neighbors overlap
            yield found[int((k + rng.random()) * len(found) / n)]
