"""Trims the film border off a scan and measures how bright the photo is."""

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # high-resolution scans are huge

INSET = 0.075  # clears the notches, rounded corners and edge lettering


def load_grey(source):
    with Image.open(source) as im:
        if im.mode.startswith("I"):  # 16-bit scans
            a = np.asarray(im).astype(np.float32) / 257
            return Image.fromarray(a.clip(0, 255).astype(np.uint8))
        return im.convert("L")


def find_frame(grey):
    """Return (left, top, right, bottom) of the exposed photo, in pixels.

    The film around the photo is nearly black. On a small copy, look near where
    each edge normally falls and take the strongest dark-to-light step. A photo
    that is itself dark has no clear step, so the usual position is used.
    """
    k = 800 / max(grey.size)
    a = np.asarray(grey.resize((round(grey.width * k), round(grey.height * k)), Image.BOX))
    a = a.astype(np.float32)
    h, w = a.shape

    # Previews carry a USGS caption strip along the bottom; full scans do not.
    if abs(grey.width / grey.height - 800 / 723) < 0.02 and grey.width <= 1000:
        h = int(h * 0.945)
        a = a[:h]

    reach = 0.05 * w

    def edge(profile, usual, inward):
        lo, hi = int(max(1, usual - reach)), int(min(len(profile) - 2, usual + reach))
        step = (profile[lo + 1 : hi + 1] - profile[lo - 1 : hi - 1]) * inward
        i = int(np.argmax(step))
        return lo + i if step[i] > 6 else int(usual)

    cols = np.median(a[int(h * 0.2) : int(h * 0.8)], axis=0)
    rows = np.median(a[:, int(w * 0.25) : int(w * 0.8)], axis=1)
    return (edge(cols, 0.128 * w, 1) / k, edge(rows, 0.052 * h, 1) / k,
            edge(cols, 0.932 * w, -1) / k, edge(rows, 0.985 * h, -1) / k)


def crop_frame(grey, inset=INSET):
    """Largest centered square inside the photo, less `inset` on each side."""
    left, top, right, bottom = find_frame(grey)
    half = min(right - left, bottom - top) * (0.5 - inset)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    return grey.crop(tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half)))


def brightness(im):
    """Mean pixel intensity: 0 is black, 255 is white."""
    return float(np.asarray(im).mean())


def surface(a):
    """The smooth curved surface that best fits a square image, such as lens shading."""
    n = len(a)
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    terms = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], -1).reshape(-1, 6)
    fit, *_ = np.linalg.lstsq(terms, a.ravel(), rcond=None)
    return (terms @ fit).reshape(n, n)


def texture(im):
    """How much detail a photo has: 0 is blank, 20 and up is clear landscape.

    Lens shading makes empty snow look like a bullseye, which plain contrast would
    count as detail. So a smooth curved surface is taken out first.
    """
    a = np.asarray(im.convert("L").resize((128, 128), Image.BOX)).astype(float)
    return float((a - surface(a)).std())
