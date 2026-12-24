"""Draws a mask over the circle from settings copied out of the web studio.

This is a port of `steps` and `shape` in web/index.html. Change one, change both.
Lengths are shares of the disc's radius.
"""

import math

from PIL import Image, ImageDraw

from .circle import MARGIN

KINDS = ("rings", "rays", "dots", "bands")
DEFAULTS = {"kind": "rings", "center": 0.3, "count": 14, "taper": 6, "near": 0.5, "far": 0.5,
            "reach": 1, "twist": 0, "angle": 0, "x": 0, "y": 0, "strength": 1,
            "color": "white", "invert": False}


def settings(given):
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown mask settings: {', '.join(sorted(unknown))}")
    s = {**DEFAULTS, **given}
    if s["kind"] not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    if s["color"] not in ("white", "black"):
        raise ValueError("color must be white or black")
    s["count"] = int(s["count"])
    if s["count"] < 1 or s["taper"] <= 0:
        raise ValueError("count must be at least 1 and taper above 0")
    return s


def steps(s):
    """Split center..reach into `count` steps, each a gap and then a shape.

    Steps shrink evenly, so the first is `taper` times as big as the last.
    Returns (inner edge of shape, outer edge, step size, shape's share of step).
    """
    n = s["count"]
    q = s["taper"] ** (-1 / (n - 1)) if n > 1 else 1
    share = [s["near"] + (s["far"] - s["near"]) * (i / (n - 1) if n > 1 else 0) for i in range(n)]
    size = [q**i for i in range(n)]
    tail = (1 - share[-1]) * size[-1]  # the photo shows at the rim
    k = max(0, s["reach"] - s["center"]) / (sum(size) + tail)
    r, out = s["center"], []
    for z, f in zip(size, share):
        w = z * k
        out.append((r + w * (1 - f), r + w, w, f))
        r += w
    return out


def draw_shape(size, radius, s):
    """The mask as an L image: 255 where the mask is."""
    layer = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(layer)
    cx, cy = size / 2 + s["x"] * radius, size / 2 + s["y"] * radius
    turn = 2 * math.pi

    def disc(x, y, r, fill=255):
        if r > 0:
            d.ellipse((x - r, y - r, x + r - 1, y + r - 1), fill=fill)

    if s["kind"] == "rings":
        for a, b, _, _ in reversed(steps(s)):  # outermost first, each hollowed out
            disc(cx, cy, b * radius)
            disc(cx, cy, a * radius, 0)
    elif s["kind"] == "dots":
        for i, (_, b, w, share) in enumerate(steps(s)):
            mid = b - w / 2
            m = max(1, int(turn * mid / w)) if w else 0
            start = s["twist"] * turn * (i + 1) / s["count"] + (i % 2) * math.pi / max(m, 1)
            for j in range(m):
                t = start + turn * j / m
                disc(cx + math.cos(t) * mid * radius, cy + math.sin(t) * mid * radius,
                     w * radius * share / 2)
    elif s["kind"] == "rays":
        a = max(0, s["center"] * 0.98)
        b = max(s["reach"], a)
        n = 2 + math.ceil(abs(s["twist"]) * 90)
        for i in range(s["count"]):
            base = turn * i / s["count"] + math.radians(s["angle"] - 90)

            def at(k, side):
                f = k / n
                half = (s["near"] + (s["far"] - s["near"]) * f) * math.pi / s["count"]
                t, r = base + s["twist"] * turn * f + side * half, (a + (b - a) * f) * radius
                return cx + math.cos(t) * r, cy + math.sin(t) * r

            d.polygon([at(k, -1) for k in range(n + 1)] + [at(k, 1) for k in range(n, -1, -1)], fill=255)
    else:  # bands
        t = math.radians(s["angle"])
        ux, uy = math.cos(t), math.sin(t)

        def band(y0, y1):
            far = 4 * radius
            d.polygon([(cx + x * ux - y * uy, cy + x * uy + y * ux)
                       for x, y in ((-far, y0), (far, y0), (far, y1), (-far, y1))], fill=255)

        if s["center"] > 0:
            band(-s["center"] * radius, s["center"] * radius)
        for a, b, _, _ in steps(s):
            band(a * radius, b * radius)
            band(-b * radius, -a * radius)
    if s["kind"] != "bands":
        disc(cx, cy, s["center"] * radius)
    return layer


def apply_mask(art, given, margin=MARGIN):
    """Return a copy of the circle with the mask drawn on it."""
    s = settings(given)
    size, scale = art.width, 2  # drawn at 2x for soft edges
    radius = size / (1 + 2 * margin) / 2
    layer = draw_shape(size * scale, radius * scale, s)
    if s["invert"]:
        layer = layer.point(lambda v: 255 - v)
    inside = Image.new("L", layer.size, 0)  # the mask stays inside the circle
    c, r = size * scale / 2, (radius + (s["color"] == "white")) * scale
    ImageDraw.Draw(inside).ellipse((c - r, c - r, c + r - 1, c + r - 1), fill=255)
    layer.paste(0, mask=inside.point(lambda v: 255 - v))
    layer = layer.resize((size, size), Image.BOX).point(lambda v: round(v * s["strength"]))
    out = art.convert("L")
    out.paste(255 if s["color"] == "white" else 0, mask=layer)
    return out
