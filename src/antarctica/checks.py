"""Spots frames that are probably not usable photos.

The archive mixes in handwritten film slates, and some scans have the film border
in an odd place. Slates are mainly caught by their IDs (`is_photo` in project.py), which
matched all 49 in rejected.csv; these checks look at the picture. On the 390 frames
sorted by eye for the first print, the slate check caught about 3 in 4 slates and
wrongly flagged about 1 good photo in 25; the border check caught 14 of 19 and
wrongly flagged 2 of 315.
"""

import functools

import numpy as np
from PIL import Image, ImageChops, ImageFilter

# Logistic model fitted on those 390 frames; see `slate_score` for the inputs.
MEAN = [0.7108, -3.7839, -3.1257, -0.6581, -2.3545, -1.4293, -3.4843, 1.1486,
            0.5562, 16.4678, 11.9524, 1.2972, 9.1751, 2.5777, 14.4997, 1.8345]
SCALE = [0.2257, 1.4663, 1.4772, 0.9296, 1.9056, 0.7312, 1.5361, 0.7178,
            0.3005, 11.1858, 10.2543, 2.2835, 12.061, 1.6413, 11.086, 1.7823]
WEIGHTS = [-0.8982, 0.3432, -0.967, 2.0782, 0.7898, -1.37, -0.8571, 0.1962,
            1.3081, -0.9688, -0.5217, 1.6297, -0.1965, 0.182, 0.3808, 0.4309]
INTERCEPT, THRESHOLD = -1.9198, -0.0257


def slate_score(crop):
    """Higher means more like handwriting: thin bright strokes on a flat ground."""
    im = crop.convert("L").resize((256, 256), Image.LANCZOS)
    opened = im.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
    closed = im.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    bright = np.asarray(ImageChops.subtract(im, opened)).astype(float)
    dark = np.asarray(ImageChops.subtract(closed, im)).astype(float)
    ground = np.asarray(opened.filter(ImageFilter.GaussianBlur(3))).astype(float)
    gy, gx = np.gradient(ground)

    log = lambda v: np.log(v + 0.003)
    strokes = log((bright > 18).mean())
    faint = log(((bright > 5) & (bright <= 18)).mean())
    spread = log(((bright > 18).reshape(16, 16, 16, 16).mean((1, 3)) > 0.02).mean())
    x = np.array([(np.hypot(gx, gy) < 0.8).mean(), strokes, faint, strokes - faint, spread,
                  strokes - spread, log((dark > 12).mean()), np.asarray(im).mean() / 100])
    x = (np.concatenate([x, x**2]) - MEAN) / SCALE
    return float(INTERCEPT + x @ np.array(WEIGHTS))


def shows_border(crop):
    """True if a straight line runs along one side, as the film border does.

    Looked for twice: as is, and with dark tones stretched, since a black border on a
    black photo is only a few levels away from it.
    """
    a = np.asarray(crop.convert("L").resize((256, 256), Image.BOX)).astype(float)
    for tones, step_needed in ((a, 12), (np.sqrt(a) * 16, 16)):
        for side in (tones, tones[::-1], tones.T, tones.T[::-1]):
            near = side[:28]
            step = near[2:] - near[:-2]
            agree = np.maximum((step > 8).mean(1), (step < -8).mean(1))
            if (np.abs(np.median(step, axis=1)) * (agree > 0.85)).max() > step_needed:
                return True
    return False


def letters(rows):
    """How many letter-sized runs a column of film text would show."""
    turns = np.diff(np.concatenate([[0], rows.astype(int), [0]]))
    size = np.flatnonzero(turns == -1) - np.flatnonzero(turns == 1)
    return int(((size >= 2) & (size <= 14)).sum())


def film_text(crop):
    """How much a side looks like the printing on the edge of the film: over 12 is text.

    That is a narrow column of many small bright marks, with few marks just inside it.
    Pack ice has marks everywhere, so the two cancel out.
    """
    im, best = crop.convert("L").resize((540, 540), Image.LANCZOS), 0.0
    for turn in range(4):
        side = im.rotate(90 * turn).crop((0, 0, 112, 540))
        a = np.asarray(side).astype(float)
        marks = a - np.asarray(side.filter(ImageFilter.MedianFilter(17))).astype(float) > 18
        count = [letters(marks[:, c : c + 10].any(1)) for c in range(0, 90, 5)]
        best = max([best] + [count[k] - 1.5 * max(count[k + 3 : k + 7]) for k in range(11)])
    return best


def is_blank(crop):
    """True for an unexposed frame. The one seen measured 0.3; real photos start at 2."""
    return float(np.asarray(crop.convert("L").resize((128, 128), Image.BOX)).std()) < 1


def rings(crop):
    """How much of a photo is a round pattern left by the lens: (depth, strength, evenness).

    The lens darkens the corners, and printing to even that out often overdoes it, which
    leaves a dark middle and a bright ring. So this fits any smooth round pattern, along
    with a slope for the light. Rocks and ridges are given little say in the fit.

    depth: how far the pattern swings, in levels. strength: that swing against everything
    else in the photo. evenness: how well it holds in 8 slices around the middle (the third
    worst), as a coast on one side can pass for part of a ring.
    """
    a = np.asarray(crop.convert("L").resize((64, 64), Image.BOX)).astype(float).ravel()
    y, x = (v.ravel() for v in np.mgrid[-1:1:64j, -1:1:64j])
    r = x * x + y * y
    terms = np.stack([np.ones_like(x), x, y, r, r**2, r**3], -1)
    weight = np.ones_like(a)
    for _ in range(12):
        fit = np.linalg.lstsq(terms * weight[:, None], a * weight, rcond=None)[0]
        off = np.abs(a - terms @ fit)
        weight = 1 / np.sqrt(1 + (off / (2 * np.median(off) + 0.6)) ** 2)
    ring, rest = terms[:, 3:] @ fit[3:], a - terms[:, :3] @ fit[:3]
    depth = ring.std()
    if depth < 0.01:
        return 0.0, 0.0, 0.0
    grain = 1.48 * np.median(np.abs(rest - ring)) + 0.03 * np.sqrt(a.mean() + 12)
    slices = ((np.arctan2(y, x) / np.pi + 1) * 4).astype(int) % 8
    match = lambda u, v: float((u * v).mean() / (u.std() * v.std() + 1e-9))
    each = [match(ring[slices == k] - ring[slices == k].mean(),
                  rest[slices == k] - rest[slices == k].mean()) for k in range(8)]
    return float(depth), float(depth / grain), sorted(each)[2]


def is_vignetted(crop):
    """True if shading from the lens is the main thing to see.

    The limits were set by eye on the 1257 photos of the 600 dpi circle. A very even pattern
    needs less strength: a bullseye that is a little off center scores lower, while scenery
    is hardly ever that even. Rings on a nearly black photo can't be seen, so those pass.
    """
    if np.asarray(crop.convert("L")).mean() < 45:
        return False
    depth, strength, evenness = rings(crop)
    return depth >= 3 and (strength >= 1.2 and evenness >= 0.7
                           or strength >= 0.8 and evenness >= 0.8)


@functools.cache
def _blur(sigma, n):
    r = int(4 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    m = np.zeros((n, n + 2 * r), np.float32)
    for i in range(n):
        m[i, i : i + 2 * r + 1] = k / k.sum()
    return m @ np.pad(np.eye(n, dtype=np.float32), ((r, r), (0, 0)), "reflect")


def detail(crop):
    """How much fine detail the sharpest patch of a photo has.

    Clouds and out of focus photos have large soft shapes but nothing fine anywhere. The
    photo is cut into 12 x 12 patches, leaving out the rim.
    """
    a = np.asarray(crop.convert("L").resize((540, 540), Image.LANCZOS)).astype(np.float32)
    one, two = _blur(1, 540), _blur(2, 540)
    fine = (one @ a @ one.T - two @ a @ two.T)[18:-18, 18:-18] / (np.sqrt(a.mean() + 12) / 10)
    return float(np.sqrt((fine * fine).reshape(12, 42, 12, 42).mean((1, 3)).max()))


def problem(crop):
    """"blank", "slate", "border", "vignette", or "" if the frame looks usable."""
    if is_blank(crop):
        return "blank"
    if shows_border(crop) or film_text(crop) >= 12:
        return "border"
    if slate_score(crop) > THRESHOLD:
        return "slate"
    return "vignette" if is_vignetted(crop) else ""
