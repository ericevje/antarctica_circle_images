"""Draws the pictures for the explainer page from the real photos and pipeline code.

    uv run python docs/explainer/render.py            # everything
    uv run python docs/explainer/render.py crop swap  # only these

Reads photos and lists, and writes only beside this file. The numbers go into index.html.
"""

import csv
import json
import math
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from antarctica import apart, checks, interest, lines, runs, vertical
from antarctica.build import read_layout
from antarctica.circle import arrange, slots
from antarctica.crop import INSET, brightness, crop_frame, find_frame, load_grey, surface
from antarctica.gather import spill, usable
from antarctica.mend import Picture
from antarctica.pool import is_plain, read_pool
from antarctica.project import Project, read_frames
from antarctica.replace import cost, score
from antarctica.select import BINS, pick_even, tone

HERE = Path(__file__).resolve().parent
ROOT = Project(HERE.parents[1])
BIG = Project(ROOT.root / "prints" / "600dpi")  # the large print, and the photos measured for it
BEFORE = Project(ROOT.root / "prints" / "600dpi-old")  # the same print with plain photos; only `features` needs it
VERTICAL = Project(ROOT.root / "prints" / "vertical-test")  # the first try, which `trace` and `join` show up close
LINED = Project(ROOT.root / "prints" / "600dpi-lines")  # the finished print with lines
FLAGGED = LINED.out / "second"  # the same print before flagged photos were replaced; only `review` needs it
ORANGE = (255, 90, 31)


# --- drawing -----------------------------------------------------------------

def palette():
    """One fixed palette, so still parts of a GIF stay identical between frames."""
    greys = [(round(i * 255 / 191),) * 3 for i in range(192)]
    ramp = [tuple(round(g * (1 - t) + c * t) for c in ORANGE)
            for g in (0, 90, 170, 255) for t in np.linspace(1 / 15, 1, 15)]
    colors = (greys + ramp + [(0, 0, 0)] * 256)[:256]
    im = Image.new("P", (1, 1))
    im.putpalette([v for c in colors for v in c])
    return im


def save(name, frames, still=-1):
    """frames: [(image, milliseconds)]. Also saves one as a still, for reduced motion."""
    pal = palette()
    ims = [f.convert("RGB").quantize(palette=pal, dither=Image.Dither.NONE) for f, _ in frames]
    ims[0].save(HERE / f"{name}.gif", save_all=True, append_images=ims[1:],
                duration=[t for _, t in frames], loop=0, disposal=1)
    frames[still][0].convert("RGB").save(HERE / f"{name}.jpg", quality=84)
    print(f"{name}: {len(frames)} frames, {(HERE / f'{name}.gif').stat().st_size / 1e6:.1f} MB")


def embed(name, script):
    """Put data into index.html itself, so that the page also opens straight from disk."""
    page = HERE / "index.html"
    head, rest = page.read_text().split(f"// {name} start (written by render.py)\n")
    tail = rest.split(f"// {name} end\n", 1)[1]
    page.write_text(f"{head}// {name} start (written by render.py)\n{script}// {name} end\n{tail}")


def font(size):
    return ImageFont.load_default(size)


def ease(t):
    return t * t * (3 - 2 * t)


def tween(n):
    return [ease((k + 1) / n) for k in range(n)]


def dim(im, by=0.45):
    return Image.blend(im, Image.new(im.mode, im.size), by)


def photo(folder, entity):
    return load_grey(getattr(ROOT, folder) / f"{entity}.jpg")


# --- the pictures --------------------------------------------------------------

def origin():
    """Where and when the large print's photos were taken, year by year, and three of them."""
    s, foot, big = 600, 150, 2
    # A map seen from below: the Pole in the middle, 0 degrees at the top, east clockwise.
    def spot(lat, lon):
        r = math.tan(math.radians(90 + lat) / 2) / math.tan(math.radians(29) / 2) * s / 2
        return s / 2 + r * math.sin(math.radians(lon)), s / 2 - r * math.cos(math.radians(lon))

    place = lambda f: spot(*map(float, f.coordinates.split(","))) if f.coordinates else None
    frames_ = read_frames(BIG.manifest)
    years = Counter(int(f.acquired[:4]) for f in frames_)
    dates = sorted(f.acquired for f in frames_)
    print("origin:", dates[0], "to", dates[-1], sum(bool(f.coordinates) for f in frames_), "with a position,",
          sum(f.acquired[5:7] in ("10", "11", "12", "01", "02", "03") for f in frames_), "from October to March,",
          sum(f.acquired.endswith("01-01") for f in frames_), "dated 1 January")

    def dot(d, at, r, fill):
        d.ellipse([v * big for v in (at[0] - r, at[1] - r, at[0] + r, at[1] + r)], fill=fill)

    ground = Image.new("RGB", (s * big, s * big), (12, 12, 12))
    d = ImageDraw.Draw(ground)
    for lat in (-80, -70):
        r = s / 2 - spot(lat, 0)[1]
        d.ellipse([(s / 2 - r) * big, (s / 2 - r) * big, (s / 2 + r) * big, (s / 2 + r) * big], outline=(62,) * 3, width=2)
    for lon in range(0, 360, 30):
        d.line([v * big for v in (*spot(-90, 0), *spot(-62, lon))], fill=(42,) * 3, width=2)
    for m in read_pool(BIG.pool).values():
        if m.frame.coordinates:
            dot(d, place(m.frame), 1.5, (105,) * 3)

    def names(im):
        d = ImageDraw.Draw(im)
        for text, lat, lon, dx, dy, anchor in (("South Pole", -90, 0, 9, -11, "lm"), ("McMurdo Station", -77.85, 166.67, 12, 10, "lm"),
                                               ("Palmer Station", -64.77, -64.05, 11, 0, "lm")):
            x, y = spot(lat, lon)
            d.ellipse((x - 4, y - 4, x + 4, y + 4), outline=(255,) * 3, width=2, fill=(12,) * 3)
            d.text((x + dx, y + dy), text, font=font(17), fill=(255,) * 3, anchor=anchor, stroke_width=3, stroke_fill=(12,) * 3)
        for lat in (-70, -80):
            x, y = spot(lat, 30)
            d.text((x, y), f"{-lat}°S", font=font(13), fill=(150,) * 3, anchor="mm", stroke_width=3, stroke_fill=(12,) * 3)

    first, last = min(years), max(years)
    step, most = (s - 40) / (last - first + 1), max(years.values())

    def page(im, year, text):
        out = Image.new("RGB", (s, s + foot), (12, 12, 12))
        out.paste(im.resize((s, s), Image.LANCZOS), (0, 0))
        names(out)
        d = ImageDraw.Draw(out)
        d.text((20, s + 20), text, font=font(24), fill=(255,) * 3, anchor="lm")
        for y in range(first, last + 1):
            x, h = 20 + (y - first) * step, 78 * years[y] / most
            fill = ORANGE if y == year else (205,) * 3 if y <= (year or last) else (62,) * 3
            if h:
                d.rectangle((x, s + 122 - h, x + step - 3, s + 122), fill=fill)
        for y in (1950, 1960, 1970, 1980, 1990, 2000):
            d.text((20 + (y - first + 0.4) * step, s + 137), str(y), font=font(14), fill=(170,) * 3, anchor="mm")
        return out

    out, now = [(page(ground, first - 1, "Every photo measured"), 1300)], ground
    for year in range(first, last + 1):
        if not years[year]:
            out.append((page(now, year, f"{year}"), 60))
            continue
        lit, kept = now.copy(), now.copy()
        for f in frames_:
            if f.coordinates and int(f.acquired[:4]) == year:
                dot(ImageDraw.Draw(lit), place(f), 5, ORANGE)
                dot(ImageDraw.Draw(kept), place(f), 2.6, (255, 190, 165))
        out.append((page(lit, year, f"{year}: {years[year]} photo{'s' * (years[year] > 1)}"), 330))
        now = kept
    out.append((page(now, None, f"{first} to {last}: {len(frames_):,} photos"), 3500))
    save("origin", out)

    pool = read_pool(BIG.pool)
    for name, start, end in (("early", 1946, 1948), ("middle", 1955, 1975), ("late", 1993, 2000)):
        # The one with the strongest outlines, of those with a position and a middling tone.
        best = max((f for f in frames_ if f.coordinates and start <= int(f.acquired[:4]) <= end
                    and 90 < pool[f.entity_id].brightness < 180), key=lambda f: pool[f.entity_id].look.outlines)
        with Image.open(BIG.cropped / f"{best.entity_id}.png") as im:
            im.convert("L").resize((480, 480), Image.LANCZOS).save(HERE / f"{name}.jpg", quality=85)
        print(name, best.entity_id, best.acquired, best.coordinates)


def crop():
    """The film edge is found from the light profiles, then a square is cut out."""
    frames, w, strip = [], 560, 92
    for entity in ("ARCA216632V0328", "ARCA145932V0164"):
        grey = photo("originals", entity)
        k = w / grey.width
        small = grey.resize((w, round(grey.height * k)), Image.LANCZOS).convert("RGB")
        h = small.height
        left, top, right, bottom = (v * k for v in find_frame(grey))
        a = np.asarray(small.convert("L")).astype(float)
        cols = np.median(a[int(h * 0.2) : int(h * 0.75)], axis=0)
        rows = np.median(a[: int(h * 0.94), int(w * 0.25) : int(w * 0.8)], axis=1)

        def page(im, sweep=1.0, lines=1.0, box=None):
            out = Image.new("RGB", (w + strip, h + strip), (12, 12, 12))
            out.paste(im, (0, 0))
            d = ImageDraw.Draw(out)
            n, m = max(2, int(w * sweep)), max(2, int(len(rows) * sweep))
            d.line([(x, h + strip - 8 - cols[x] * 0.29) for x in range(n)], fill=(215,) * 3, width=2)
            d.line([(w + 8 + rows[y] * 0.29, y) for y in range(m)], fill=(215,) * 3, width=2)
            if lines:
                for x0, x in ((0, left), (w, right)):
                    x = x0 + (x - x0) * lines
                    d.line([(x, 0), (x, h + strip)], fill=ORANGE, width=2)
                for y0, y in ((0, top), (h, bottom)):
                    y = y0 + (y - y0) * lines
                    d.line([(0, y), (w + strip, y)], fill=ORANGE, width=2)
            if box:
                d.rectangle(box, outline=ORANGE, width=4)
            return out

        frames.append((page(small, 0.01, 0), 700))
        frames += [(page(small, t, 0), 60) for t in tween(10)]
        frames += [(page(small, 1, t), 60) for t in tween(9)]
        frames.append((page(small), 900))
        cx, cy, half = (left + right) / 2, (top + bottom) / 2, min(right - left, bottom - top)
        dark = dim(small, 0.72)

        def boxed(inset):
            r = half * (0.5 - inset)
            box = tuple(round(v) for v in (cx - r, cy - r, cx + r, cy + r))
            im = dark.copy()
            im.paste(small.crop(box), box[:2])
            return page(im, box=box)

        frames.append((boxed(0), 800))
        frames += [(boxed(INSET * t), 70) for t in tween(6)]
        frames[-1] = (frames[-1][0], 1900)
    save("crop", frames)


def slate():
    """Handwriting shows as thin bright strokes on a flat ground."""
    frames, s = [], 360
    for entity in ("ARCA057132VX003", "ARCA035232VX002"):
        im = crop_frame(photo("rejected", entity))
        found = checks.slate_score(im)
        assert found > checks.THRESHOLD
        small = im.resize((256, 256), Image.LANCZOS)
        opened = small.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
        marks = np.asarray(ImageChops.subtract(small, opened)) > 18
        base = im.resize((s, s), Image.LANCZOS).convert("RGB")
        ink = Image.fromarray((marks * 255).astype(np.uint8)).resize((s, s), Image.LANCZOS)
        frames.append((base, 1000))
        for t in tween(8):
            out = base.copy()
            ink_t = ink.copy()
            ink_t.paste(0, (round(s * t), 0, s, s))
            out.paste(ORANGE, mask=ink_t)
            if t < 1:
                ImageDraw.Draw(out).line([(s * t, 0), (s * t, s)], fill=ORANGE, width=2)
            frames.append((out, 70))
        frames[-1] = (frames[-1][0], 1700)
    save("slate", frames)


def border():
    """A straight step along a whole side is the film border."""
    frames, s = [], 360
    for entity in ("ARCA048300V0037", "ARCA052500V0050"):
        im = crop_frame(photo("rejected", entity))
        assert checks.shows_border(im)
        a = np.asarray(im.resize((256, 256), Image.BOX)).astype(float)
        base = im.resize((s, s), Image.LANCZOS).convert("RGB")
        hits = []
        for turn, side in enumerate((a, a[::-1], a.T, a.T[::-1])):
            near = side[:28]
            step = near[2:] - near[:-2]
            agree = np.maximum((step > 8).mean(1), (step < -8).mean(1))
            strength = np.abs(np.median(step, axis=1)) * (agree > 0.85)
            hits.append(int(strength.argmax()) + 1 if strength.max() > 12 else None)

        def line(d, turn, depth, width=2):
            p = depth * s / 256
            p = s - 1 - p if turn % 2 else p
            d.line([(0, p), (s, p)] if turn < 2 else [(p, 0), (p, s)], fill=ORANGE, width=width)

        frames.append((base, 900))
        done = base
        for turn, hit in enumerate(hits):
            for t in (0.25, 0.5, 0.75, 1):
                out = done.copy()
                line(ImageDraw.Draw(out), turn, 28 * t)
                frames.append((out, 70))
            if hit is not None:
                done = done.copy()
                line(ImageDraw.Draw(done), turn, hit, 5)
                frames.append((done, 300))
        frames.append((done, 1600))
    save("border", frames)


def ring_fit(im):
    """The round pattern that `checks.rings` fits, as a 64 x 64 picture."""
    a = np.asarray(im.resize((64, 64), Image.BOX)).astype(float).ravel()
    y, x = (v.ravel() for v in np.mgrid[-1:1:64j, -1:1:64j])
    r = x * x + y * y
    terms = np.stack([np.ones_like(x), x, y, r, r**2, r**3], -1)
    weight = np.ones_like(a)
    for _ in range(12):
        fit = np.linalg.lstsq(terms * weight[:, None], a * weight, rcond=None)[0]
        off = np.abs(a - terms @ fit)
        weight = 1 / np.sqrt(1 + (off / (2 * np.median(off) + 0.6)) ** 2)
    ring = terms[:, 3:] @ fit[3:]
    assert abs(ring.std() - checks.rings(im)[0]) < 1e-6
    return (terms @ fit).reshape(64, 64), ring.reshape(64, 64)


def vignette():
    """A smooth round pattern is fitted; if it explains the photo, the photo goes."""
    frames, s = [], 360
    for entity in ("ARCA157132V0002", "ARCA013532V0194"):
        im = crop_frame(photo("rejected", entity))
        assert checks.is_vignetted(im)
        fit, ring = ring_fit(im)
        base = im.resize((s, s), Image.LANCZOS).convert("RGB")
        smooth = Image.fromarray(fit.clip(0, 255).astype(np.uint8)).resize((s, s), Image.BICUBIC).convert("RGB")
        fine = np.asarray(Image.fromarray(ring.astype(np.float32)).resize((s, s), Image.BICUBIC))
        levels = np.digitize(fine, np.linspace(fine.min(), fine.max(), 7)[1:-1])
        edge = np.zeros((s, s), bool)
        edge[1:, :] |= levels[1:] != levels[:-1]
        edge[:, 1:] |= levels[:, 1:] != levels[:, :-1]
        ink = Image.fromarray((edge * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
        frames.append((base, 1100))
        frames += [(Image.blend(base, smooth, t), 80) for t in tween(6)]
        out = smooth.copy()
        out.paste(ORANGE, mask=ink)
        frames.append((out, 1100))
        out = base.copy()
        out.paste(ORANGE, mask=ink)
        frames.append((out, 1400))
    save("vignette", frames)


def tone_reference():
    items = {}
    for f in read_frames(ROOT.manifest):
        with Image.open(ROOT.cropped / f"{f.entity_id}.png") as im:
            items[f.entity_id] = (brightness(im), interest.look(im))
    return items


def score_gif():
    """What the interest score sees, in an eventful photo and a plain one like it in tone."""
    items = tone_reference()
    reference = list(items.values())
    rated = {i: interest.rate(b, seen, reference) for i, (b, seen) in items.items()}
    good = "ARCA156432V0159"
    level = items[good][0]
    plain = min((i for i in items if abs(items[i][0] - level) < 12
                 and not checks.is_vignetted(Image.open(ROOT.cropped / f"{i}.png"))), key=rated.get)
    s, gap, foot = 330, 12, 88
    size = (2 * s + gap, s + foot)

    def views(entity):
        im = Image.open(ROOT.cropped / f"{entity}.png")
        a = np.asarray(im.resize((256, 256), Image.LANCZOS)).astype(float)
        flat = (a - surface(a)) * 10 / np.sqrt(a.mean() + 12)
        gy, gx = np.gradient(interest.blur(flat, 2.5))
        edges = np.hypot(gx, gy)
        tiles = np.sqrt(edges.reshape(8, 32, 8, 32).mean((1, 3)))
        pic = lambda v, how=Image.BICUBIC: Image.fromarray(
            v.clip(0, 255).astype(np.uint8)).resize((s, s), how).convert("RGB")
        brightness_, seen = items[entity]
        near = sorted(reference, key=lambda r: abs(r[0] - brightness_))[: interest.NEIGHBORS]
        others = np.array([r[1] for r in near])
        beaten = (others < np.array(seen)).mean(0) + (others == np.array(seen)).mean(0) / 2
        assert abs(beaten @ interest.WEIGHTS - rated[entity]) < 1e-9
        return ([im.resize((s, s), Image.LANCZOS).convert("RGB"), pic(np.minimum(edges, 6) * 42),
                 pic(interest.blur(flat, 10) * 3 + 128), pic(tiles * 110, Image.NEAREST)], beaten)

    pair = [views(good), views(plain)]
    names = ["Photo", "Outlines", "Shapes", "Variety"]

    def page(ims, stage, grow=1.0):
        out = Image.new("RGB", size, (12, 12, 12))
        d = ImageDraw.Draw(out)
        for k, (_, beaten) in enumerate(pair):
            x = k * (s + gap)
            out.paste(ims[k], (x, 0))
            if stage == 4:
                total = float(beaten @ interest.WEIGHTS)
                d.text((x, s + 12), f"Score {total:.2f}", font=font(28), fill=(255, 255, 255))
                part, label = total, None
            elif stage:
                part = beaten[stage - 1]
                d.text((x, s + 16), f"{names[stage]}: beats {part:.0%}", font=font(22), fill=(235,) * 3)
            else:
                d.text((x, s + 16), f"Brightness {items[(good, plain)[k]][0]:.0f}", font=font(22), fill=(235,) * 3)
                continue
            d.rectangle((x, s + 56, x + s - 1, s + 68), fill=(60,) * 3)
            d.rectangle((x, s + 56, x + max(1, round((s - 1) * part * grow)), s + 68), fill=ORANGE)
        return out

    frames = [(page([p[0][0] for p in pair], 0), 1500)]
    for stage in (1, 2, 3, 4):
        old = [p[0][stage - 1] for p in pair]
        new = [p[0][stage % 4] for p in pair]
        frames += [(page([Image.blend(a, b, t) for a, b in zip(old, new)], stage, t), 70) for t in tween(6)]
        frames[-1] = (frames[-1][0], 2600 if stage == 4 else 1500)
    save("score", frames)


def pick():
    """The choosing in `make`, run on the photos measured for the large print, from none."""
    pool = {i: m for i, m in read_pool(BIG.pool).items() if m.look}

    def file(i):
        for p in (BIG.candidates / f"{i}.png", BIG.cropped / f"{i}.png"):
            if p.exists():
                return p

    good = [m for i, m in pool.items() if not m.problem and not is_plain(m) and file(i)]
    levels = np.array([m.brightness for m in good])
    seen = np.array([m.look for m in good])
    rated = []
    for m in good:  # the same as interest.rate, but quick enough for thousands
        near = np.argpartition(np.abs(levels - m.brightness), interest.NEIGHBORS)[: interest.NEIGHBORS]
        others, mine = seen[near], np.array(m.look)
        rated.append(float(((others < mine).mean(0) + (others == mine).mean(0) / 2) @ interest.WEIGHTS))
    share, c = 10, 52
    offers = [(m.brightness, r, m.frame) for m, r in zip(good, rated)]
    even = {t: share for t in range(BINS)}
    chosen = pick_even(offers, [], BINS * share, goals=even)
    have = Counter(tone(b) for b, _, _ in chosen)
    left = [o for o in offers if o not in chosen]
    rolls = [f.roll for _, _, f in chosen]
    spare = Counter(tone(b) for b, _, _ in pick_even(left, [], len(left), rolls))
    aim = spill(even, have, spare)  # gaps go to the nearest tones with photos to spare
    chosen += pick_even(left, [b for b, _, _ in chosen], BINS * share - len(chosen), rolls, aim)
    print("pick:", have, "then", aim)
    assert len(chosen) == BINS * share
    tall = max(aim.values())
    out = Image.new("RGB", (BINS * c, tall * c), (12, 12, 12))
    frames, fill, last = [(out.copy(), 500)], Counter(), []
    for n, (level, _, frame) in enumerate(chosen, 1):
        t = tone(level)
        with Image.open(file(frame.entity_id)) as im:
            box = (t * c, (tall - 1 - fill[t]) * c)
            out.paste(im.convert("RGB").resize((c - 2, c - 2), Image.LANCZOS), box)
        fill[t] += 1
        last.append(box)
        if n % 3 == 0 or n == len(chosen):
            lit = out.copy()
            for x, y in last:
                ImageDraw.Draw(lit).rectangle((x, y, x + c - 3, y + c - 3), outline=ORANGE, width=3)
            frames.append((lit, 110))
            last = []
    frames.append((out, 3000))
    save("pick", frames)
    kind = lambda m: m.problem or ("plain" if is_plain(m) else "usable")
    found = Counter((kind(m), tone(m.brightness)) for m in read_pool(BIG.pool).values())
    embed("pool", "const POOL = " + json.dumps(
        {"why": Counter(kind(m) for m in read_pool(BIG.pool).values()),
         "tones": [found["usable", t] for t in range(BINS)],
         "plain": [found["plain", t] for t in range(BINS)]}) + ";\n")


def features():
    """The large print before and after plain photos were ruled out."""
    s, c, ims = 640, 16, []
    disc = Image.new("L", (s * 2, s * 2))
    ImageDraw.Draw(disc).ellipse((0, 0, s * 2 - 1, s * 2 - 1), fill=255)
    disc = disc.resize((s, s), Image.BOX)
    for project in (BEFORE, BIG):
        layout, pool = read_layout(project), read_pool(project.pool)
        side, boxes = slots(len(layout["frames"]), c, layout["edge"])
        assert side == s
        sheet, plain = Image.new("RGB", (s, s)), []
        for i, (x, y, w, h) in zip(layout["frames"], boxes):
            with Image.open(project.cropped / f"{i}.png") as im:
                sheet.paste(im.convert("RGB").resize((w, h), Image.LANCZOS), (x, y))
            if is_plain(pool[i]):
                plain.append((x, y, x + w - 1, y + h - 1))
        lit = sheet.copy()
        for box in plain:
            ImageDraw.Draw(lit).rectangle(box, fill=ORANGE)
        ims.append((sheet, lit, len(plain)))

    def page(im, text):
        out = Image.new("RGB", (s, s + 48), (12, 12, 12))
        out.paste(im, (0, 0), disc)
        ImageDraw.Draw(out).text((s / 2, s + 26), text, font=font(21), fill=(235,) * 3, anchor="mm")
        return out

    (old, lit, many), (new, _, now) = ims
    print("plain photos:", many, "then", now)
    assert not now
    frames = [(page(old, "Before"), 1600)]
    frames += [(page(Image.blend(old, lit, t), f"{many} plain photos"), 80) for t in tween(5)]
    frames[-1] = (frames[-1][0], 1800)
    frames += [(page(Image.blend(lit, new, t), "After"), 80) for t in tween(7)]
    frames[-1] = (frames[-1][0], 3200)
    save("features", frames)


def spread_steps(boxes, tile, alike, seed, marks):
    """apart.spread, stopping to look at the given steps."""
    rng, shots = random.Random(seed), []
    table, near = alike.tolist(), apart.nearby(boxes, tile)
    rows = {}
    for k, b in enumerate(boxes):
        rows.setdefault(b[1], []).append(k)
    mates = [rows[b[1]] for b in boxes]
    now = list(range(len(boxes)))
    cost_ = lambda k: sum(table[now[k]][now[m]] * w for m, w in near[k])
    steps = apart.STEPS * len(boxes)
    for n in range(steps):
        if n in marks:
            shots.append(now[:])
        heat = 0.3 * 0.003 ** (n / steps)
        a = int(rng.random() * len(now))
        b = mates[a][int(rng.random() * len(mates[a]))]
        if a == b:
            continue
        before = cost_(a) + cost_(b)
        now[a], now[b] = now[b], now[a]
        change = cost_(a) + cost_(b) - before
        if change > 0 and rng.random() >= math.exp(-change / heat):
            now[a], now[b] = now[b], now[a]
    return shots + [now]


def apart_gif():
    """Photos trade places within their row until look-alikes are apart."""
    c, foot = 26, 44
    levels, sigs, rolls, small = [], {}, {}, {}
    for f in read_frames(ROOT.manifest):
        with Image.open(ROOT.cropped / f"{f.entity_id}.png") as im:
            levels.append((brightness(im), f.entity_id))
            sigs[f.entity_id], rolls[f.entity_id] = apart.signature(im), f.roll
            small[f.entity_id] = im.convert("RGB").resize((c * 2, c * 2), Image.LANCZOS)
    ids = arrange(levels, "shuffle", 7, "even")
    side, boxes = slots(len(ids), c, "even")
    alike = apart.likeness([sigs[i] for i in ids], [rolls[i] for i in ids])
    steps = apart.STEPS * len(ids)
    marks = {round(steps * k / 15) for k in range(15)}
    shots = spread_steps(boxes, c, alike, 7, marks)
    assert shots[-1] == apart.spread(boxes, c, alike, 7)
    pairs = apart.touching(boxes, c)
    disc = Image.new("L", (side * 2, side * 2))
    ImageDraw.Draw(disc).ellipse((0, 0, side * 2 - 1, side * 2 - 1), fill=255)
    disc = disc.resize((side, side), Image.BOX)
    frames, counts = [], []
    for now in shots:
        sheet = Image.new("RGB", (side, side))
        for k, (x, y, w, h) in zip(now, boxes):
            sheet.paste(small[ids[k]].resize((w, h), Image.LANCZOS), (x, y))
        d = ImageDraw.Draw(sheet)
        bad = [(a, b) for a, b in pairs if rolls[ids[now[a]]] == rolls[ids[now[b]]]]
        for a, b in bad:
            p = [(boxes[k][0] + boxes[k][2] / 2, boxes[k][1] + boxes[k][3] / 2) for k in (a, b)]
            d.line(p, fill=ORANGE, width=5)
        out = Image.new("RGB", (side, side + foot), (12, 12, 12))
        out.paste(sheet, (0, 0), disc)
        ImageDraw.Draw(out).text((side / 2, side + foot / 2 + 2), f"{len(bad)} touching pairs from the same roll",
                                 font=font(20), fill=(235,) * 3, anchor="mm")
        frames.append((out, 260))
        counts.append(len(bad))
    frames[0], frames[-1] = (frames[0][0], 1500), (frames[-1][0], 2600)
    print("apart pairs:", counts)
    save("apart", frames)


def swap():
    """One dull photo is replaced; the ones around it do not move."""
    items = tone_reference()
    reference = list(items.values())
    rated = {i: interest.rate(b, seen, reference) for i, (b, seen) in items.items()}
    layout = read_layout(ROOT)
    ids = layout["frames"]
    c = 100
    side, boxes = slots(len(ids), c, layout["edge"])
    frames_ = read_frames(ROOT.manifest)
    skip = {f.entity_id for f in frames_ + read_frames(ROOT.rejects)}
    rolls = Counter(f.roll for f in frames_)
    pool = [m for i, m in read_pool(BIG.pool).items() if i not in skip and not m.problem and not is_plain(m) and m.look
            and (BIG.candidates / f"{i}.png").exists()]
    worth = {}

    def options(i):
        level = items[i][0]
        near = [m for m in pool if abs(m.brightness - level) <= 10]
        for m in near:
            worth.setdefault(m.frame.entity_id, score(m, reference))
        return sorted(near, key=lambda m: cost(level, m, rolls, worth[m.frame.entity_id]))[:4]

    inner = [k for k, (x, y, w, h) in enumerate(boxes)
             if math.hypot(x + w / 2 - side / 2, y + h / 2 - side / 2) < side * 0.3]
    k = next(k for k in sorted(inner, key=lambda k: rated[ids[k]]) if len(options(ids[k])) == 4)
    best = options(ids[k])
    print("swap", ids[k], round(rated[ids[k]], 2), [(m.frame.entity_id, round(m.brightness), round(worth[m.frame.entity_id], 2)) for m in best])
    bx, by, bw, bh = boxes[k]
    vw, vh, panel = 500, 500, 160
    ox, oy = bx + bw // 2 - vw // 2, by + bh // 2 - vh // 2
    view = Image.new("RGB", (vw + panel, vh), (12, 12, 12))
    for i, (x, y, w, h) in zip(ids, boxes):
        if -w < x - ox < vw and -h < y - oy < vh:
            with Image.open(ROOT.cropped / f"{i}.png") as im:
                view.paste(im.convert("RGB").resize((w, h), Image.LANCZOS), (x - ox, y - oy))
    view.paste((12, 12, 12), (vw, 0, vw + panel, vh))
    slot = (bx - ox, by - oy, bx - ox + bw, by - oy + bh)
    thumb, step = 104, 125

    def mark(im, box, width=5):
        out = im.copy()
        ImageDraw.Draw(out).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), outline=ORANGE, width=width)
        return out

    frames = [(view, 900), (mark(view, slot), 900)]
    ims, now = [], view
    for n, m in enumerate(best):
        with Image.open(BIG.candidates / f"{m.frame.entity_id}.png") as im:
            ims.append(im.convert("RGB"))
        now = now.copy()
        now.paste(ims[-1].resize((thumb, thumb), Image.LANCZOS), (vw + 28, 10 + n * step))
        frames.append((mark(now, slot), 350))
    first = (vw + 28, 10, vw + 28 + thumb, 10 + thumb)
    frames.append((mark(mark(now, slot), first), 1100))
    for t in tween(9):
        box = [round(a + (b - a) * t) for a, b in zip(first, slot)]
        out = now.copy()
        out.paste(ims[0].resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS), box[:2])
        frames.append((mark(out, box), 60))
    frames[-1] = (frames[-1][0], 700)
    done = view.copy()
    done.paste(ims[0].resize((bw, bh), Image.LANCZOS), slot[:2])
    frames.append((done, 2200))
    save("swap", frames, still=6)


# --- lines down the circle ---------------------------------------------------

UPPER, LOWER = "ARCA100232V0050", "ARCA209632V0076"  # rows 12 and 13 of the second line


def vertical_setup():
    """The finished experiment: (side, boxes, {line: [(slot, entity, x_in, x_out)]})."""
    layout = read_layout(VERTICAL)
    side, places = slots(len(layout["frames"]), runs.TILE, layout["edge"])
    boxes = [vertical.Box(y // runs.TILE, x + w / 2 - side / 2, w) for x, y, w, _ in places]
    found = {}
    with open(VERTICAL.out / "vertical.csv", newline="") as f:
        for row in csv.DictReader(f):
            x_in, x_out = int(row["x_in"]), int(row["x_out"])
            slot = min((k for k, b in enumerate(boxes) if b.row == int(row["row"]) - 1),
                       key=lambda k: abs(boxes[k].x - (x_in + x_out) / 2))
            found.setdefault(int(row["line"]), []).append((slot, row["entity_id"], x_in, x_out))
    return side, boxes, found


def direction(line):
    """Followed downwards, each photo's line comes in where the one above left."""
    down = sum(abs(a[3] - b[2]) for a, b in zip(line, line[1:]))
    up = sum(abs(a[2] - b[3]) for a, b in zip(line, line[1:]))
    return vertical.CW if down < up else vertical.CCW


def finished(entity):
    return load_grey(VERTICAL.out / "tiles" / f"{entity}.png")


def on_side(im, way):
    return im.transpose(Image.ROTATE_90 if way == vertical.CW else Image.ROTATE_270)


def path_of(tile, box, way):
    """The line in a finished tile: [(x from the circle's center, y down the tile)]."""
    im = on_side(tile, way)
    t = lines.trace(im.resize((runs.TILE // 2, im.height // 2), Image.BOX), 0)
    down = np.arange(len(t.y)) * 2
    down = down if way == vertical.CW else runs.TILE - down
    return [(box.x + way * y * 2, d) for y, d in zip(t.y, down)], t


def used_view(entity, box, x_in, way):
    """Which way of showing the photo the experiment used: the one that redraws its tile."""
    source = next(p for d in (VERTICAL.originals, VERTICAL.candidates)
                  for p in [d / f"{entity}.jpg"] if p.exists())
    crop = runs.load(source)
    v = dict(zip(vertical.NAMES, [None, *np.array(vertical.views(source)).T]))
    tile, best = np.asarray(on_side(finished(entity), way)).astype(float), (1e9, 0, 0)
    differ = lambda i, cy: float(np.abs(
        np.asarray(vertical.cut(crop, v, i, cy, box.w)).astype(float) - tile).mean())
    guess = v["start"] - way * (x_in - box.x) * v["size"] / runs.TILE
    ranked = sorted(range(len(guess)), key=lambda i: differ(i, guess[i]))[:12]
    for reach, step in ((12, 1), (1, 0.1)):  # the line was measured again when it was placed
        tries = [(i, guess[i]) for i in ranked] if step == 1 else [best[1:]]
        best = min((differ(i, c + d), i, c + d) for i, c in tries for d in np.arange(-reach, reach + step / 2, step))
    assert best[0] < 4, f"{entity}: no view matches its tile ({best[0]:.1f})"
    return crop, v, best[1], best[2]


def trace_gif():
    """The photo is turned 28 ways, and the clearest light-to-dark line is kept."""
    _, boxes, found = vertical_setup()
    way = direction(found[2])
    slot, _, x_in, _ = next(p for p in found[2] if p[1] == LOWER)
    crop, v, i, _ = used_view(LOWER, boxes[slot], x_in, way)
    used = v["angle"][i]
    s, foot = 480, 54
    k = s / (crop.width // lines.SCALE)
    all_ = {t.angle: t for t in lines.traces(crop)}
    small = crop.resize((s, s), Image.LANCZOS).convert("RGB")

    def page(angle, part=1.0, text="", extra=0.0):
        im = small.rotate(angle, Image.BICUBIC, fillcolor=(12, 12, 12))
        t = all_[angle]
        pts = [(x * k, y * k + s / 2) for x, y in enumerate(t.y)][: max(2, round(len(t.y) * part))]
        if part:
            ImageDraw.Draw(im).line(pts, fill=ORANGE, width=5)
        if extra:
            im = im.rotate(extra, Image.BICUBIC, fillcolor=(12, 12, 12))
        out = Image.new("RGB", (s, s + foot), (12, 12, 12))
        out.paste(im, (0, 0))
        ImageDraw.Draw(out).text((s / 2, s + foot / 2), text, font=font(21), fill=(235,) * 3, anchor="mm")
        return out

    label = lambda a: f"Turned {a % 360:.0f}°, clearness {max(0, lines.strength(all_[a].step)):.0f}"
    frames = [(page(0, 0, "The cropped photo"), 1000)]
    order = [a for a in all_ if a != used]
    for a in order[::2] + [used]:
        frames.append((page(a, 1, label(a)), 170))
    frames.append((page(used, 0, label(used)), 500))
    frames += [(page(used, t, label(used)), 70) for t in tween(10)]
    frames[-1] = (frames[-1][0], 1300)
    stand = -90 if way == vertical.CW else 90
    frames += [(page(used, 1, "Stood on end", stand * t), 70) for t in tween(8)]
    frames[-1] = (frames[-1][0], 2000)
    save("trace", frames)


def join_gif():
    """The photo below must carry the line on: same place, direction and tones."""
    side, boxes, found = vertical_setup()
    line = found[2]
    way = direction(line)
    n = next(k for k, p in enumerate(line) if p[1] == UPPER)
    (up, *_), (low, _, x_in, _) = line[n], line[n + 1]
    assert line[n + 1][1] == LOWER
    top_path, top_t = path_of(finished(UPPER), boxes[up], way)
    end_x, k_ = top_path[-1][0], vertical.ENDS
    lean = lambda y: math.degrees(math.atan2(y[1] - y[0], k_))
    end_turn = lean((top_t.y[-1 - k_], top_t.y[-1]))
    end_tone = top_t.light[-k_:].mean(), top_t.dark[-k_:].mean()

    tile, span, foot = runs.TILE, 3 * runs.TILE, 84
    scale = 600 / span
    pad = (Image.open(VERTICAL.out / "vertical.png").width - side) // 2
    left = round(boxes[up].x - span / 2)
    x0, y0 = round(pad + side / 2 + left), pad + boxes[up].row * tile
    with Image.open(VERTICAL.out / "vertical.png") as art:
        region = art.convert("L").crop((x0, y0, x0 + span, y0 + 2 * tile))
    dark = Image.blend(region, Image.new("L", region.size, 12), 0.72)
    place = lambda b, r: (round(b.x - b.w / 2 - left), r * tile)
    dark.paste(finished(UPPER), place(boxes[up], 0))
    box = boxes[low]

    def judge(t, shift):
        """(gap in pixels, turn in degrees, tone step) of a line that starts below."""
        x = box.x + way * t.y[0] * 2 + shift
        tone = max(abs(t.light[:k_].mean() - end_tone[0]), abs(t.dark[:k_].mean() - end_tone[1]))
        return abs(x - end_x), abs(lean((t.y[0], t.y[k_])) - end_turn), tone

    def page(tile_im, path, verdict, good=None):
        big = dark.copy()
        big.paste(tile_im or Image.new("L", (box.w, tile), 12), place(box, 1))
        im = big.resize((600, 400), Image.LANCZOS).convert("RGB")
        d = ImageDraw.Draw(im)
        d.line([((x - left) * scale, y * scale) for x, y in top_path], fill=ORANGE, width=4)
        if path:
            d.line([((x - left) * scale, (y + tile) * scale) for x, y in path], fill=ORANGE, width=4)
        cx, cy = place(box, 1)
        edge = (255, 255, 255) if good else (150,) * 3
        d.rectangle((cx * scale, cy * scale, (cx + box.w) * scale - 1, 399), outline=edge, width=4 if good else 2)
        out = Image.new("RGB", (600, 400 + foot), (12, 12, 12))
        out.paste(im, (0, 0))
        d = ImageDraw.Draw(out)
        if verdict:
            names, limits = ("Gap", "Turn", "Tone step"), (runs.GAP * tile, runs.TURN, runs.TONE)
            for q, (name, value, most) in enumerate(zip(names, verdict, limits)):
                unit = (" px", "°", "")[q]
                fails = round(value) > most
                d.text((20 + q * 200, 414), f"{name} {value:.0f}{unit}", font=font(23), fill=ORANGE if fails else (255,) * 3)
                d.text((20 + q * 200, 446), f"{'over' if fails else 'within'} {most:.0f}{unit}", font=font(17), fill=ORANGE if fails else (185,) * 3)
        return out

    # Real photos from the other lines that this join turns down, already slid to close the gap.
    refused = {}
    for other in (1, 3, 4):
        turn_round = 0 if direction(found[other]) == way else 180  # light side to the right
        for slot, entity, _, _ in found[other]:
            if abs(boxes[slot].row - box.row) > 2:
                continue
            _, t = path_of(finished(entity).rotate(turn_round), box, way)
            shift = end_x - (box.x + way * t.y[0] * 2)
            _, turn, tone = judge(t, shift)
            why = "tone" if tone > runs.TONE + 2 and turn <= runs.TURN else "turn" if turn > runs.TURN + 2 else ""
            if why and abs(shift) < tile * 0.3:
                refused.setdefault(why, []).append((abs(shift), entity, turn_round))
    print("refused:", refused)
    frames = [(page(None, None, None), 1000)]
    for options in refused.values():
        _, entity, turn_round = min(options)
        im = finished(entity).rotate(turn_round)
        path, t = path_of(im, box, way)
        shift = round(end_x - (box.x + way * t.y[0] * 2))
        moved = Image.new("L", (box.w, tile), 12)
        moved.paste(im, (shift, 0))
        path = [(x + shift, y) for x, y in path if abs(x + shift - box.x) < box.w / 2]
        frames.append((page(moved, path, judge(t, shift)), 1900))
        frames.append((page(None, None, None), 350))

    crop, v, i, cy = used_view(LOWER, box, x_in, way)
    shot = lambda c: vertical.cut(crop, v, i, c, box.w)
    slot_view = {name: values[[i]] for name, values in v.items() if values is not None}
    (lo,), (hi,) = vertical.slack(slot_view, box.w)
    start = max((lo, hi), key=lambda c: abs(c - cy))
    start = cy + np.clip(start - cy, -0.2 * v["size"][i], 0.2 * v["size"][i])
    print(f"slides {abs(start - cy) * tile / v['size'][i]:.0f} px")

    def view(c):
        flat = shot(c)
        t = lines.trace(flat.resize((tile // 2, flat.height // 2), Image.BOX), 0)
        path = [(box.x + way * y * 2, d * 2) for d, y in enumerate(t.y)]
        return flat.transpose(Image.ROTATE_270), path, judge(t, 0)

    im, path, verdict = view(start)
    frames.append((page(im, path, verdict), 900))
    for t in tween(9):
        im, path, verdict = view(start + (cy - start) * t)
        frames.append((page(im, path, verdict), 90))
    assert verdict[0] <= runs.GAP * tile and verdict[1] <= runs.TURN and verdict[2] <= runs.TONE, verdict
    frames[-1] = (page(im, path, verdict, True), 2600)
    save("join", frames)


def round_page(im, s, foot=0, text=""):
    disc = Image.new("L", (s * 2, s * 2))
    ImageDraw.Draw(disc).ellipse((0, 0, s * 2 - 1, s * 2 - 1), fill=255)
    out = Image.new("RGB", (s, s + foot), (12, 12, 12))
    out.paste(im, (0, 0), disc.resize((s, s), Image.BOX))
    if text:
        ImageDraw.Draw(out).text((s / 2, s + foot / 2 + 2), text, font=font(21), fill=(235,) * 3, anchor="mm")
    return out


def small_print(path, side, s):
    """A finished print without its margin, `s` pixels across."""
    with Image.open(path) as art:
        pad = (art.width - side) // 2
        return art.convert("L").crop((pad, pad, pad + side, pad + side)).resize((s, s), Image.BOX)


def vertical_gif():
    """The lines grow down the large print, then the other photos settle around them."""
    pic, layout, c, s = Picture(LINED), read_layout(LINED), 15, 600
    side, places = slots(len(layout["frames"]), c, layout["edge"])
    assert side == s
    before = Image.new("L", (s, s))
    for i, (x, y, w, h) in zip(layout["frames"], places):
        with Image.open(LINED.cropped / f"{i}.png") as im:
            before.paste(im.resize((w, h), Image.LANCZOS), (x, y))
    after = small_print(LINED.out / "vertical.png", pic.side, s)

    def page(im, paths=()):
        im = im.convert("RGB")
        for path in paths:
            for part in path:
                ImageDraw.Draw(im).line(part, fill=ORANGE, width=3)
        return round_page(im, s)

    ways = {n: pic.way(n) for n in sorted(set(pic.lines.values()))}
    grown = {}
    for n, slot in pic.carried(ways):
        grown.setdefault(n, []).append(slot)
    print("vertical:", len(grown), "lines,", sum(map(len, grown.values())), "photos")
    k, paths = s / pic.side, []
    frames, now = [(page(before), 1200)], dim(before, 0.6)
    frames.append((page(now), 300))
    for n, on in grown.items():
        path, last = [], None
        paths.append(path)
        for m, slot in enumerate(on):
            x, y, w, h = places[slot]
            now.paste(after.crop((x, y, x + w, y + h)), (x, y))
            points, _ = path_of(pic.at(slot)[1], pic.boxes[slot], ways[n])
            points = sorted([((px + pic.side / 2) * k, (pic.boxes[slot].row * runs.TILE + d) * k)
                             for px, d in points][::20], key=lambda p: p[1])
            if last == pic.rows[slot] - 1:
                path[-1] += points
            else:  # the line is broken here
                path.append(points)
            last = pic.rows[slot]
            if m % 5 == 4 or m == len(on) - 1:
                frames.append((page(now, paths), 130))
        frames[-1] = (frames[-1][0], 350)
    frames += [(page(Image.blend(now, after, t), paths), 90) for t in tween(5)]
    frames[-1] = (frames[-1][0], 2400)
    frames.append((page(after), 3200))
    save("vertical", frames, still=-2)


def review():
    """The print with lines before and after the photos flagged by eye were replaced."""
    pic, s = Picture(LINED), 640
    was = json.loads((FLAGGED / "vertical.json").read_text())["frames"]
    with open(LINED.root / "qa.csv", newline="") as f:
        flags = {r["entity_id"] for r in csv.DictReader(f) if r["picture"] == "vertical" and r["verdict"] == "flag"}
    old, new = (small_print(d / "vertical.png", pic.side, s).convert("RGB") for d in (FLAGGED, LINED.out))
    lit, k = old.copy(), s / pic.side
    spots = [n for n, i in enumerate(was) if i in flags]
    for n in spots:
        x, y, w, h = (v * k for v in pic.places[n])
        ImageDraw.Draw(lit).rectangle((x, y, x + w - 1, y + h - 1), fill=ORANGE)
    print("review:", len(spots), "flagged,", sum(a != b for a, b in zip(was, pic.ids)), "changed")
    assert not flags & set(pic.ids)
    page = lambda im, text: round_page(im, s, 48, text)
    frames = [(page(old, "Before"), 1600)]
    frames += [(page(Image.blend(old, lit, t), f"{len(spots)} photos flagged"), 80) for t in tween(5)]
    frames[-1] = (frames[-1][0], 1800)
    frames += [(page(Image.blend(lit, new, t), "Replaced"), 80) for t in tween(7)]
    frames[-1] = (frames[-1][0], 3200)
    save("review", frames, still=5)


def chance():
    """How long the lines are, measured in the finished picture, and what luck would give."""
    pic = Picture(LINED)
    lengths = []
    with Image.open(LINED.out / "vertical.png") as art:
        art = art.convert("L")
    for n in sorted(set(pic.lines.values())):
        way = pic.way(n)
        on = [k for k, i in enumerate(pic.ids) if pic.lines.get(i) == n]
        placed = [vertical.Placed(k, 0, 0, None, ()) for k in (on if way == vertical.CW else on[::-1])]
        lengths.append(vertical.check(art, pic.side, pic.boxes, placed, way))
    print("lengths:", lengths, flush=True)
    base = read_layout(LINED)["frames"]
    files = {p.stem: p for p in LINED.images()}
    level = {i: brightness(runs.load(files[i])) for i in base}
    rows = [[level[i] for i, r in zip(base, pic.rows) if r == q] for q in range(pic.rows[-1] + 1)]
    levels = [min(b) - vertical.LEVEL for b in rows], [max(b) + vertical.LEVEL for b in rows]
    good = {m.frame.entity_id for m in usable(LINED) if not is_plain(m)}
    others = [p for p in sorted(LINED.candidates.glob("*.jpg")) if p.stem in good and p.stem not in files]
    names, v = vertical.find_views([*files.values(), *others])
    v["roll"] = np.zeros(len(v["photo"]), int)
    luck = vertical.by_chance(vertical.Search(v, pic.boxes, levels, pic.side / 2, pic.near))
    data = {"lengths": lengths, "luck": Counter(luck), "photos": len(names), "views": len(v["photo"])}
    print(data)
    embed("lines", f"const LINES = {json.dumps(data)};\n")


def tiles():
    """The large print as data and one sheet of small photos, for the opening animation."""
    layout = read_layout(BIG)
    ids, c, across = layout["frames"], 44, 36
    side, boxes = slots(len(ids), 1000, layout["edge"])
    order = sorted(ids)
    atlas = Image.new("L", (across * c, -(-len(ids) // across) * c))
    level = {}
    for k, i in enumerate(order):
        with Image.open(BIG.cropped / f"{i}.png") as im:
            level[i] = brightness(im)
            atlas.paste(im.resize((c, c), Image.LANCZOS), (k % across * c, k // across * c))
    atlas.save(HERE / "atlas.jpg", quality=80)
    where = {i: k for k, i in enumerate(order)}
    rows = [[where[i], round(level[i], 1), *(round(v / side, 5) for v in box)] for i, box in zip(ids, boxes)]
    embed("tiles",
        f"// [place in atlas.jpg, brightness, x, y, w, h] in slot order\nconst ACROSS = {across}, CELL = {c};\n"
        f"const TILES = {json.dumps(rows, separators=(',', ':'))};\n")
    print("tiles:", len(rows))


JOBS = {"origin": origin, "pick": pick, "features": features, "apart": apart_gif, "swap": swap, "score": score_gif, "crop": crop,
        "slate": slate, "border": border, "vignette": vignette, "tiles": tiles,
        "trace": trace_gif, "join": join_gif, "vertical": vertical_gif, "review": review,
        "chance": chance}


def run(name):
    JOBS[name]()


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(JOBS)
    with ProcessPoolExecutor(4) as workers:
        list(workers.map(run, [name for name in wanted if name != "chance"]))
    if "chance" in wanted:  # uses several cores itself
        chance()
