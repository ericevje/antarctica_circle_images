"""Replaces photos flagged in the final check of a circle with lines, where they are.

Nothing else in the print moves. Each new photo is about as bright as the old one, so the
gradient holds, and is turned to suit its neighbors. If no good photo measured before is close
enough, new ones are fetched. On a line, one that carries the line on is used if there is one.
"""

import csv
import json
from collections import Counter

import numpy as np
from PIL import Image

from . import vertical as v
from .apart import likeness, nearby, signature
from .checks import detail
from .circle import disc_rows, draw, slots
from .crop import brightness
from .gather import CLOSE, spares, stock
from .pool import BLURRY, is_plain, read_pool
from .project import read_frames, write_frames
from .runs import GAP, TILE, TONE, TURN, load
from .select import PER_ROLL

NEAR = (CLOSE / 2, CLOSE)  # how far a new photo may be from the old one, in brightness levels: closest first


def flagged(project):
    """IDs flagged in qa.csv for the lines version."""
    path = project.root / "qa.csv"
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [r["entity_id"] for r in csv.DictReader(f)
                if r["picture"] == "vertical" and r["verdict"] == "flag"]


class Picture:
    """The finished circle with lines, as it stands."""

    def __init__(self, project):
        self.project = project
        self.where = json.loads((project.out / "vertical.json").read_text())
        self.ids, self.lines = self.where["frames"], self.where["lines"]
        edge = self.where["edge"]
        self.side, self.places = slots(len(self.ids), TILE, edge)
        self.rows = [r for r, n in enumerate(disc_rows(len(self.ids), edge)) for _ in range(n)]
        self.boxes = [v.Box(r, x + w / 2 - self.side / 2, w)
                      for r, (x, _, w, _) in zip(self.rows, self.places)]
        self.near = nearby(self.places, TILE)
        self.tiles = {}
        for i in self.ids:
            with Image.open(self.path(i)) as im:
                self.tiles[i] = im.convert("L")
        self.new = {}  # slot: (ID, picture)

    def path(self, i):
        return self.project.out / "tiles" / f"{i}.png"

    def at(self, k):
        return self.new[k] if k in self.new else (self.ids[k], self.tiles[self.ids[k]])

    def way(self, n):
        """Which way line `n` lies: the one its first join holds in."""
        ways = self.where.get("ways")
        if ways:
            return ways[n - 1]
        slots_on = [k for k, i in enumerate(self.ids) if self.lines.get(i) == n]
        score = {}
        for way in (v.CW, v.CCW):
            ends = [self.ends(k, way) for k in slots_on]
            score[way] = sum(v.holds(*((a[1], b[0]) if way == v.CW else (b[1], a[0])))
                             for a, b in zip(ends, ends[1:]))
        return max(score, key=score.get)

    def carried(self, ways):
        """[(line, slot)] in order, without photos put on a line that don't carry it on."""
        out = []
        for n, way in ways.items():
            on = [k for k, i in enumerate(self.ids) if self.lines.get(i) == n]
            ends = [self.ends(k, way) for k in on]
            joins = [v.holds(*((a[1], b[0]) if way == v.CW else (b[1], a[0]))) for a, b in zip(ends, ends[1:])]
            out += [(n, k) for k, up, down in zip(on, [False, *joins], [*joins, False]) if up or down]
        return out

    def ends(self, k, way):
        return v.measure(lying(self.at(k)[1], way), self.boxes[k], way)


def lying(image, way):
    """A photo on its side, as lines are measured."""
    return image.transpose(Image.ROTATE_90 if way == v.CW else Image.ROTATE_270)


def sides_of_line(image, end):
    """Tone on either side of a line where it comes in (0) or leaves (-1)."""
    t = v.trace(image.resize((TILE // v.SCALE, image.height // v.SCALE), Image.BOX), 0)
    part = slice(0, v.ENDS) if end == 0 else slice(-v.ENDS, None)
    return t.light[part].mean(), t.dark[part].mean()


def bridge(pic, k, options, level, say=print):
    """A photo that carries the line through slot `k`: (ID, picture), or None.

    `options` is {ID: where its file is}, `level` the brightness of the photo it replaces.
    """
    n = pic.lines[pic.ids[k]]
    way = pic.way(n)
    on = [q for q, i in enumerate(pic.ids) if pic.lines.get(i) == n]
    on = on if way == v.CW else on[::-1]
    here = on.index(k)
    before, after = (on[here - 1] if here else None), (on[here + 1] if here + 1 < len(on) else None)
    names, views = v.find_views(list(options.values()))
    views["roll"] = np.zeros(len(views["photo"]), int)
    lows, highs = [level - v.LEVEL] * (pic.rows[-1] + 1), [level + v.LEVEL] * (pic.rows[-1] + 1)
    look = v.Search(views, pic.boxes, (lows, highs), pic.side / 2, pic.near)
    at, low, high = look.slack(k)
    if not len(at):
        return None
    box, size = pic.boxes[k], views["size"][at]
    cost, wants = np.zeros(len(at)), []
    if before is not None:
        x, lean = pic.ends(before, way)[1]
        light, dark = sides_of_line(lying(pic.at(before)[1], way), -1)
        wants.append(views["start"][at] - way * (x - box.x) * size / TILE)
        cost += np.abs(views["turn_in"][at] - lean) / TURN
        cost += np.maximum(abs(views["light_in"][at] - light), abs(views["dark_in"][at] - dark)) / TONE
    if after is not None:
        x, lean = pic.ends(after, way)[0]
        light, dark = sides_of_line(lying(pic.at(after)[1], way), 0)
        wants.append(views["end"][at] - way * (x - box.x) * size / TILE)
        cost += np.abs(views["turn_out"][at] - lean) / TURN
        cost += np.maximum(abs(views["light_out"][at] - light), abs(views["dark_out"][at] - dark)) / TONE
    cy = np.clip(np.mean(wants, 0), low, high)
    cost += sum(np.abs(w - cy) / size for w in wants) / GAP
    kept = v.Crops(names)
    meets = [(pic.ends(before, way)[1], 0)] if before is not None else []
    meets += [(pic.ends(after, way)[0], 1)] if after is not None else []
    for q in np.argsort(cost)[:150]:
        i, best = int(at[q]), None
        for nudge in (0, -1.5, 1.5, -3, 3, -5, 5):  # the trace moves a little when redrawn
            to = float(np.clip(cy[q] + nudge, low[q], high[q]))
            image = v.cut(kept(int(views["photo"][i])), views, i, to, box.w)
            ends = v.measure(image, box, way)
            off = max(abs(x[0] - ends[side][0]) for x, side in meets)
            if off > 4 * GAP * TILE:
                break  # too far for a small shift to help
            if (all(v.holds(x, ends[side]) for x, side in meets)
                    and abs(brightness(image) - level) <= v.LEVEL and detail(image) >= BLURRY):
                best = min(best or (1e9, None), (off, image), key=lambda b: b[0])
        if best:
            name = names[int(views["photo"][i])].stem
            say(f"  line {n}, row {pic.rows[k] + 1}: {name} joins within {best[0]:.0f} pixels")
            return name, best[1].transpose(Image.ROTATE_270 if way == v.CW else Image.ROTATE_90)
    return None


def fill(pic, gaps, options, crops, rolls):
    """Choose a photo and a turn for each gap: {slot: (ID, quarter turns)}.

    `gaps` is {slot: brightness wanted}, `options` {ID: Measured}. Weighs the seams, how
    bright it is, how busy the photos around it are, and keeps look-alikes apart.
    """
    order = {k: n for n, k in enumerate(range(len(pic.ids)))}
    names = list(options)
    shown = [pic.at(k)[1] for k in order]
    images = shown + [crops[i] for i in names]
    who = [rolls.get(pic.at(k)[0], pic.at(k)[0]) for k in order] + [rolls[i] for i in names]
    alike = likeness([signature(im) for im in images], who)
    busy = np.log([np.asarray(im.resize((60, 60), Image.BOX)).std() + 2 for im in images])
    middle, spread = {}, {}
    for r in set(pic.rows):
        here = [busy[k] for k in order if pic.rows[k] == r]
        middle[r], spread[r] = np.mean(here), np.std(here) + 1e-6
    strong = lambda n, k: float(np.clip((busy[n] - middle[pic.rows[k]]) / spread[pic.rows[k]], -2, 2))
    seams = [s for s in v.touching(pic.boxes) if s[0] in gaps or s[1] in gaps]
    turned, still = {}, {k: v.edges(shown[k], pic.boxes[k].w) for s in seams for k in s[:2]}
    many = Counter(who[k] for k in order if k not in gaps)
    now = {}

    def sides(k):
        if k not in gaps:
            return still[k]
        if k not in now:
            return None
        n, q = now[k]
        key = n, q, pic.boxes[k].w
        if key not in turned:
            turned[key] = v.edges(images[n].rotate(90 * q), pic.boxes[k].w)
        return turned[key]

    def cost(k):
        n, _ = now[k]
        total = 1.5 * abs(options[names[n - len(shown)]].brightness - gaps[k])
        for a, b, beside, i, j, share in seams:
            if k in (a, b) and (one := sides(a)) and (two := sides(b)):
                total += share * np.abs(one[1 if beside else 3][i] - two[0 if beside else 2][j]).mean()
        for m, w in pic.near[k]:
            if m in gaps and m not in now:
                continue
            other = now[m][0] if m in gaps else m
            total += w * (v.APART * alike[n, other] + v.CLUMP * strong(n, k) * strong(other, m))
        return total

    def best_for(k):
        now.pop(k, None)
        used = {n for n, _ in now.values()}
        crowd = many + Counter(who[n] for n, _ in now.values())
        found = None
        for near in NEAR:
            for n, i in enumerate(names, len(shown)):
                if n in used or abs(options[i].brightness - gaps[k]) > near or crowd[who[n]] >= PER_ROLL:
                    continue
                for q in range(4):
                    now[k] = n, q
                    c = cost(k)
                    if not found or c < found[0]:
                        found = c, (n, q)
            if found:
                break
        now.pop(k, None)
        if found:
            now[k] = found[1]

    choice = lambda k: sum(abs(m.brightness - gaps[k]) <= NEAR[0] for m in options.values())
    turns = sorted(gaps, key=choice)  # those with least to choose from go first
    for _ in range(3):
        for k in turns:
            best_for(k)
    return {k: (names[n - len(shown)], q) for k, (n, q) in now.items()}


def mend(project, ids=None, say=print, pages=300):
    """Replace flagged photos, searching up to `pages` of the archive for ones that suit. Returns ([(old ID, new ID, slot)], IDs still in place)."""
    pic = Picture(project)
    ids = [i for i in (ids or flagged(project)) if i in pic.ids]
    if not ids:
        raise ValueError("nothing in the picture is flagged; mark photos with `antarctica qa` first")
    slot = {i: k for k, i in enumerate(pic.ids)}
    level = {k: brightness(pic.tiles[i]) for k, i in enumerate(pic.ids)}
    write_frames(project.rejects, [*{f.entity_id: f for f in read_frames(project.rejects)
                                     + [m.frame for i, m in read_pool(project.pool).items() if i in ids]}.values()])
    inside = [i for i in pic.ids if i not in ids]
    pool = read_pool(project.pool)
    rolls = {i: m.frame.roll for i, m in pool.items()}
    spare, gaps, left = spares(project, set(inside)), {}, []
    original = lambda i: next(d / f"{i}.jpg" for d in (project.originals, project.candidates)
                              if (d / f"{i}.jpg").exists())
    for i in ids:
        k = slot[i]
        if i not in pic.lines:
            gaps[k] = level[k]
            continue
        # A line may also take a photo from elsewhere in the circle, which leaves a gap there.
        free = {q: original(q) for q, m in spare.items() if abs(m.brightness - level[k]) <= 3 * v.LEVEL}
        free |= {q: original(q) for m, q in enumerate(pic.ids) if q not in ids and q not in pic.lines
                 and m not in pic.new and m not in gaps and abs(level[m] - level[k]) <= 3 * v.LEVEL
                 and (q not in pool or not is_plain(pool[q]))}
        close = {rolls.get(pic.at(m)[0]) for m, _ in pic.near[k] if pic.ids[m] not in ids}
        free = {q: path for q, path in free.items() if rolls.get(q) not in close}
        got = bridge(pic, k, free, level[k], say) if free else None
        if not got:
            say(f"  nothing carries line {pic.lines[i]} through row {pic.rows[k] + 1}, so it breaks there")
            gaps[k] = level[k]
            continue
        pic.new[k] = got
        spare.pop(got[0], None)
        if got[0] in slot:
            gaps[slot[got[0]]] = level[slot[got[0]]]
    here = [i for i in inside if slot[i] not in gaps] + [i for i, _ in pic.new.values()]
    stock(project, gaps, here, pages, say=say,
          show=lambda have, of, n: say(f"  {have} of {of} gaps can be filled; looking for more, at most {n} searches"))
    spare = spares(project, set(here))
    rolls = {i: m.frame.roll for i, m in read_pool(project.pool).items()}
    crops = {i: load(original(i)) for i in spare}
    for k, (i, q) in fill(pic, gaps, spare, crops, rolls).items():
        pic.new[k] = i, crops[i].rotate(90 * q)
    for k in gaps:
        if k not in pic.new:
            left.append(pic.ids[k])
    moved = {pic.new[k][0] for k in pic.new} & {pic.ids[k] for k in gaps if k not in pic.new}
    if moved:
        raise ValueError(f"no photo to put where {', '.join(moved)} was; run it again to search for more")
    save(pic)
    return [(pic.ids[k], i, k) for k, (i, _) in sorted(pic.new.items())], left


def save(pic):
    """Write the new photos, then draw the print again."""
    for i, image in pic.new.values():
        image.save(pic.path(i))
    now = [pic.at(k)[0] for k in range(len(pic.ids))]
    assert len(set(now)) == len(now)
    lines = {now[k]: pic.lines[i] for k, i in enumerate(pic.ids) if i in pic.lines}
    art = draw([pic.path(i) for i in now], TILE, edge=pic.where["edge"])
    out, dpi = pic.project.out, pic.where["dpi"]
    art.save(out / "vertical.png", dpi=(dpi, dpi))
    where = {**pic.where, "frames": now, "lines": lines}
    (out / "vertical.json").write_text(json.dumps(where, indent=1) + "\n")
    for i in set(pic.ids) - set(now):
        pic.path(i).unlink(missing_ok=True)
    chart(pic.project)


def chart(project):
    """Draw the map of the lines and write their table again, from the picture as it stands."""
    pic, path = Picture(project), project.out / "vertical.csv"
    zoom = {}  # not known for photos put on a line later
    if path.exists():
        with open(path, newline="") as f:
            zoom = {r["entity_id"]: r["zoom"] for r in csv.DictReader(f)}
    ways = {n: pic.way(n) for n in sorted(set(pic.lines.values()))}
    on = pic.carried(ways)
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["line", "row", "entity_id", "zoom", "brightness", "x_in", "x_out"])
        for n, k in on:
            i, image = pic.at(k)
            start, end = pic.ends(k, ways[n])
            out.writerow([n, pic.rows[k] + 1, i, zoom.get(i, ""), round(brightness(image), 1),
                          round(start[0]), round(end[0])])
    courses = [v.course(lying(pic.at(k)[1], ways[n]), pic.boxes[k], ways[n]) for n, k in on]
    with Image.open(project.out / "vertical.png") as art:
        v.guide(art.convert("L"), pic.side, courses).save(project.out / "vertical-guide.png")
