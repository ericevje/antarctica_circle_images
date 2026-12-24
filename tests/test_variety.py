"""Bad film edges are caught, and look-alikes are limited and kept apart."""

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from antarctica import earthexplorer as ee
from antarctica.apart import likeness, signature, spread, touching
from antarctica.build import build, read_layout
from antarctica.checks import film_text, is_vignetted, problem, shows_border
from antarctica.circle import slots
from antarctica.crop import crop_frame, load_grey
from antarctica.gather import ready, spoiled, usable, weed
from antarctica.pool import Measured, read_pool, write_pool
from antarctica.project import Project, read_frames, write_frames
from antarctica.select import PER_ROLL, pick_even
from test_replace import frame, scan


def water(level=8):
    y, x = np.mgrid[:540, :540] / 540
    return Image.fromarray((level + 10 * x + 6 * y).astype(np.uint8))


@pytest.mark.parametrize("ground", [8, 170])
@pytest.mark.parametrize("turn", [0, 90, 180])
def test_film_text_is_found(ground, turn):
    im = water(ground)
    ImageDraw.Draw(im).text((4, 526), "1-7-56 VICTORIA LAND H11,500 FL154.69MM TMA-437", fill=235, font_size=9)
    im = im.rotate(turn)
    assert film_text(im) >= 12 and problem(im) == "border"
    assert film_text(water(ground)) < 5


def test_pack_ice_is_not_film_text():
    ice, rng = water(), np.random.default_rng(0)
    d = ImageDraw.Draw(ice)
    for x, y in rng.integers(0, 540, (2500, 2)):
        d.ellipse((x, y, x + 5, y + 5), fill=220)
    assert film_text(ice) < 12


def test_a_black_border_shows_on_black_water():
    im = water(12)
    assert not shows_border(im)
    im.paste(0, (0, 0, 14, 540))
    assert shows_border(im)


def shaded(level, rings, scenery=0):
    """Snow at `level`, with shading that depends on the distance from the middle."""
    y, x = np.mgrid[-1:1:540j, -1:1:540j]
    a = level + rings(x * x + y * y) + np.random.default_rng(0).normal(0, 3, (540, 540))
    if scenery:
        bumps = np.random.default_rng(1).normal(0, scenery, (12, 12)).astype(np.float32)
        a += np.asarray(Image.fromarray(bumps).resize((540, 540), Image.BICUBIC))
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


FALLOFF, BULLSEYE = lambda r: -20 * r, lambda r: 50 * r - 32 * r * r


@pytest.mark.parametrize("rings", [FALLOFF, BULLSEYE])
def test_lens_shading_is_found(rings):
    im = shaded(200, rings)
    assert is_vignetted(im) and problem(im) == "vignette"
    ImageDraw.Draw(im).polygon([(540, 0), (540, 190), (400, 90), (380, 0)], fill=40)
    assert is_vignetted(im)  # a peak in one corner doesn't hide it


def test_a_bullseye_off_center_is_found():
    y, x = np.mgrid[-1:1:540j, -1:1:540j]
    r = (x - 0.12) ** 2 + (y + 0.12) ** 2
    assert is_vignetted(Image.fromarray((200 + BULLSEYE(r)).clip(0, 255).astype(np.uint8)))


def test_photos_that_are_not_mostly_shading_pass():
    assert not is_vignetted(shaded(200, lambda r: 0))
    assert not is_vignetted(shaded(150, FALLOFF, scenery=40))  # shaded, but plenty to see
    assert not is_vignetted(shaded(20, lambda r: -8 * r))  # too dark for it to show
    slope = np.tile(np.linspace(100, 200, 540).astype(np.uint8), (540, 1))
    assert not is_vignetted(Image.fromarray(slope))  # light from one side
    coast = Image.new("L", (540, 540), 210)
    coast.paste(60, (0, 300, 540, 540))
    assert not is_vignetted(coast)


def pool_of(*rows):
    return {f.entity_id: Measured(f, b, 12, why) for f, b, why in rows}


def test_a_roll_with_two_bad_edges_is_dropped(tmp_path):
    p = Project(tmp_path)
    write_pool(p.pool, pool_of((frame(1, "bad"), 9, "border"), (frame(2, "bad"), 9, "border"),
                               (frame(3, "bad"), 9, ""), (frame(4, "ok"), 9, "border"), (frame(5, "ok"), 9, "")))
    assert spoiled(read_pool(p.pool)) == {"bad"}
    assert [m.frame for m in usable(p)] == [frame(5, "ok")]


def test_rolls_are_limited():
    many = [(100 + n, 0.9, frame(n, "a")) for n in range(20)] + [(100, 0.1, frame(50 + n, f"r{n}")) for n in range(9)]
    picked = pick_even(many, [], 15)
    assert sum(f.roll == "a" for _, _, f in picked) == PER_ROLL and len(picked) == 15
    assert not [f for _, _, f in pick_even(many, [], 9, ["a"] * PER_ROLL) if f.roll == "a"]


def test_offer_counts_only_what_fits(tmp_path):
    p = Project(tmp_path)
    write_frames(p.manifest, [frame(90, "a"), frame(91, "a")])
    write_pool(p.pool, pool_of(*((frame(n, "a"), 9, "") for n in range(20)), (frame(50, "b"), 9, "")))
    assert sum(ready(p, None).values()) == PER_ROLL - 2 + 1


def test_weed_takes_out_bad_and_surplus_photos(tmp_path):
    p = Project(tmp_path)
    p.originals.mkdir(parents=True)
    frames = [frame(n, "a") for n in range(9)] + [frame(20, "b")]
    for f in frames:
        (p.originals / f"{f.entity_id}.jpg").write_bytes(scan(120, int(f.entity_id[4:10])))
    blank = io.BytesIO()
    Image.new("L", (800, 723)).save(blank, "JPEG")
    (p.originals / f"{frame(20).entity_id}.jpg").write_bytes(blank.getvalue())
    write_frames(p.manifest, frames)
    assert weed(p, say=lambda s: None) == 4
    left = [f.entity_id for f in read_frames(p.manifest)]
    assert len(left) == PER_ROLL and {x.stem for x in p.images()} == set(left)
    assert (p.rejected / f"{frame(20).entity_id}.jpg").exists()  # moved, not deleted
    assert len(list(p.candidates.glob("*.jpg"))) == 3
    assert read_pool(p.pool)[frame(20).entity_id].problem == "blank"
    assert weed(p, say=lambda s: None) == 0


def test_pages_are_sampled_at_random(monkeypatch):
    monkeypatch.setattr(ee, "PAUSE", 0)
    monkeypatch.setattr(ee, "search_page", lambda page: [frame(n) for n in range(100)])
    seen = [[int(f.entity_id[4:10]) for f in ee.random_frames(1, 3, set())] for _ in range(30)]
    assert all(a <= 33 <= b <= 66 <= c for a, b, c in seen)  # one from each third
    assert len({tuple(s) for s in seen}) > 20


def test_look_alikes_are_recognized():
    look = lambda v, s: signature(crop_frame(load_grey(io.BytesIO(scan(v, s)))))
    a, b = (look(v, s) for v, s in ((100, 1), (160, 1)))
    c = look(100, 2)
    got = likeness([a, b, c, c], ["w", "x", "y", "y"])
    assert got[0, 1] > 0.5 and got[0, 2] < 0.1 and got[2, 3] == 1 and (np.diag(got) == 0).all()


def test_spread_keeps_rolls_apart_and_rows_intact():
    _, boxes = slots(200, 40, "even")
    rolls = [k // 4 for k in range(200)]  # each roll starts out as four in a line
    alike = np.equal.outer(rolls, rolls) * 1.0
    np.fill_diagonal(alike, 0)
    order = spread(boxes, 40, alike)
    assert sorted(order) == list(range(200))
    assert all(boxes[k][1] == boxes[o][1] for k, o in enumerate(order))
    pairs = touching(boxes, 40)
    assert sum(rolls[k] == rolls[m] for k, m in pairs) >= 100
    assert sum(rolls[order[k]] == rolls[order[m]] for k, m in pairs) <= 3


def test_apart_is_remembered(tmp_path):
    p = Project(tmp_path)
    p.originals.mkdir(parents=True)
    frames = [frame(n, f"r{n // 3}") for n in range(24)]
    for n, f in enumerate(frames):
        (p.originals / f"{f.entity_id}.jpg").write_bytes(scan(40 + 8 * n, n))
    write_frames(p.manifest, frames)
    build(p, tile=40, order="apart", edge="even")
    first = read_layout(p)["frames"]
    build(p)
    assert read_layout(p)["frames"] == first and set(first) == {f.entity_id for f in frames}
