"""Lines that run down the circle, using made-up coasts."""

import numpy as np
import pytest
from PIL import Image

from antarctica import vertical as v
from antarctica.build import build, read_layout
from antarctica.project import Frame, Project, write_frames
from test_lines import coast


def film(photo):
    out = Image.new("L", (800, 723))
    out.paste(photo, (103, 37))
    out.paste(255, (0, 688, 800, 723))
    return out


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    """Plain photos, light to dark, plus coasts of every brightness as candidates."""
    p = Project(tmp_path_factory.mktemp("vertical"))
    p.originals.mkdir(parents=True)
    p.candidates.mkdir(parents=True)
    rng = np.random.default_rng(3)
    frames = [Frame(f"ARCA{k:06d}V0001") for k in range(20)]
    for k, f in enumerate(frames):
        tone = 190 - 7 * k
        film(coast(light=tone, dark=tone, n=640, seed=k)).save(p.originals / f"{f.entity_id}.png")
    write_frames(p.manifest, frames)
    build(p, tile=540)
    for k in range(24):
        tone = 190 - 140 * k / 24
        im = coast(rng.uniform(-0.1, 0.1), rng.uniform(-0.2, 0.2), 90 * (k % 4), 640,
                   tone + 25, tone - 25, k, wave=0.015)
        film(im).save(p.candidates / f"ARCA9{k:05d}V0001.jpg", quality=95)
    before = {f: f.read_bytes() for f in p.root.rglob("*") if f.is_file() and p.out not in f.parents}
    before_steps, v.STEPS = v.STEPS, 1_000
    lengths, chance = v.experiment(p, count=1, say=lambda s: None)
    v.STEPS = before_steps
    return p, before, lengths, chance


def test_a_line_crosses_every_row_it_can(result):
    p, _, lengths, _ = result
    assert lengths == [3]  # 5 rows, but the round edge trims the first and last
    rows = (p.out / "vertical.csv").read_text().splitlines()[1:]
    assert [r.split(",")[1] for r in rows] == list("234")
    assert len({r.split(",")[2] for r in rows}) == 3


def test_the_gradient_holds(result):
    a = np.asarray(Image.open(result[0].out / "vertical.png")).astype(float)
    middle, pad = a.shape[1] // 2, round(2700 * 0.08)
    rows = [a[pad + r * 540 : pad + (r + 1) * 540, middle - 600 : middle + 600].mean() for r in range(5)]
    assert all(x > y for x, y in zip(rows, rows[1:]))


def test_the_progress_page_shows_the_lines(result):
    page = (result[0].out / "progress.html").read_text()
    assert "class='preview'" in page and "Done." in page


def test_a_sketch_shows_where_a_line_runs():
    side, places = v.slots(20, 540, "smooth")
    picture = v.sketch([(Image.new("L", (540, 540), 120), place) for place in places], side)
    assert picture.getpixel((500, 500)) == (120,) * 3 and picture.getpixel((2, 2)) == (255,) * 3
    x, _, w, _ = places[0]
    box = v.Box(2, 0.0, 540)
    image = Image.fromarray(np.repeat(np.array([200] * 270 + [60] * 270, np.uint8)[:, None], 540, 1))
    v.add_line(picture, [v.Placed(0, 0, 0.0, image, ())], v.CW, [box], side)
    a = np.asarray(picture).astype(int)
    red = (a[..., 0] - a[..., 1]) > 150
    ys, xs = np.nonzero(red)
    k = v.PREVIEW / side
    assert abs(xs.mean() - 500) < 4 and abs(ys.min() - 1080 * k) < 4 and abs(ys.max() - 1620 * k) < 4


def test_nothing_but_out_changes(result):
    p, before, *_ = result
    assert all(f.read_bytes() == data for f, data in before.items())
    assert len(read_layout(p)["frames"]) == 20


@pytest.mark.parametrize("way", [v.CW, v.CCW])
@pytest.mark.parametrize("turn", [0, 6, 90, 276])
def test_cuts_stay_inside_the_photo(way, turn):
    """A white photo on black: any black in the cut means it ran off the edge."""
    one = dict.fromkeys(v.NAMES, np.zeros(1))
    one |= {"angle": np.array([float(turn)]), "size": np.array([v.TILE / 2 / 1.25]),
            "cx": np.array([6.0]), "half": np.array([128.0])}
    low, high = v.slack(one, 560)
    assert low[0] < high[0]
    for cy in (low[0], high[0]):
        assert np.asarray(v.cut(Image.new("L", (512, 512), 255), one, 0, cy, 560)).min() == 255


def test_film_edges_are_not_lines(tmp_path, monkeypatch):
    straight, wavy = coast(0.05), coast(0.05, wave=0.015)
    monkeypatch.setattr(v, "problem", lambda crop: "")
    for im, found in ((straight, False), (wavy, True)):
        monkeypatch.setattr(v, "load", lambda path, im=im: im)
        assert bool([r for r in v.views("x") if r[0] == 0]) == found


def test_weaker_lines_are_allowed_at_the_ends_of_the_gradient():
    assert v.needed(5) == 5 and v.needed(250) == 5 and v.needed(128) == 12


def turns(left, right, top, bottom):
    """Edges of an evenly edged photo at each quarter turn, anticlockwise like PIL."""
    out = []
    for _ in range(4):
        out.append(tuple(np.full(v.STRIPS, float(t)) for t in (left, right, top, bottom)))
        left, right, top, bottom = top, bottom, right, left
    return out


def grid(rows, across):
    return [v.Box(r, 540 * (c - (across - 1) / 2), 540) for r in range(rows) for c in range(across)]


def test_edges_turn_with_the_photo():
    y, x = np.mgrid[:540, :540] / 540
    im = Image.fromarray((40 + 120 * x + 60 * y).astype(np.uint8))
    for q in range(4):
        got = v.edges(im.rotate(90 * q), 540)
        want = turns(*(e.mean() for e in v.edges(im, 540)))[q]
        assert [e.mean() for e in got] == pytest.approx([e.mean() for e in want], abs=2)
    assert v.edges(im, 540)[0][0] < v.edges(im, 540)[0][-1]  # listed top to bottom


def test_touching_finds_staggered_neighbors():
    boxes = [v.Box(0, 0, 540), v.Box(1, -270, 540), v.Box(1, 270, 540)]
    got = {(k, m): (beside, share) for k, m, beside, _, _, share in v.touching(boxes)}
    assert got == {(0, 1): (False, 0.5), (0, 2): (False, 0.5), (1, 2): (True, 1.0)}
    _, _, _, above, below, _ = v.touching(boxes)[0]  # left half of one, right half of the other
    assert above.max() < v.STRIPS / 2 <= below.min()


@pytest.mark.parametrize("seed", [0, 1])
def test_seat_solves_a_jigsaw(seed):
    """Cut a picture into tiles, mix and turn each row, and expect seams to vanish again."""
    rng = np.random.default_rng(seed)
    side, down = rng.uniform(0, 255, (3, 5)), rng.uniform(0, 255, (4, 4))
    boxes, rows = grid(3, 4), [r for r in range(3) for _ in range(4)]
    choices = []
    for r in range(3):
        row = []
        for c in rng.permutation(4):
            photo, q = turns(side[r, c], side[r, c + 1], down[r, c], down[r + 1, c]), rng.integers(4)
            row += photo[q:] + photo[:q]
        choices += [row] * 4
    seams = v.steps_at_seams(boxes, choices, set())
    total, order = min(v.seat(rows, set(), seams, n, 300_000) for n in range(3))
    assert total < 1
    for r in range(3):  # each photo used once, in its own row
        assert sorted(order[k] // 4 for k in range(4 * r, 4 * r + 4)) == [0, 1, 2, 3]


def test_photos_on_a_line_stay_put():
    boxes = grid(1, 3)
    line = turns(200, 40, 0, 0)[:1]
    others = turns(90, 40, 40, 40) + turns(200, 120, 120, 120)
    seams = v.steps_at_seams(boxes, [others, line, others], {1})
    total, order = v.seat([0, 0, 0], {1}, seams, 0, 3000)
    assert order[1] == 0 and total == 0
    assert v.steps_at_seams(boxes, [line] * 3, {0, 1, 2}) == []
    assert v.seat([0], {0}, []) == (0, [0])


def test_look_alikes_are_kept_apart():
    """Photos 0 and 1 match best side by side, but are nearly the same picture."""
    boxes = grid(1, 6)
    tones = [100, 100, 130, 160, 130, 160]
    sides = [[np.full(v.STRIPS, float(t))] * 4 for t in tones for _ in range(4)]
    seams = v.steps_at_seams(boxes, [sides] * 6, set())
    alike = np.zeros((6, 6))
    alike[0, 1] = alike[1, 0] = 200
    near = [[(m, 0.5) for m in (k - 1, k + 1) if 0 <= m < 6] for k in range(6)]
    where = lambda order: abs([c // 4 for c in order].index(0) - [c // 4 for c in order].index(1))
    assert where(v.seat([0] * 6, set(), seams, 0, 30_000)[1]) == 1
    total, order = v.seat([0] * 6, set(), seams, 0, 30_000, ([list(range(6))] * 6, alike.tolist(), near))
    assert where(order) > 1
    now = [c for c in order]
    assert total == pytest.approx(sum(t[now[k]][now[m]] for k, m, t in seams))  # none of it from crowding


def test_lines_avoid_rolls_used_close_by():
    s = v.Search.__new__(v.Search)
    s.near, s.taken, s.v = [{1, 2}, {0}, {0}], {1: 7}, {"roll": np.array([5, 6, 7])}
    assert s.rolls_near(0) == [7] and s.rolls_near(2) == []
    assert s.rolls_near(0, [(2, 1, 0.0)]) == [7, 6]


def test_rows_can_be_ignored():
    choices = [turns(0, 0, 0, 0)] * 4
    kinds = lambda down: len(v.steps_at_seams(grid(2, 2), choices, set(), down))
    assert kinds(1.0) == 4 and kinds(0) == 2


def test_sharpness_is_measured_in_the_picture():
    art = Image.new("L", (2160, 2160), 100)
    art.paste(160, (1080, 540, 2160, 1080))  # brighter right half of the second row
    got = v.sharpness(art, 2160, grid(4, 4), set())
    assert got[True, True] == got[False, True] == 0  # nothing is on a line
    assert got[True, False] > 0 and got[False, False] > 0
    calm = v.sharpness(Image.new("L", (2160, 2160), 100), 2160, grid(4, 4), {5})
    assert set(calm.values()) == {0}


def test_lanes_spread_the_lines():
    assert v.lanes(1, 1000) == [None]
    got = v.lanes(4, 1000)
    ends = sorted((x - far, x + far) for x, far in got)
    assert all(a[1] < b[0] for a, b in zip(ends, ends[1:])) and -500 < ends[0][0] and ends[-1][1] < 500
    assert abs(got[0][0]) < abs(got[-1][0])  # from the middle out
    s = v.Search.__new__(v.Search)
    s.radius, s.lane = 5400, (1000, 300)
    assert list(s.inside(9, np.array([0, 800, 1200, 1400]))) == [False, True, True, False]


def test_no_roll_goes_over_its_limit():
    roll = lambda i: i[0]
    rest = [f"a{n}" for n in range(6)] + [f"b{n}" for n in range(6)] + ["c0", "c1"]
    level = {i: 10.0 * n for n, i in enumerate(rest)} | {"b9": 50.0}
    on_line = {"b9": 50.0, "a8": 21.0, "a9": 33.0, "d1": 125.0}  # b9 was in the circle already
    left = v.trim(rest, on_line, 15, level, roll)
    together = [*left, *on_line]
    assert len(together) == 15 and max(sum(roll(i) == r for i in together) for r in "abcd") <= v.PER_ROLL
    assert "a2" not in left and "a3" not in left  # those nearest in brightness make room
    s = v.Search.__new__(v.Search)
    s.near, s.taken, s.v = [set()] * 9, {n: 3 for n in range(5)}, {"roll": np.array([3, 4])}
    assert s.rolls_near(8) == [] and s.rolls_near(8, [(7, 0, 0.0)]) == [3]


def test_strong_contrast_is_judged_within_a_row():
    flat, strong = Image.new("L", (90, 90), 90), Image.fromarray(np.tile([0, 255], (90, 45)).astype(np.uint8))
    strong = Image.fromarray(np.repeat([0, 255], 45)[None].repeat(90, 0).astype(np.uint8))
    got = v.contrast([flat, strong, strong, strong], [0, 0, 1, 1])
    assert got[1] > 0.9 and got[0] < -0.9 and abs(got[2:]).max() < 0.01


def test_a_fair_count_gives_no_photo_a_reason_to_be_at_the_rim():
    choices = [[tuple(np.full(v.STRIPS, float(t)) for _ in range(4)) for t in (90, 100, 110, 250)]] * 4
    for _, _, table in v.steps_at_seams(grid(2, 2), choices, set(), 1.0, True):
        t = np.array(table)
        assert np.abs(t.mean(0)).max() < 1e-3 and np.abs(t.mean(1)).max() < 1e-3
