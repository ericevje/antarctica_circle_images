"""Blurry photos are told apart, and flagged ones are replaced without moving the rest."""

import csv
import json

import numpy as np
import pytest
from PIL import Image, ImageFilter

from antarctica import gather, mend, qa
from antarctica import vertical as v
from antarctica.checks import detail
from antarctica.pool import BLURRY, Measured, is_plain, read_pool, write_pool
from antarctica.interest import Look
from antarctica.project import Project, read_frames, write_frames
from test_replace import frame


def ground(level, seed=0, size=540):
    rng = np.random.default_rng(seed)
    a = np.asarray(Image.fromarray(rng.normal(0, 25, (90, 90)).astype(np.float32)).resize((size, size), Image.BICUBIC))
    return Image.fromarray((level + a - a.mean()).clip(0, 255).astype(np.uint8))


def test_blurry_photos_have_no_fine_detail():
    im = ground(150)
    soft = im.filter(ImageFilter.GaussianBlur(9))
    assert detail(im) > BLURRY > detail(soft)
    half = im.copy()
    half.paste(soft.crop((0, 0, 540, 270)), (0, 0))
    assert detail(half) > BLURRY  # one sharp part is enough
    look = Look(1, 3, 0.3)
    assert is_plain(Measured(frame(1), 150, 12, "", look, detail(soft)))
    assert not is_plain(Measured(frame(1), 150, 12, "", look, detail(im)))
    assert not is_plain(Measured(frame(1), 150, 12, "", look))  # not known yet


def test_detail_is_remembered(tmp_path):
    f = frame(1)
    write_pool(tmp_path / "p.csv", {f.entity_id: Measured(f, 9, 9, "", Look(1, 2, 3), 2.345)})
    assert read_pool(tmp_path / "p.csv")[f.entity_id].detail in (2.34, 2.35)


@pytest.fixture
def lined(tmp_path):
    """A small finished circle with a straight-down line through three rows, and spare photos."""
    p = Project(tmp_path)
    for d in (p.out / "tiles", p.originals, p.candidates):
        d.mkdir(parents=True)
    from antarctica.circle import disc_rows, draw, slots
    side, places = slots(20, 540, "even")
    rows = [r for r, n in enumerate(disc_rows(20, "even")) for _ in range(n)]
    pool, ids, lines = {}, [], {}
    boxes = [v.Box(r, x + w / 2 - side / 2, w) for r, (x, _, w, _) in zip(rows, places)]
    for k, r in enumerate(rows):
        f = frame(k)
        im = ground(200 - 30 * r, k)
        ids.append(f.entity_id)
        im.save(p.originals / f"{f.entity_id}.png")
        im.save(p.out / "tiles" / f"{f.entity_id}.png")
        pool[f.entity_id] = Measured(f, 200 - 30 * r, 12, "", Look(1, 3, 0.3), 9)
    write_frames(p.manifest, [m.frame for m in pool.values()])
    for n in range(12):
        f = frame(100 + n, f"spare{n}")
        ground(200 - 10 * n, 100 + n).save(p.candidates / f"{f.entity_id}.png")
        pool[f.entity_id] = Measured(f, 200 - 10 * n, 12, "", Look(1, 3, 0.3), 9)
    write_pool(p.pool, pool)
    draw([p.out / "tiles" / f"{i}.png" for i in ids], 540, edge="even").save(p.out / "vertical.png")
    (p.out / "vertical.json").write_text(json.dumps(
        {"tile": 540, "edge": "even", "dpi": 600, "frames": ids, "lines": lines}))
    return p, ids, boxes


@pytest.fixture(autouse=True)
def any_file(monkeypatch):
    """Test photos are bare crops, saved as .png."""
    def load(path):
        return Image.open(path.with_suffix(".png")).convert("L")
    monkeypatch.setattr(mend, "load", load)
    monkeypatch.setattr(gather, "photo_search", lambda *a: pytest.fail("tried to search the archive"))


def test_only_flagged_photos_change(lined, monkeypatch):
    p, ids, _ = lined
    for f in [*p.originals.glob("*.png"), *p.candidates.glob("*.png")]:
        f.with_suffix(".jpg").write_bytes(b"")
    check = qa.Check(p)
    for k in range(20):
        check.mark(k, "flag" if k in (5, 9) else "good")
    before = np.asarray(Image.open(p.out / "vertical.png"))
    done, left = mend.mend(p, say=lambda s: None, pages=0)
    assert left == [] and [(old, k) for old, _, k in done] == [(ids[5], 5), (ids[9], 9)]
    after = qa.Check(p)
    states = after.state()["photos"]
    assert [s["verdict"] for s in states] == ["" if k in (5, 9) else "good" for k in range(20)]
    a = np.asarray(Image.open(p.out / "vertical.png")).copy()
    assert a.shape == before.shape and (a != before).any()
    for k in (5, 9):
        x, y, w, h = after.boxes[k]
        part = np.s_[after.pad + y : after.pad + y + h, after.pad + x : after.pad + x + w]
        assert abs(a[part].mean() - before[part].mean()) < mend.NEAR[0] + 2
        a[part] = before[part]
    assert (a == before).all()  # nothing else moved
    assert {ids[5], ids[9]} <= {f.entity_id for f in read_frames(p.rejects)}  # never offered again
    assert not (p.out / "tiles" / f"{ids[5]}.png").exists()


def test_gaps_without_a_match_are_left_alone(lined):
    p, ids, _ = lined
    write_pool(p.pool, {i: m for i, m in read_pool(p.pool).items() if i in ids})
    before = (p.out / "vertical.json").read_text()
    for f in p.originals.glob("*.png"):
        f.with_suffix(".jpg").write_bytes(b"")
    done, left = mend.mend(p, [ids[4]], say=lambda s: None, pages=0)
    assert done == [] and left == [ids[4]]
    assert json.loads((p.out / "vertical.json").read_text())["frames"] == json.loads(before)["frames"]


def test_a_far_off_spare_is_not_used(lined):
    p, ids, _ = lined
    for f in [*p.originals.glob("*.png"), *p.candidates.glob("*.png")]:
        f.with_suffix(".jpg").write_bytes(b"")
    pool = read_pool(p.pool)
    level = pool[ids[4]].brightness
    write_pool(p.pool, {i: m for i, m in pool.items() if i in ids or abs(m.brightness - level) > mend.CLOSE})
    assert mend.mend(p, [ids[4]], say=lambda s: None, pages=0) == ([], [ids[4]])


def test_map_leaves_a_gap_where_a_line_breaks(lined, monkeypatch):
    p, ids, _ = lined
    where = json.loads((p.out / "vertical.json").read_text())
    rows = mend.Picture(p).rows
    on = [rows.index(r) for r in range(rows[-1] + 1)]
    where |= {"lines": {ids[k]: 1 for k in on}, "ways": [v.CW]}
    (p.out / "vertical.json").write_text(json.dumps(where))
    monkeypatch.setattr(mend.Picture, "ends", lambda self, k, way: [(0, 0, 0, 0) if k != on[2] else (300, 0, 0, 0)] * 2)
    monkeypatch.setattr(v, "holds", lambda a, b: abs(a[0] - b[0]) < 10)
    mend.chart(p)
    with open(p.out / "vertical.csv", newline="") as f:
        assert [int(r["row"]) - 1 for r in csv.DictReader(f)] == [0, 1, 3, 4]
    assert Image.open(p.out / "vertical-guide.png").size == (2400, 2400)


def test_needs_something_flagged(lined):
    with pytest.raises(ValueError, match="flagged"):
        mend.mend(lined[0])
