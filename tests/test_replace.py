"""Replacing frames, with a stand-in for USGS so nothing touches the network."""

import http.client
import io
import json
import threading
import time
from collections import Counter

import numpy as np
import pytest
from PIL import Image, ImageDraw

from antarctica import cli, earthexplorer as ee
from antarctica.build import build, read_layout
from antarctica.checks import problem
from antarctica.crop import crop_frame, load_grey, texture
from antarctica.interest import Look, look, rate
from antarctica.picker import serve
from antarctica.pool import Measured, read_pool, write_pool
from antarctica.project import Frame, Project, read_frames, write_frames
from antarctica.replace import cost, find, refine, swap


def scan(value, seed=0):
    """Preview-shaped scan of gentle texture around `value`."""
    rng = np.random.default_rng(seed)
    coarse = Image.fromarray(rng.integers(0, 60, (12, 12), dtype=np.uint8)).resize((643, 635), Image.BICUBIC)
    photo = np.asarray(coarse).astype(float)
    fine = rng.normal(0, 8, (215, 215)).repeat(3, 0).repeat(3, 1)  # or it would look blurry
    photo += fine[: photo.shape[0], : photo.shape[1]]
    a = np.zeros((723, 800), np.uint8)
    a[37:672, 103:746] = (photo - photo.mean() + value).clip(0, 255)
    a[688:] = 255
    out = io.BytesIO()
    Image.fromarray(a).save(out, "JPEG", quality=95)
    return out.getvalue()


def frame(i, roll="roll"):
    return Frame(f"ARCA{i:06d}V0001", "1961-01-01", "",
                 f"https://ims.cr.usgs.gov/browse/{roll}/{i}.jpg")


@pytest.fixture
def project(tmp_path):
    """Twelve photos, brightness 30 to 228."""
    p = Project(tmp_path)
    p.originals.mkdir(parents=True)
    frames = [frame(i) for i in range(12)]
    for i, f in enumerate(frames):
        (p.originals / f"{f.entity_id}.jpg").write_bytes(scan(30 + 18 * i, i))
    write_frames(p.manifest, frames)
    build(p, tile=40)
    return p


@pytest.fixture
def archive(monkeypatch):
    """New frames 100..., whose brightness is given by the test."""
    levels, downloads = {}, []

    def download(f):
        downloads.append(f.entity_id)
        return scan(levels[f.entity_id], int(f.entity_id[4:10]))

    def random_frames(pages, per_page, skip, rng=None):
        new = [frame(int(i[4:10]), f"r{i}") for i in levels if i not in skip]
        yield from new[:per_page]

    monkeypatch.setattr(ee, "PAUSE", 0)
    monkeypatch.delenv("USGS_M2M_TOKEN", raising=False)
    monkeypatch.setattr(ee, "download", download)
    monkeypatch.setattr(ee, "random_frames", random_frames)
    return lambda *values: (levels.update({frame(100 + n).entity_id: v for n, v in enumerate(values)}),
                            downloads)[1]


def test_find_matches_brightness_and_remembers_the_rest(project, archive):
    archive(220, 121, 60, 125)
    old = frame(5).entity_id  # brightness 120
    found = find(project, [old], options=2)[old]
    assert [m.frame.entity_id for m in found] == [frame(101).entity_id, frame(103).entity_id]
    assert len(read_pool(project.pool)) == 4  # the misses are kept for next time


def test_find_uses_the_pool_first(project, archive):
    downloads = archive(200, 120, 40)
    pooled = frame(101, "other")
    write_pool(project.pool, {pooled.entity_id: Measured(pooled, 120, 12)})
    old = frame(5).entity_id
    assert find(project, [old], options=1)[old][0].frame == pooled
    assert downloads == [pooled.entity_id]


def test_interest_breaks_near_ties():
    busy, plain = Measured(frame(1, "a"), 116, 50), Measured(frame(2, "b"), 120, 5)
    assert cost(120, busy, Counter(), 0.9) < cost(120, plain, Counter(), 0.1)


def test_lens_shading_is_not_texture():
    y, x = np.mgrid[-1:1:540j, -1:1:540j]
    bullseye = Image.fromarray((235 - 30 * (x**2 + y**2)).astype(np.uint8))
    assert texture(bullseye) < 1
    assert texture(crop_frame(load_grey(io.BytesIO(scan(150))))) > 5


def ground(kind):
    """Three photos of the same brightness: empty, evenly rippled, and a coastline."""
    y, x = np.mgrid[:540, :540]
    a = {"empty": np.full((540, 540), 128.0),
         "ripples": 128 + 25 * np.sin(x / 2.5),
         "coast": np.where(y > 270 + 60 * np.sin(x / 50), 70.0, 186.0)}[kind]
    return Image.fromarray(a.astype(np.uint8))


def test_interest_prefers_a_coast_to_ripples_to_nothing():
    looks = {k: look(ground(k)) for k in ("empty", "ripples", "coast")}
    reference = [(128, v) for v in looks.values()]
    empty, ripples, coast = (rate(128, v, reference) for v in looks.values())
    assert empty < ripples < coast


def test_interest_compares_like_brightness():
    dark = [(10, Look(v, v, v)) for v in range(60)]
    light = [(200, Look(v + 100, v + 100, v + 100)) for v in range(60)]
    assert rate(10, Look(55, 55, 55), dark + light) > 0.9


def test_pool_keeps_looks(tmp_path):
    seen, thumb = Measured(frame(1), 9, 5, "", Look(1.5, 2.5, 3.5)), Measured(frame(2), 9, 5)
    write_pool(tmp_path / "p.csv", {m.frame.entity_id: m for m in (seen, thumb)})
    back = read_pool(tmp_path / "p.csv")
    assert back[frame(1).entity_id] == seen and back[frame(2).entity_id] == thumb


def test_refine_replaces_the_dullest(project, monkeypatch):
    flat = frame(5).entity_id
    a = np.zeros((723, 800), np.uint8)
    a[37:672, 103:746] = 120
    Image.fromarray(a).save(project.originals / f"{flat}.jpg")
    (project.cropped / f"{flat}.png").unlink()
    monkeypatch.setattr(ee, "PAUSE", 0)
    monkeypatch.setattr(ee, "download", lambda f: scan(121, 9))
    monkeypatch.setattr(ee, "random_frames", lambda *args: iter([frame(100, "new")]))
    (old, was, m, now), = refine(project, 1, options=1)
    assert old == flat and m.frame == frame(100, "new") and now > was
    assert flat in read_layout(project)["frames"]  # only suggests


def test_find_never_offers_one_photo_twice(project, archive):
    archive(120, 121, 122, 123)
    a, b = frame(5).entity_id, frame(6).entity_id
    found = find(project, [a, b], options=2, tolerance=25)
    offered = [m.frame.entity_id for ms in found.values() for m in ms]
    assert len(offered) == len(set(offered)) == 4


def test_find_skips_rejects_and_can_stop(project, archive):
    archive(120, 121)
    write_frames(project.rejects, [frame(100)])
    old = frame(5).entity_id
    assert [m.frame.entity_id for m in find(project, [old])[old]] == [frame(101).entity_id]
    assert find(project, [old], stop=lambda: True)[old] == []


def test_find_keeps_results_when_usgs_is_down(project, archive, monkeypatch):
    archive(120)
    pooled = frame(100)
    write_pool(project.pool, {pooled.entity_id: Measured(pooled, 120, 12)})

    def down(*args):
        raise OSError("no network")

    monkeypatch.setattr(ee, "random_frames", down)
    old, said = frame(5).entity_id, []
    assert len(find(project, [old], options=3, say=said.append)[old]) == 1
    assert "did not answer" in said[-1]


def test_find_gives_up_when_downloads_fail(project, archive, monkeypatch):
    frames = [frame(100 + n, f"r{n}") for n in range(20)]
    write_pool(project.pool, {f.entity_id: Measured(f, 120, 12) for f in frames})
    tries = []

    def down(f):
        tries.append(f)
        raise OSError("no network")

    monkeypatch.setattr(ee, "download", down)
    assert find(project, [frame(5).entity_id]) == {frame(5).entity_id: []}
    assert len(tries) == 3


def test_swap_moves_nothing_else(project, archive):
    archive(121)
    old, new = frame(5).entity_id, frame(100)
    before = read_layout(project)["frames"]
    swap(project, {old: new})
    build(project)
    after = read_layout(project)["frames"]
    assert after == [new.entity_id if i == old else i for i in before]
    assert {p.stem for p in project.images()} == set(after)
    assert [f.entity_id for f in read_frames(project.rejects)] == [old]

    was = frame(5)
    swap(project, {new.entity_id: was}, reject=False)  # undo
    assert read_layout(project)["frames"] == before and read_frames(project.rejects) == []


def test_swap_refuses_a_photo_already_there(project):
    with pytest.raises(ValueError):
        swap(project, {frame(5).entity_id: frame(6)})
    assert len(project.images()) == 12


def test_build_repeats_the_last_settings(project):
    first = Image.open(project.out / "circle.png").copy()
    build(project)
    assert first.tobytes() == Image.open(project.out / "circle.png").tobytes()
    assert read_layout(project)["tile"] == 40


def test_replace_command(project, archive):
    archive(121)
    root = ["--root", str(project.root)]
    old, new = frame(5).entity_id, frame(100).entity_id
    cli.main([*root, "replace", old, "--dry-run"])
    assert old in read_layout(project)["frames"]
    cli.main([*root, "replace", old])
    assert new in read_layout(project)["frames"]
    cli.main([*root, "replace", new, "--use", old])
    assert old in read_layout(project)["frames"]


def test_checks():
    slate = Image.new("L", (540, 540), 12)
    d = ImageDraw.Draw(slate)
    for n, line in enumerate(["START RUN 2", "TMA 1363", "EXPS 41-75", "3 FEB 65"]):
        d.text((90, 90 + 80 * n), line, fill=235, font_size=56)
    assert problem(slate) == "slate"
    leak = Image.new("L", (540, 540), 150)
    leak.paste(0, (520, 0, 540, 540))
    assert problem(leak) == "border"
    assert problem(crop_frame(load_grey(io.BytesIO(scan(150))))) == ""


def test_picker_server(project, archive):
    archive(121, 118)
    project.web.mkdir()
    (project.web / "picker.html").write_text("page")
    server = serve(project, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def ask(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        send = {"Content-Type": "application/json", **headers} if method == "POST" else headers
        c.request(method, path, json.dumps(body) if body is not None else None, send)
        r = c.getresponse()
        data = r.read()
        return r.status, json.loads(data) if "json" in r.headers["Content-Type"] else data

    old = frame(5).entity_id
    assert ask("GET", "/")[1] == b"page"
    state = ask("GET", "/state.json")[1]
    assert len(state["slots"]) == 12 and not state["can_undo"]
    assert ask("GET", "/circle.jpg")[1][:2] == b"\xff\xd8"

    assert ask("POST", "/search", {"ids": [old]})[0] == 200
    while (s := ask("GET", "/search.json")[1])["running"]:
        time.sleep(0.05)
    new = s["results"][old][0]["entity_id"]
    assert ask("GET", f"/photo/{new}.png")[0] == 200
    assert ask("POST", "/swap", {"pairs": {old: new}})[0] == 200
    state = ask("GET", "/state.json")[1]
    assert new in [x["id"] for x in state["slots"]] and state["can_undo"]
    assert ask("POST", "/undo", {})[0] == 200
    assert old in [x["id"] for x in ask("GET", "/state.json")[1]["slots"]]

    # other websites and odd names get nowhere
    assert ask("GET", "/state.json", Host="evil.example")[0] == 403
    assert ask("POST", "/undo", {}, **{"Content-Type": "text/plain"})[0] == 400
    assert ask("GET", "/photo/../../frames.csv")[0] == 404
    assert ask("POST", "/search", {"ids": ["../x"]})[0] == 400
    server.shutdown()
    server.server_close()


def test_sample_rechecks_photos_only_seen_as_thumbnails(project, archive, monkeypatch):
    archive(200, 120)
    bad, good = frame(100, "x"), frame(101, "y")
    write_pool(project.pool, {f.entity_id: Measured(f, b, 12) for f, b in ((bad, 200), (good, 120))})
    monkeypatch.setattr("antarctica.replace.problem", lambda crop: "slate" if np.mean(crop) > 160 else "")
    cli.main(["--root", str(project.root), "sample", "2", "--pages", "1"])
    ids = {f.entity_id for f in read_frames(project.manifest)}
    assert good.entity_id in ids and bad.entity_id not in ids
    assert read_pool(project.pool)[bad.entity_id].problem == "slate"
