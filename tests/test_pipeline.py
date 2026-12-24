import json

import numpy as np
import pytest
from PIL import Image

from antarctica import cli, earthexplorer as ee
from antarctica.circle import MARGIN, arrange, disc_rows, draw, slots
from antarctica.crop import brightness, crop_frame, find_frame
from antarctica.mask import KINDS, apply_mask, settings, steps
from antarctica.project import Frame, Project, read_frames, write_frames
from antarctica.select import pick_even

# Copied from a live results page, December 2026. Note the capitals in the attributes.
ROW = """<tr id="resultRow_5e83d8ba165cbcc3_{id}" data-scene-id="5e83d8ba165cbcc3_{id}"
                data-orderingId="{id}" data-entityId="{id}"
                data-displayId="{id}" data-collectionId="5e83d8ba165cbcc3"
                data-result-index="0" data-corner-points="">
    <td class="resultRowBrowse">
                    <a class="metadata" data-url="/scene/metadata/full/5e83d8ba165cbcc3/{id}/" role="button" tabindex=0>
                <img class="{id}" src="https://ims.cr.usgs.gov/thumbnail/aircraft/roll/{id}.jpg" alt="Browse thumbnail image of {id}" title='Show Browse and Metadata' />
            </a>
            </td>
    <td class="resultRowContent" nowrap="nowrap">
        <ul>
                            <li><strong>Entity ID: </strong>{id}</li>
                            <li><strong>Coordinates: </strong>{where}</li>
                            <li><strong>Acquisition Date: </strong>2000-02-04</li>
                            <li><strong>Scale: </strong>70000</li>
        </ul></td></tr>"""


def scan(value=150):
    """A preview-shaped image: bright photo, black film border, white caption strip."""
    a = np.zeros((723, 800), np.uint8)
    a[37:672, 103:746] = value
    a[688:] = 255
    return Image.fromarray(a)


# --- finding frames

def test_parse_results():
    html = ROW.format(id="ARCA325300V0001", where="0 , 0") + ROW.format(
        id="ARCA440233R0015", where="-79.558622 , 156.657372")
    a, b = ee.parse_results(html)
    assert a == Frame("ARCA325300V0001", "2000-02-04", "",
                      "https://ims.cr.usgs.gov/browse/aircraft/roll/ARCA325300V0001.jpg")
    assert b.coordinates == "-79.558622, 156.657372"
    assert ee.is_vertical(a) and not ee.is_vertical(b)


def test_parse_results_ignores_unsafe_ids():
    assert ee.parse_results(ROW.format(id="../../etc", where="0 , 0")) == []


def test_download_only_from_usgs():
    with pytest.raises(ValueError):
        ee.download(Frame("ARCA325300V0001", preview_url="https://example.com/a.jpg"))


def test_pick_even_fills_the_missing_tone():
    frames = [(b, 0.5, Frame(f"ARCA0000000{i}")) for i, b in enumerate([200, 201, 202, 5])]
    assert pick_even(frames, existing=[200] * 5, count=1)[0][0] == 5


def test_pick_even_prefers_interesting():
    frames = [(200, score, Frame(f"ARCA0000000{i}")) for i, score in enumerate([0.2, 0.9, 0.5])]
    assert [c[1] for c in pick_even(frames, [], 2)] == [0.9, 0.5]


def test_manifest_round_trip(tmp_path):
    frames = [Frame("ARCA325300V0002", "1961-01-01", "-70.1, 20.5", "https://x/y.jpg"),
              Frame("ARCA325300V0001")]
    write_frames(tmp_path / "f.csv", frames)
    assert set(read_frames(tmp_path / "f.csv")) == set(frames)


# --- crop

def test_crop_removes_border():
    im = scan()
    for found, true in zip(find_frame(im), (103, 37, 746, 672)):
        assert abs(found - true) <= 3
    out = crop_frame(im)
    assert np.asarray(out).min() == 150 and abs(out.width - out.height) <= 1


def test_crop_of_a_black_photo_uses_the_usual_position():
    out = crop_frame(scan(4))
    assert brightness(out) == 4 and out.width > 450


# --- circle

@pytest.mark.parametrize("n", [1, 2, 7, 100, 333, 1000])
def test_disc_rows(n):
    rows = disc_rows(n)
    assert sum(rows) == n and min(rows) >= 1


def test_even_rows_do_not_stretch_photos():
    for n in (315, 1257):
        assert sum(disc_rows(n, "even")) == n
        width = lambda edge: max(w for _, _, w, _ in slots(n, 540, edge)[1])
        assert width("even") < 540 * 1.15 < 540 * 1.35 < width("smooth")


def test_smooth_rows_stay_as_they_were():
    """The first print was laid out with these: changing them would move its photos."""
    assert disc_rows(315) == [6, 11, 13, 15, 17, 18, 19, 19, 20, 20,
                              20, 20, 19, 19, 18, 17, 15, 13, 10, 6]


@pytest.mark.parametrize("edge", ["smooth", "even", "stepped"])
def test_circle_runs_light_to_dark(tmp_path, edge):
    items = []
    for i in range(60):
        path = tmp_path / f"{i}.png"
        Image.new("L", (40, 40), 240 - i * 4).save(path)
        items.append((240 - i * 4, path))
    a = np.asarray(draw(arrange(items), tile=40, edge=edge))
    mid = a[:, a.shape[1] // 2]
    pad = np.flatnonzero(mid < 255)
    assert a[0, 0] == 255 and mid[pad[3]] > 200 and mid[pad[-4]] < 40


@pytest.mark.parametrize("edge", ["smooth", "even", "stepped"])
def test_slots_match_rows(edge):
    side, boxes = slots(100, 50, edge)
    assert len(boxes) == 100
    assert all(x >= 0 and x + w <= side and y >= 0 and y + h <= side for x, y, w, h in boxes)


# --- mask

def test_ring_steps_shrink_and_stay_in_reach():
    s = settings({"count": 10, "taper": 5})
    out = steps(s)
    assert out[0][2] / out[-1][2] == pytest.approx(5)
    assert out[0][0] > s["center"] and out[-1][1] < s["reach"]


@pytest.mark.parametrize("kind", KINDS)
def test_mask_stays_inside_the_circle(kind):
    art = Image.new("L", (580, 580), 100)
    a = np.asarray(apply_mask(art, {"kind": kind, "reach": 2}))
    y, x = np.mgrid[:580, :580] - 289.5
    outside = np.hypot(x, y) > 580 / (1 + 2 * MARGIN) / 2 + 3
    assert (a[outside] == 100).all()
    assert a[290, 290] == 255  # solid center


def test_mask_invert_and_strength():
    art = Image.new("L", (580, 580), 100)
    assert np.asarray(apply_mask(art, {"invert": True}))[290, 290] == 100
    assert np.asarray(apply_mask(art, {"strength": 0})).max() == 100


def test_mask_rejects_typos():
    with pytest.raises(ValueError):
        settings({"cuont": 3})


# --- whole thing

def test_build_mask_and_reject(tmp_path):
    project = Project(tmp_path)
    project.originals.mkdir(parents=True)
    ids = [f"ARCA00000{i}V0001" for i in range(6)]
    write_frames(project.manifest, [Frame(i) for i in ids])
    for n, i in enumerate(ids):
        scan(40 + 35 * n).save(project.originals / f"{i}.png")
    root = ["--root", str(tmp_path)]
    cli.main([*root, "build", "--tile", "60"])
    cli.main([*root, "mask", json.dumps({"kind": "rays"})])
    cli.main([*root, "sheet"])
    assert Image.open(project.out / "circle.png").size == Image.open(project.out / "masked.png").size
    cli.main([*root, "reject", ids[0]])
    assert len(project.images()) == 5
    assert [f.entity_id for f in read_frames(project.rejects)] == [ids[0]]
