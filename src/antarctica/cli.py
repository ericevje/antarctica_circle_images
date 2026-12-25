"""Command line for the whole pipeline. Run `antarctica --help`."""

import argparse
import csv
import functools
import http.server
import json
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from . import earthexplorer as ee
from . import qa, vertical
from .build import DEFAULTS, build, crops, interest, read_layout
from .circle import MARGIN
from .gather import choose, search
from .make import make
from .mend import mend
from .mask import apply_mask
from .picker import serve
from .project import Project, read_frames, write_frames
from .pool import read_pool
from .replace import find, known_frame, refine, swap
from .runs import experiment
from .scans import Session, address, credentials, dataset_name, find_scans, photo_search, save, saved


def cmd_fetch(project, a):
    project.originals.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in project.images()}
    todo = [f for f in read_frames(project.manifest) if f.entity_id not in have]
    print(f"{len(have)} photos here, {len(todo)} to download")
    failed = 0
    for i, frame in enumerate(todo, 1):
        try:
            (project.originals / f"{frame.entity_id}.jpg").write_bytes(ee.download(frame))
            print(f"  {i}/{len(todo)} {frame.entity_id}")
        except (OSError, ValueError) as e:
            failed += 1
            print(f"  {i}/{len(todo)} {frame.entity_id} failed: {e}")
        ee.rest()
    if failed:
        sys.exit(f"{failed} failed. Run fetch again to retry them.")


def cmd_sample(project, a):
    print(f"Looking through {a.pages} random pages.")
    try:
        with photo_search(project.root) as find:
            search(project, a.pages, a.per_page, find=find)
    except KeyboardInterrupt:
        print("Stopped. Choosing from what was found.")
    added = choose(project, a.count, a.darkest, a.brightest)
    print(f"Added {added}. Check them with `antarctica sheet` or `antarctica pick`.")


def cmd_make(project, a):
    """Find photos, build the circle, have it checked, and draw lines down it."""
    results = make(project, a.inches, a.dpi, a.pages, a.per_page, look=not a.no_qa, lines=a.lines, port=a.port)
    print(project.out / ("vertical.png" if any(what == "lines" for what, _, _ in results) else "circle.png"))
    for what, passed, detail in results:
        print(f"  {'ok    ' if passed else 'FAILED'} {what}: {detail}")
    if not all(passed for _, passed, _ in results):
        sys.exit("The circle did not pass its checks.")


def contact_sheet(photos, path, cell=220, cols=10):
    """photos: [(cropped file, label)]"""
    rows = -(-len(photos) // cols)
    sheet = Image.new("L", (cols * cell, rows * (cell + 20)), 255)
    d = ImageDraw.Draw(sheet)
    for n, (file, label) in enumerate(photos):
        x, y = n % cols * cell, n // cols * (cell + 20)
        with Image.open(file) as im:
            sheet.paste(ImageOps.fit(im, (cell - 6, cell - 6)), (x + 3, y + 3))
        d.text((x + 4, y + cell), label, fill=0)
    sheet.save(path)
    print(path)


def cmd_sheet(project, a):
    """Contact sheet of the photos, brightest first."""
    items = sorted(crops(project).values(), key=lambda t: -t[0])
    project.out.mkdir(exist_ok=True)
    contact_sheet([(p, f"{p.stem}  {b:.0f}") for b, p in items], project.out / "sheet.png")


def cmd_score(project, a):
    """Rank the circle's photos, and show them from most to least interesting."""
    items = crops(project, read_layout(project)["inset"])
    scores = interest(items)
    ranked = sorted(scores, key=scores.get, reverse=True)
    project.out.mkdir(exist_ok=True)
    with open(project.out / "interest.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["rank", "entity_id", "interest", "brightness"])
        out.writerows([n, i, round(scores[i], 3), round(items[i][0], 1)]
                      for n, i in enumerate(ranked, 1))
    contact_sheet([(items[i][1], f"{i}  {scores[i]:.2f}") for i in ranked],
                  project.out / "interest.png")
    print(f"Least interesting: {' '.join(ranked[:-11:-1])}")


def cmd_refine(project, a):
    better = refine(project, a.count, a.margin, options=a.options, tolerance=a.tolerance,
                    pages=a.pages, say=print)
    for old, was, m, now in better:
        print(f"  {old} {was:.2f} -> {m.frame.entity_id} {now:.2f}  "
              f"brightness {m.brightness:.0f}")
    if a.dry_run or not better:
        print(f"{len(better)} better photos found. Nothing changed.")
        return
    swap(project, {old: m.frame for old, _, m, _ in better})
    art, used, _ = build(project)
    report(art, project.out / "circle.png", used["dpi"])
    print(f"Replaced {len(better)} of the {a.count} least interesting.")


def cmd_reject(project, a):
    frames = {f.entity_id: f for f in read_frames(project.manifest)}
    unknown = [i for i in a.ids if i not in frames]
    if unknown:
        sys.exit(f"Not in frames.csv: {', '.join(unknown)}")
    project.rejected.mkdir(parents=True, exist_ok=True)
    out = {frames.pop(i) for i in a.ids}
    write_frames(project.rejects, set(read_frames(project.rejects)) | out)
    write_frames(project.manifest, frames.values())
    for p in project.images():
        if p.stem in a.ids:
            shutil.move(p, project.rejected / p.name)
    print(f"Rejected {len(out)}. {len(frames)} frames left.")


def cmd_build(project, a):
    art, used, items = build(project, a.recrop, **{k: getattr(a, k) for k in DEFAULTS})
    levels = [b for b, _ in items.values()]
    report(art, project.out / "circle.png", used["dpi"])
    print(f"{len(items)} frames, brightness {max(levels):.0f} to {min(levels):.0f}")


def cmd_replace(project, a):
    if a.use:
        if len(a.ids) != 1:
            sys.exit("--use replaces one photo at a time")
        pairs = {a.ids[0]: known_frame(project, a.use)}
    else:
        found = find(project, a.ids, a.options, a.tolerance, a.pages, say=print)
        pairs = {}
        for old, options in found.items():
            print(f"\n{old}")
            for n, m in enumerate(options):
                print(f"  {'->' if n == 0 else '  '} {m.frame.entity_id}  "
                      f"brightness {m.brightness:.0f}  {m.frame.acquired}")
            if options:
                pairs[old] = options[0].frame
            else:
                print("  nothing close enough; try more --pages or a wider --tolerance")
        print()
    if a.dry_run or not pairs:
        print("Nothing changed.")
        return
    swap(project, pairs)
    art, used, _ = build(project)
    report(art, project.out / "circle.png", used["dpi"])
    print(f"Replaced {len(pairs)}.")


def cmd_pick(project, a):
    with serve(project, a.port, options=a.options, tolerance=a.tolerance, pages=a.pages) as server:
        print(f"Picker: http://localhost:{a.port}  (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def cmd_qa(project, a):
    """Look at every photo of the finished print, at the size it prints."""
    print("Opening the print file")
    with qa.serve(project, a.port, a.picture) as server:
        print(f"Final check: http://localhost:{a.port}  (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def cmd_mend(project, a):
    """Replace the photos flagged in the final check of a circle with lines."""
    done, left = mend(project, a.ids, pages=a.pages)
    for old, new, _ in done:
        print(f"  {old} -> {new}")
    print(f"Replaced {len(done)}. Check just those with `antarctica qa`.")
    if left:
        sys.exit(f"Still to do: {', '.join(left)}")


def gigabytes(scans):
    unknown = sum(not s.size for s in scans)
    return f"{sum(s.size for s in scans) / 1e9:.2f} GB" + (f" + {unknown} of unknown size" if unknown else "")


def cmd_scans(project, a):
    """List the full scans USGS has of the circle's photos, and download them if asked."""
    ids = [f.entity_id for f in read_frames(project.manifest)]
    if not ids:
        sys.exit("No photos in frames.csv.")
    with Session(*credentials(project.root)) as session:
        found = find_scans(session, dataset_name(session), ids)
        products = {}
        for s in found:
            products.setdefault(s.product, []).append(s)
        print(f"{len({s.entity_id for s in found if s.available})} of {len(ids)} photos "
              "have something to download")
        for name, scans in sorted(products.items()):
            ready = [s for s in scans if s.available]
            print(f"  {name}: {len(ready)} photos, {gigabytes(ready)}"
                  + (f" ({len(scans) - len(ready)} more not available)" if len(ready) < len(scans) else ""))
        if not a.download:
            print("Nothing downloaded. Add --download to get them.")
            return

        names = [n for n in products if a.product.lower() in n.lower()]
        if len(names) != 1:
            sys.exit("Choose one kind of scan with --product and part of its name.")
        todo = [s for s in products[names[0]] if s.available and not saved(project, s)][: a.limit]
        print(f"Downloading {len(todo)} to {project.scans}, {gigabytes(todo)}")
        project.scans.mkdir(parents=True, exist_ok=True)
        if sum(s.size for s in todo) > 0.9 * shutil.disk_usage(project.scans).free:
            sys.exit("Not enough room on this disk. Use --limit to get fewer.")
        failed = in_a_row = 0
        for n, s in enumerate(todo, 1):
            try:
                save(address(session, s), project.scans / s.folder / s.entity_id)
                in_a_row = 0
                print(f"  {n}/{len(todo)} {s.entity_id}")
            except (OSError, ValueError) as e:
                failed, in_a_row = failed + 1, in_a_row + 1
                print(f"  {n}/{len(todo)} {s.entity_id} failed: {e}")
                if in_a_row == 3:
                    sys.exit("Three in a row failed, so stopping. Run it again to carry on.")
    if failed:
        sys.exit(f"{failed} failed. Run it again to retry them.")


def cmd_lines(project, a):
    """Experiment: rows of photos with one line running across them."""
    rolls = {i: m.frame.roll for i, m in read_pool(project.pool).items()}
    scores, chance = experiment(project, a.photos, a.rows, a.length, rolls)
    print(project.out / "lines.png")
    if max(scores) < 5 or max(scores) <= max(chance):
        sys.exit("The test did not pass: it needs 5 photos in a line, and more than chance gives.")


def cmd_vertical(project, a):
    """Experiment: lines that run down the circle, through the gradient."""
    lengths, chance = vertical.experiment(project, a.count, a.down)
    print(project.out / "vertical.png")
    if not lengths or max(lengths) < 5 or max(lengths) <= max(chance):
        sys.exit("The test did not pass: it needs 5 photos in a line, and more than chance gives.")


def cmd_mask(project, a):
    raw = a.settings
    if raw == "-":
        raw = sys.stdin.read()
    elif not raw.lstrip().startswith("{"):
        raw = Path(raw).read_text()
    out = Path(a.output) if a.output else project.out / "masked.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    art = apply_mask(open_circle(project), json.loads(raw))
    dpi = read_layout(project)["dpi"]
    art.save(out, dpi=(dpi, dpi))
    report(art, out, dpi)


def cmd_studio(project, a):
    art = open_circle(project)
    size = round(art.width / (1 + 2 * MARGIN))
    pad = (art.width - size) // 2
    disc = art.crop((pad, pad, pad + size, pad + size))
    disc.save(project.web / "disc-full.jpg", quality=90)
    disc.resize((1800, 1800), Image.LANCZOS).save(project.web / "disc.jpg", quality=88)
    if a.no_serve:
        return
    page = functools.partial(http.server.SimpleHTTPRequestHandler, directory=project.web)
    with http.server.ThreadingHTTPServer(("127.0.0.1", a.port), page) as server:
        print(f"Mask studio: http://localhost:{a.port}  (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def open_circle(project):
    path = project.out / "circle.png"
    if not path.exists():
        sys.exit("No out/circle.png yet. Run `antarctica build` first.")
    return Image.open(path)


def report(im, path, dpi):
    print(f"{path}\n{im.width} x {im.height} px, {im.width / dpi:.0f} in at {dpi} dpi")


def parser():
    ap = argparse.ArgumentParser(prog="antarctica", description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd(), help="project folder (default: here)")
    sub = ap.add_subparsers(required=True, metavar="command")

    def command(name, run, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(run=run)
        return p

    command("fetch", cmd_fetch, "download the photos listed in frames.csv")

    p = command("sample", cmd_sample, "find new photos and add them to frames.csv")
    p.add_argument("count", type=int, help="how many to add")
    p.add_argument("--pages", type=int, default=60, help="random archive pages to search")
    p.add_argument("--per-page", type=int, default=3, help="photos to try from each page")
    p.add_argument("--darkest", type=float, default=0, help="skip photos darker than this (0-255)")
    p.add_argument("--brightest", type=float, default=255, help="skip photos brighter than this")

    p = command("make", cmd_make, "make a circle of a given size from start to finish")
    p.add_argument("inches", type=float, help="width of the circle")
    p.add_argument("--dpi", type=int, default=300, help="print resolution")
    p.add_argument("--pages", type=int, default=1500, help="most archive pages to search")
    p.add_argument("--per-page", type=int, default=3,
                   help="photos to try from each page; fewer means more variety, but slower")
    p.add_argument("--no-qa", action="store_true", help="don't wait for someone to look at every photo")
    p.add_argument("--lines", type=int, help="lines to run down the circle (default: one per five rows; 0 for none)")
    p.add_argument("--port", type=int, default=8002, help="where to open the page for looking at photos")

    command("sheet", cmd_sheet, "make a contact sheet for spotting bad frames")

    p = command("reject", cmd_reject, "take frames out for good")
    p.add_argument("ids", nargs="+", metavar="ID")

    def search_options(p):
        p.add_argument("--options", type=int, default=4, help="choices to find for each photo")
        p.add_argument("--tolerance", type=float, default=10, help="allowed brightness difference")
        p.add_argument("--pages", type=int, default=40, help="most archive pages to search")

    p = command("pick", cmd_pick, "choose photos to replace, by clicking on the circle")
    p.add_argument("--port", type=int, default=8001)
    search_options(p)

    p = command("qa", cmd_qa, "check every photo of the finished print, at print size and twice that")
    p.add_argument("--port", type=int, default=8002)
    p.add_argument("--picture", choices=qa.PICTURES,
                   help="which file in out/ to check (default: vertical.png if there is one, or circle.png)")

    p = command("mend", cmd_mend, "replace photos flagged in qa, in a circle with lines; the rest stay put")
    p.add_argument("ids", nargs="*", metavar="ID", help="default: everything flagged in qa.csv")
    p.add_argument("--pages", type=int, default=300, help="most archive pages to search for new photos")

    p = command("replace", cmd_replace, "find a replacement for photos and swap it in")
    p.add_argument("ids", nargs="+", metavar="ID")
    p.add_argument("--dry-run", action="store_true", help="list the options, change nothing")
    p.add_argument("--use", metavar="NEW_ID", help="swap in this photo instead of searching")
    search_options(p)

    command("score", cmd_score, "rank the photos by how interesting they are")

    p = command("refine", cmd_refine, "swap the least interesting photos for better ones")
    p.add_argument("count", type=int, help="how many of the least interesting to try to improve")
    p.add_argument("--margin", type=float, default=0.15, help="how much better a photo must score (0-1)")
    p.add_argument("--dry-run", action="store_true", help="list the swaps, change nothing")
    search_options(p)

    p = command("build", cmd_build, "crop, sort and arrange the circle. Anything not given "
                "stays as it was in the last build")
    p.add_argument("--tile", type=int, help="row height in pixels (first build: 600)")
    p.add_argument("--gap", type=int, help="white gap between photos, in pixels")
    p.add_argument("--inset", type=float, help="extra trim on each side of a photo")
    p.add_argument("--order", choices=["shuffle", "apart", "rows"],
                   help="mix photos within each row, the same with look-alikes kept apart, "
                   "or sort strictly")
    p.add_argument("--edge", choices=["smooth", "even", "stepped"],
                   help="true circle, the same without stretching the end rows, "
                   "or keep every photo whole")
    p.add_argument("--seed", type=int, help="change for a different shuffle")
    p.add_argument("--dpi", type=int, help="print resolution (first build: 150)")
    p.add_argument("--recrop", action="store_true", help="redo crops that already exist")

    p = command("scans", cmd_scans, "list the full scans USGS has of the circle's photos "
                "(needs a USGS token in .env)")
    p.add_argument("--download", action="store_true", help="download them to data/scans")
    p.add_argument("--product", default="", metavar="NAME", help="which kind, by part of its name")
    p.add_argument("--limit", type=int, help="download at most this many")

    p = command("lines", cmd_lines, "experiment: join photos so a coast or ridge runs across them")
    p.add_argument("--photos", type=int, default=60, help="how many photos to work with")
    p.add_argument("--rows", type=int, default=3)
    p.add_argument("--length", type=int, default=10, help="photos in each row")

    p = command("vertical", cmd_vertical, "run lines down the circle, light to dark, on their own")
    p.add_argument("--count", type=int, default=4, help="how many lines")
    p.add_argument("--down", type=float, default=1.0, metavar="WEIGHT",
                   help="how much seams between rows count, next to side by side (0 ignores them)")

    p = command("mask", cmd_mask, "draw a mask over out/circle.png")
    p.add_argument("settings", help="settings from the studio: a JSON file, the JSON itself, or - for stdin")
    p.add_argument("-o", "--output", help="default: out/masked.png")

    p = command("studio", cmd_studio, "open the mask studio on this computer")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-serve", action="store_true", help="only refresh the studio's images")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        a.run(Project(a.root), a)
    except (OSError, ValueError) as e:
        sys.exit(f"antarctica: {e}")


if __name__ == "__main__":
    main()
