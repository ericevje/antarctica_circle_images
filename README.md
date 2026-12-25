# antarctica

Turns USGS aerial photos of Antarctica into a large circular print: snowfields at
the top, black ocean at the bottom, on white.

![The circle made from the 100 frames in frames.csv](docs/preview.jpg)

## Quick start

Needs [uv](https://docs.astral.sh/uv).

```bash
uv sync
uv run antarctica fetch      # download the photos in frames.csv
uv run antarctica build      # crop, sort, arrange -> out/circle.png
uv run antarctica studio     # try masks at http://localhost:8000
```

## A new print, start to finish

```bash
uv run antarctica --root prints/600dpi make 36 --dpi 600
```

This works out how many photos a 36 in circle needs at 600 dpi (1,257), searches the
archive until it can fill every tone from black to white, picks the most interesting of
each, builds the circle and checks it. It then opens a page for you to look at every photo
(see Final check) and waits. Flagged photos are replaced where they are, and you look at just the new ones.
Once every photo is good, it runs lines down the circle (see Lines down the circle), using only photos you
have seen: `out/vertical.png`. The circle without lines stays in `out/circle.png`.

A replacement is never more than 10 brightness levels from the photo it replaces. If no photo found before
is that close, `make` searches the archive until one is. If it reaches `--pages` searches first, it stops
before the lines and says which photos are left; running it again searches further.

`--no-qa` skips the look, so that nobody is needed. Lines may then use photos from outside the
circle too. `--lines 8` sets how many lines (0 for none).

It ends with a list of checks (size, resolution, repeats, slates, placement, sharpness,
gradient, margin, neighbors, vignetting, features) and an error if any fail. It also looks again at photos already in the circle, and
replaces any that no longer pass. A large print takes a few hours, because
USGS only allows one request at a time. Open `out/progress.html` in the print's folder to
follow it; the page updates itself. With a USGS token in `.env` (see Full scans),
searches are several times faster. Stop it whenever you like: running the same
command again carries on. `--root` keeps each print in its own folder.

## Commands

| Command | What it does |
|---|---|
| `make 36` | Does everything for a circle 36 in wide: finds photos, builds, checks, waits for your look, draws lines |
| `fetch` | Downloads any photo in `frames.csv` that isn't here yet |
| `build` | Crops, sorts by brightness and arranges the circle |
| `score` | Ranks the photos by how interesting they are: `out/interest.png` and `.csv` |
| `refine 30` | Finds better photos for the 30 least interesting and swaps them in |
| `pick` | Opens a page for choosing photos to replace, by clicking on the circle |
| `replace ID ...` | Finds replacements from the command line and swaps in the best match |
| `sample 50` | Finds 50 new photos in the archive, filling the tones the set is short of |
| `sheet` | Makes `out/sheet.png`, a contact sheet for spotting bad frames |
| `reject ID ...` | Takes frames out for good, without replacing them |
| `scans` | Lists the full-resolution scans USGS has, and downloads them with `--download` |
| `studio` | Opens the mask page with sliders |
| `mask FILE` | Draws a mask on the circle at full size |

Add `--help` to any command for its options.

`build` remembers its settings in `circle.json`, so `antarctica build` on its own
repeats the last one. The circle in `frames.csv` is 3 ft across at 300 dpi:
`--tile 540 --dpi 300`.

### Replacing photos

```bash
uv run antarctica pick       # http://localhost:8001
```

1. Click the photos you don't want. Zoom in with + if they are small.
2. **Find replacements** offers up to four for each, best match first.
3. Choose one for each, or keep the original, then **Swap**. The print file is
   rebuilt and every other photo stays where it was. **Undo last swap** reverses it.

The same thing without the page:

```bash
uv run antarctica replace ARCA192332V0289 --dry-run    # list options, change nothing
uv run antarctica replace ARCA192332V0289              # swap in the best one
uv run antarctica replace NEW_ID --use OLD_ID          # put one back
```

A replacement has to be within 10 brightness levels of the old photo
(`--tolerance`), so the gradient holds. Closer brightness, a higher interest score and a film
roll the circle doesn't use yet all count in its favor. The search tries frames it
has measured before (`pool.csv`), then random pages of the archive, which take about
30 seconds each. Very dark photos are rare and may need `--pages 20`.

### Final check

```bash
uv run antarctica --root prints/600dpi-lines qa       # http://localhost:8002
```

`make` opens this page before it draws the lines. It can also be opened on its own, for any print.

Steps through every photo of a finished print, at the size it prints and at twice that. The
photos are cut from the print file itself. **Show neighbors** adds the photos around it, and
clicking one goes there. Mark each as good or flag it with a note; verdicts are saved in
`qa.csv`, so you can stop and carry on. If part of the print changes, its photos need checking again.

Keys: G good, F flag, N neighbors, left and right to step, up and down to change rows. On a
Mac the sizes are right on the main screen; for another one, use **Screen size** and a bank card.
It opens `out/vertical.png` if there is one, or else `out/circle.png` (`--picture` chooses).

```bash
uv run antarctica --root prints/600dpi-lines mend
```

Replaces photos flagged after the lines were drawn. Nothing else moves, and `qa` then opens on just
the new ones. New photos are fetched if none found before is within 10 brightness levels. A line may break where
no photo carries it on; `vertical-guide.png` is redrawn to show it.

### Adding photos

```bash
uv run antarctica sample 50 --pages 30
uv run antarctica build
uv run antarctica pick                    # look for anything that doesn't belong
```

Adding or rejecting photos rearranges the circle; replacing them does not.

The archive includes handwritten film slates, logbook pages and maps. Their IDs have an
`X` after the `V`, as in `ARCA035232VX002`, so frames numbered that way are never used.
Unexposed frames, and ones showing the film border or the printing along it, are found
from the picture. If two frames on a roll show their edge, the whole roll is left out.
Photos where shading from the lens (dark corners, or rings like a bullseye) is the main
thing to see are left out too. Shaded photos with plenty of scenery stay, as do nearly black ones, where
it doesn't show.

Blurry photos are left out too.

Photos with almost nothing in them are left out as well, and never offered as replacements, except nearly black ones: open
water looks right at the bottom. Bright photos with something in them are rare, so with a
USGS token `make` looks for more on the film rolls where it has already found some. If a tone
still can't be filled, features come before tone: the nearest tones with good photos to
spare get more, so the light part of the circle gets shorter. Plain photos are used only
when nothing else is left, and the final checks say how many. Otherwise replacements keep to
the tones the circle had. `--pages 0` skips the search and uses what was found before.

Neighbors on a film roll look alike, so no more than 6 photos come from one roll and only
3 from each page of the archive. `make` also keeps photos from the same roll, and others
that look alike, away from each other; `build --order apart` does the same.

### Lines

```bash
uv run antarctica --root prints/lines-test lines
```

Takes the 60 photos in that folder with the clearest coast or ridge, then turns, zooms
(up to 1.25x) and shifts them so one line runs from photo to photo. It draws three rows of
10 to `out/lines.png`, measures every join in `out/lines.csv`, and compares the longest
line with 1,000 random arrangements. It doesn't change a circle yet.

```bash
uv run antarctica --root prints/vertical-test vertical --count 4
```

#### Lines down the circle

`make` does this last. The command draws them on their own. They run from bright rows to dark. Every photo on a line stays
within 10 levels of its row, so the gradient holds. Each line keeps to its own lane, to spread them out. It starts from the `circle.json` and
photos in that folder, and on its own may also use anything in its `data/candidates`. An earlier picture with
lines is moved to `out/lines-1`, not overwritten. The result is
`out/vertical.png`; `out/vertical-guide.png` shows where the lines go.
`out/progress.html` shows the circle while it runs, with each line drawn on as it is found.

The other photos of each row are ordered and turned by quarters so that edges that meet, on
all four sides, have similar tones. This softens the seams without changing any photo.
`--down` sets how much the seams between rows count: higher softens those more and the
side seams less.

### Masks

Set up a mask in the studio, press **Copy settings**, then:

```bash
pbpaste | uv run antarctica mask -        # -> out/masked.png
```

### Look of the circle

- `--order rows` sorts strictly left to right; the default mixes frames in each row.
- `--edge stepped` keeps every photo whole; the default trims a true circle. `--edge even`
  is also round, but puts more photos in the top and bottom rows so none is stretched;
  `make` uses it. Switching to it rearranges the circle.
- `--gap 12` adds white lines between photos, and `--seed 3` reshuffles them.

These stick until you change them back.

## Choosing interesting photos

Every photo gets a score from 0 to 1, with no hand-picking (`src/antarctica/interest.py`):

1. Lens shading is removed, and dark and light photos are evened out.
2. **Outlines** (40%): the strength of edges once fine grain is blurred away.
3. **Shapes** (30%): the contrast between large light and dark areas.
4. **Variety** (30%): whether the detail gathers somewhere or is even all over.
5. Each is ranked among the 60 photos nearest in brightness, so dark photos aren't
   penalized and the gradient keeps its supply of them.

`sample` takes the best-scoring photos for each tone, `replace` and `pick` offer them
first, and `refine` uses the score to improve a finished circle:

```bash
uv run antarctica score                    # look at out/interest.png
uv run antarctica refine 30 --dry-run      # see what would change
uv run antarctica refine 30
```

`refine` only swaps when the new photo scores at least 0.15 higher (`--margin`) and is
close in brightness. Run it again to go further. The score measures how much is going
on, not taste: a lone iceberg in black water scores low, so check the dry run if you
want to keep quiet photos.

To make a whole circle this way, start with no photos and search widely:

```bash
uv run antarctica sample 315 --pages 100 --per-page 12
uv run antarctica build --tile 540 --dpi 300
uv run antarctica refine 50
```

## Print size

The photos are USGS's 800 px previews, which need no login. Once cropped, each is
about 540 px wide, so `--tile 540` prints them at their own resolution. To print
bigger or sharper, either use more photos or replace files in `data/originals` with
high-resolution scans (free USGS account, 1,000 dpi where available), named by
entity ID. The crop was tuned on previews, so check `sheet` after adding full scans.

### Full scans

`antarctica scans` lists the full scans USGS has of the circle's photos, using its
[M2M API](https://m2m.cr.usgs.gov). Your USGS account needs M2M access and an
application token. Copy `.env.example` to `.env` and fill in both lines; git ignores it.

```bash
uv run antarctica scans                                          # list, with sizes
uv run antarctica scans --download --product high --limit 3      # try a few first
```

`--product` takes part of a name from the list. Scans go to `data/scans`, which
`build` doesn't use, so downloading them never changes the circle.

## Layout

```
frames.csv       photos in the artwork: USGS ID, date, location, address
circle.json      how the circle was last built, and which photo goes where
rejected.csv     photos that were turned down, never offered again
pool.csv         other photos already measured, tried first when replacing
src/antarctica/  the pipeline
web/             the picker and the mask studio
tests/
data/  out/      photos and results (not in git)
```

## Credit

Photos: U.S. Geological Survey, EROS Archive, Antarctic Single Frame Records
([doi:10.5066/F7MW2FDP](https://doi.org/10.5066/F7MW2FDP)).
