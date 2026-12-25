# CLAUDE.md

Guidance for Claude Code when working in this repository. See `README.md` for what
the project is and how each command is used.

## Commands

```bash
uv sync
uv run pytest
uv run antarctica build
```

## How it fits together

`cli.py` holds the commands. The pipeline runs `earthexplorer.py` (search and
previews) -> `crop.py` -> `checks.py` -> `circle.py` -> `mask.py`, with `build.py`
tying crop and circle together. `interest.py` scores photos; `select.py` (new
photos) and `replace.py` (swaps, `refine`) both use it. `replace.py` finds and swaps frames; `picker.py`
serves it to `web/picker.html`. `qa.py` serves the final check (`web/qa.html`), cut from the finished print, and `replace_all` in `replace.py` (plain circle) or `mend.py` (circle with lines) replaces what was flagged there, in place. `project.py` owns paths and the frame lists, and
`pool.py` the frames already measured. `make.py` runs all of it: search, choose, build, verify,
the look at every photo (`review`), then lines, and `progress.py` shows how far it is; `gather.py` searches and chooses for it and for `sample`.
`lines.py` finds a coast or ridge in a
photo; `vertical.py` runs lines down through the gradient, as the last step of `make`. `runs.py`
joins photos along lines in rows, an experiment.
`scans.py` lists and downloads full scans
through the M2M API, and, with a token, does the random
searching for `make` and `sample`. Tests never touch the network.

## Things to know

- `frames.csv` is the source of truth. `data/` and `out/` are rebuilt from it and
  are not in git. `circle.json` keeps the slot order: a swap must replace an ID in
  place there, so no other photo moves.
- EarthExplorer's search is undocumented and refuses bursts. Make one request at a
  time and call `ee.rest()` after each. The test markup is copied from a live page;
  browsers lowercase its attribute names, so check raw HTML, not the DOM.
- The M2M token lives in `.env`. Run `antarctica scans`, which reads it, but never open
  or print `.env`, or put the token in a command or another file. The API docs need a login; the field names in `scans.py`
  come from public clients.
- `mask.py` is a port of `steps()` and `shape()` in `web/index.html`. Change both
  together, including the defaults and the white margin (`MARGIN` in `circle.py`).
- `web/picker.html` also works as a plain page beside `state.json` and `circle.jpg`,
  where it can only mark photos and copy the list.
- Entity IDs become file names, so they must match `ENTITY_ID` in `project.py`.
- The final check in `make` is the user's: it waits for them, before the lines are drawn. Claude must
  not give verdicts for them. Everything else must run without anyone looking at photos or judging
  results, and `--no-qa` must too. If a step needs judgment, turn it into a check in `checks.py` or `make.verify`.
- After that check, lines use only photos in the circle, so nothing unseen gets in.
- Replacements: at most `CLOSE` (10) brightness levels off. Never settle for a worse match:
  `gather.stock` searches the archive for new photos. Any step may do that.
- `VX` IDs are slates, maps and logbooks (all 49 in `rejected.csv`). `is_photo` drops them,
  along with a few real photos. A few slates lack the `VX`; `gather.spoiled` catches some by
  dropping rolls whose film edge shows.
- Vignetting: `is_vignetted` in `checks.py` drops photos that are mostly lens shading; nothing
  corrects it. `make` applies this to photos already in a circle, `build` doesn't, so the first
  print keeps its 11.
- Plain photos: `is_plain` in `pool.py` is an absolute minimum, unlike the interest score. It is
  not a `problem`, because `make` falls back on plain photos when nothing else is left. Features
  come before tone (`spill`): the user chose a shorter light part over blank snow. `replace.py` never offers plain ones.
- Blurry photos: `BLURRY` in `pool.py` is a minimum for `detail` in `checks.py`, treated like plain.
- `goals` keeps the tones of the circle last built (`circle.json`). Without that, gaps at
  the bright end fill up with greyer photos, which are easier to find.
- Look-alikes: `PER_ROLL` in `select.py` limits a roll, `apart.py` orders photos within a row.
- The first print uses `edge: smooth` and `order: shuffle`. Leave those as they are, or its
  photos move.
- An interest score is relative: it ranks a photo against circle photos of similar
  brightness, so it shifts as the circle changes. `pool.csv` stores the raw measures.
- Brightness is the plain 0-255 mean of the cropped photo, with no contrast fixes.
