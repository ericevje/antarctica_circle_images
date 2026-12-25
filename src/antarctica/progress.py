"""Shows how a long run is getting on: a bar in the terminal and a page, out/progress.html.

The page is one file with nothing to run. It reloads itself while the work goes on.
"""

import base64
import html
import io
import time
from collections import Counter, deque

from PIL import Image

STEPS = ["Check photos", "Search", "Choose", "Build", "Verify", "Final check"]
LATEST = 12  # photos shown on the page

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width">
<title>{title}</title>
<style>
:root {{ color-scheme: light dark; --bar: light-dark(#26323b, #dfe6ea); --rest: light-dark(#dde2e5, #343c42);
  --soft: light-dark(#5c6870, #9aa5ac) }}
body {{ font: 15px/1.5 system-ui, sans-serif; max-width: 760px; margin: 32px auto; padding: 0 20px }}
h1 {{ font-size: 22px; margin: 0 }} h2 {{ font-size: 15px; margin: 28px 0 8px }}
p {{ margin: 4px 0 }} .soft {{ color: var(--soft) }}
ol {{ display: flex; flex-wrap: wrap; gap: 6px 20px; list-style: none; padding: 0; margin: 20px 0 }}
li {{ color: var(--soft) }} li.now {{ color: inherit; font-weight: 600 }}
.bar {{ height: 14px; background: var(--rest); border-radius: 3px; overflow: hidden }}
.bar i {{ display: block; height: 100%; background: var(--bar) }}
.tones {{ display: grid; grid-template-columns: 150px 1fr 80px; gap: 6px 12px; align-items: center }}
.tones .bar {{ height: 9px }} .tones span:nth-child(3n) {{ text-align: right }}
.swatch {{ display: inline-block; width: 12px; height: 12px; margin-right: 8px; border: 1px solid var(--soft); vertical-align: -1px }}
.preview {{ width: 100%; display: block; margin-top: 20px; background: #fff }}
.photos {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(105px, 1fr)); gap: 10px; font-size: 12px }}
.photos img {{ width: 100%; display: block }} .out img {{ opacity: .35 }}
</style>
<h1>{title}</h1><p class="soft">{when}</p>
<ol>{steps}</ol>
<div class="bar"><i style="width:{percent:.1f}%"></i></div>
<p><b>{done} of {total}</b> {what}</p><p class="soft">{note}</p>
{body}
<script>
const wrote = {wrote}, age = document.getElementById("age");
if (age) setInterval(() => {{
  const s = Math.round(Date.now() / 1000 - wrote);
  age.textContent = s > 300 ? "Nothing new for " + Math.round(s / 60) + " min. It may have stopped." : "Updated " + s + " s ago.";
}}, 1000);
</script></html>"""


def bar(done, total, width=30):
    n = round(width * min(1, done / total)) if total else width
    return "[" + "#" * n + "-" * (width - n) + f"] {done}/{total}"


def span(seconds):
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


class Progress:
    def __init__(self, path=None, title="", say=lambda text: None, steps=STEPS):
        self.steps = steps
        self.path, self.title, self.say = path, title, say
        self.started = time.time()
        self.step, self.done, self.total, self.what, self.note = 0, 0, 1, "", ""
        self.tones, self.results, self.ended = [], [], ""
        self.preview = ""
        self.counts, self.latest = Counter(), deque(maxlen=LATEST)

    def show(self, step, done, total, what, note="", tones=None):
        """Say where things are. `tones`: [(from, to, filled, wanted)]."""
        self.step, self.done, self.total = self.steps.index(step), done, max(total, 1)
        self.what, self.note = what, note
        self.tones = self.tones if tones is None else tones
        self.say(f"{step}: {bar(done, total)} {what}, {span(time.time() - self.started)} so far")
        self.write()

    def photo(self, entity_id, brightness, verdict, picture=None):
        """One more photo was measured. `verdict` is "" if it can be used."""
        self.counts[verdict or "can be used"] += 1
        small = ""
        if self.path and picture is not None and picture.exists():
            out = io.BytesIO()
            with Image.open(picture) as im:
                im.convert("L").resize((120, 120), Image.BOX).save(out, "JPEG", quality=70)
            small = base64.b64encode(out.getvalue()).decode()
        self.latest.appendleft((entity_id, brightness, verdict, small))
        self.write()

    def hint(self, note):
        """Change the small print, without a new line in the terminal."""
        self.note = note
        self.write()

    def picture(self, im):
        """Show a picture of the work so far."""
        if self.path:
            out = io.BytesIO()
            im.save(out, "JPEG", quality=80)
            self.preview = base64.b64encode(out.getvalue()).decode()
            self.write()

    def end(self, message, results=()):
        self.ended, self.results = message, list(results)
        self.write()

    def write(self):
        if not self.path:
            return
        safe, body = html.escape, ""
        if self.preview:
            body += f"<img class='preview' alt='The circle so far' src='data:image/jpeg;base64,{self.preview}'>"
        if self.results:
            body += "<h2>Final checks</h2>" + "".join(
                f"<p>{'✓' if ok else '✗ FAILED'} {safe(what)}: {safe(detail)}</p>" for what, ok, detail in self.results)
        if self.tones:
            body += "<h2>Gaps by tone, light to dark</h2><div class='tones'>" + "".join(
                f"<span><i class='swatch' style='background:rgb({(a + b) // 2},{(a + b) // 2},{(a + b) // 2})'></i>"
                f"{a}–{b}</span><div class='bar'><i style='width:{100 * have / want:.0f}%'></i></div>"
                f"<span>{have} of {want}</span>" for a, b, have, want in reversed(self.tones) if want) + "</div>"
        if self.counts:
            n = sum(self.counts.values())
            body += f"<h2>{n} new photos looked at</h2><p>" + " · ".join(
                f"{v} {safe(k)}" for k, v in self.counts.most_common()) + "</p>"
            body += "<h2>Latest</h2><div class='photos'>" + "".join(
                f"<div class='{'out' if why else ''}'><img alt='' src='data:image/jpeg;base64,{small}'>"
                f"{safe(why or 'can be used')}<br><span class='soft'>brightness {level:.0f}</span></div>"
                for _, level, why, small in self.latest if small) + "</div>"
        ran = span(time.time() - self.started)
        page = PAGE.format(
            refresh="" if self.ended else '<meta http-equiv="refresh" content="5">',
            title=safe(self.title), wrote=int(time.time()),
            when=f"{safe(self.ended)} It took {ran}." if self.ended
            else f'Running for {ran}. <span id="age"></span>',
            steps="".join(f"<li class='{'now' if k == self.step and not self.ended else ''}'>"
                          f"{'✓ ' if k < self.step or self.ended.startswith('Done') else ''}{s}</li>" for k, s in enumerate(self.steps)),
            percent=100 * min(1, self.done / self.total), done=self.done, total=self.total,
            what=safe(self.what), note=safe(self.note), body=body)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_suffix(".part")
        part.write_text(page, encoding="utf-8")
        part.replace(self.path)
