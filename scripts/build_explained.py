"""Builds the Explanation page of the website from docs/explained.md.

    python scripts/build_explained.py ../abrarhayatnadim.github.io/research/credit-card-fraud

Every ```python block is run first, and its real result is printed on the page.
"""
import html
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/AbrarHayatNadim/credit-card-fraud-detection"
LABEL = {"Read": "How to read it", "Concept": "Concept behind it", "Example": "Simple example", "Result": "How it performed", "Made by": "How it was made"}


def inline(s):
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", html.escape(s, quote=False))
    return s


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def run(code):
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    if r.returncode:
        sys.exit(f"example failed:\n{code}\n{r.stderr}")
    return r.stdout.rstrip()


def picture(src, caption):
    f = ROOT / "figures" / src
    if f.suffix == ".svg":
        w, h = [round(float(x)) for x in re.search(r'viewBox="[\d.]+ [\d.]+ ([\d.]+) ([\d.]+)"', f.read_text(encoding="utf-8")).groups()]
    else:
        w, h = Image.open(f).size
    return (f'<figure class="pic"><a href="../img/{src}" aria-label="Open the picture full size" class="big"><img src="../img/{src}" width="{w}" height="{h}" style="width:min(100%,{round(min(w, 860, 520 * w / h))}px)" loading="lazy" alt="{html.escape(caption)}"></a>'
            f'<figcaption>{inline(caption)} <span class="zoom">Tap to enlarge.</span></figcaption></figure>')


def table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows if not re.match(r"^\|[-| ]+\|$", r)]
    head = "".join(f"<th>{inline(c)}</th>" for c in cells[0])
    body = "".join("<tr>" + "".join(f'<td data-h="{html.escape(h)}">{inline(c)}</td>' for h, c in zip(cells[0], r)) + "</tr>" for r in cells[1:])
    small = " keep" if max(len(c) for r in cells[1:] for c in r) <= 26 else ""  # short cells stay a table on phones
    return f'<table class="ex{small}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def item(title, body, ids):
    en, bn = title.split(" · ")
    out, asks, bangla, rows = [], [], "", []
    lines, i = body.strip().split("\n") + [""], 0
    has_image = lines[0].startswith("![")
    say = -1
    while i < len(lines):
        l = lines[i]
        if l.startswith("|"):
            rows.append(l); i += 1; continue
        if rows:
            out.append(table(rows)); rows = []
        if l.startswith("```python"):
            j = lines.index("```", i); code = "\n".join(lines[i + 1:j])
            out.append(f'<pre>{html.escape(code)}</pre><div class="lbl">It prints</div><pre class="out">{html.escape(run(code))}</pre>'); i = j + 1; continue
        if m := re.match(r"!\[(.+?) \| (.+)\]$", l):
            out.append(picture(*m.groups()))
        elif m := re.match(r"\*\*(.+?):\*\* (.+)$", l):
            k, v = m.groups()
            if k == "Say":
                lead = "If they ask “What do you mean by this image?”, say" if has_image and "explained/" not in lines[0] else "Say it like this"
                out.append(f'<div class="say"><h4>{lead}</h4><p>{inline(v)}</p></div>'); say = len(out)
            elif k == "Ask":
                q, a = v.split(" || "); asks.append(f"<details><summary>{inline(q)}</summary><p>{inline(a)}</p></details>")
            elif k == "বাংলা":
                bangla = f'<div class="bn" lang="bn"><h4>বাংলায় সহজ করে</h4><p>{inline(v)}</p></div>'
            else:
                out.append(f'<div class="part{" story" if k == "Example" else ""}"><h4>{LABEL[k]}</h4><p>{inline(v)}</p></div>')
        elif l.strip():
            sys.exit(f"cannot read: {l}")
        i += 1
    out.insert(say if say > 0 else len(out), bangla)
    if asks:
        out.append('<div class="asks"><h4>They may also ask</h4>' + "".join(asks) + "</div>")
    ident = slug(en.split(":")[0] if en.startswith("Fig.") else en)
    assert ident not in ids, ident
    ids.append(ident)
    return ident, en, bn, f'<article class="item" id="{ident}"><h3>{html.escape(en)} <span class="t-bn bn" lang="bn">{bn}</span></h3>{"".join(out)}</article>\n'


def main(site):
    text = (ROOT / "docs" / "explained.md").read_text(encoding="utf-8")
    ids, tabs, panels = [], "", ""
    for n, part in enumerate(re.split(r"^# (?=\w+ \| )", re.sub(r"^(```python\n.*?^```)", lambda m: m.group(1).replace("\n# ", "\n#\u200b "), text, flags=re.M | re.S), flags=re.M)[1:]):
        head, _, rest = part.partition("\n"); key, en, bn = head.split(" | ")
        items = [item(*p.partition("\n")[::2], ids) for p in re.split(r"^## ", rest, flags=re.M)[1:]]
        tabs += f'<a href="#{key}" role="tab" id="tab-{key}" aria-controls="{key}" aria-selected="{str(n == 0).lower()}">{en}<span class="bn" lang="bn">{bn}</span></a>'
        toc = "".join(f'<li><a href="#{i}">{html.escape(e)}</a></li>' for i, e, _, _ in items)
        panels += f'<section class="panel" id="{key}" role="tabpanel" aria-labelledby="tab-{key}"><h2>{en} <span class="t-bn bn" lang="bn">{bn}</span></h2><ul class="toc">{toc}</ul>\n{"".join(x[3] for x in items)}</section>\n'
    out = site / "explained"
    out.mkdir(exist_ok=True)
    shutil.copytree(ROOT / "figures" / "explained", site / "img" / "explained", dirs_exist_ok=True)
    page = (ROOT / "scripts" / "explained_template.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(page.replace("{{TABS}}", tabs).replace("{{PANELS}}", panels).replace("{{REPO}}", REPO), encoding="utf-8")
    print("built", len(ids), "explanations")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
