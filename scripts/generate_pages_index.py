#!/usr/bin/env python3
"""Generate index.html for GitHub Pages from Marimo notebook exports.

Usage: python3 scripts/generate_pages_index.py > _site/index.html
Reads notebooks/__marimo__/*.html and matching notebooks/*.py sources.
"""

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
MARIMO_DIR = REPO_ROOT / "notebooks" / "__marimo__"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

CDN = "https://cdn.jsdelivr.net/npm/@marimo-team/frontend@0.23.3/dist"

HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#181c1a">
  <title>ccp-ml · notebooks</title>
  <link rel="icon" href="{cdn}/favicon.ico">
  <style>
    @font-face {{
      font-family: 'Lora';
      src: url('{cdn}/assets/Lora-VariableFont_wght-CZceb_kH.woff2') format('woff2');
    }}
    @font-face {{
      font-family: 'PT Sans';
      font-weight: 400;
      src: url('{cdn}/assets/PTSans-Regular-Bam3NpBI.woff2') format('woff2');
    }}
    @font-face {{
      font-family: 'PT Sans';
      font-weight: 700;
      src: url('{cdn}/assets/PTSans-Bold-C_DwAp7Z.woff2') format('woff2');
    }}

    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

    body {{
      background: #181c1a;
      color: #eceeed;
      font-family: 'PT Sans', sans-serif;
      min-height: 100vh;
    }}

    header {{
      border-bottom: 1px solid #3b403e;
      padding: 14px 32px;
      display: flex;
      align-items: center;
      gap: 10px;
    }}

    .logo {{
      font-family: 'Lora', serif;
      font-size: 1.2rem;
      color: #eceeed;
      text-decoration: none;
    }}
    .logo:hover {{ color: #ffc53d; }}

    .sep {{ color: #3b403e; font-size: 1.1rem; }}

    .repo {{ color: #aab2af; font-size: 0.95rem; }}

    main {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 40px 32px;
    }}

    h1 {{
      font-family: 'Lora', serif;
      font-size: 1.35rem;
      color: #eceeed;
      margin-bottom: 24px;
      font-weight: 500;
    }}

    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
      gap: 16px;
    }}

    .card {{
      background: #252927;
      border: 1px solid #3b403e;
      border-radius: 8px;
      overflow: hidden;
      text-decoration: none;
      display: flex;
      flex-direction: column;
      transition: border-color 0.15s ease;
    }}
    .card:hover {{ border-color: #ffc53d55; }}

    .thumb {{
      width: 100%;
      aspect-ratio: 16/9;
      object-fit: cover;
      display: block;
      background: #020303;
    }}

    .no-thumb {{
      width: 100%;
      aspect-ratio: 16/9;
      background: #020303;
      display: flex;
      align-items: center;
      justify-content: center;
      color: #3b403e;
      font-size: 2rem;
    }}

    .body {{
      padding: 16px;
      flex: 1;
      display: flex;
      flex-direction: column;
    }}

    .title {{
      font-family: 'Lora', serif;
      font-size: 1rem;
      color: #eceeed;
      margin-bottom: 8px;
    }}

    .desc {{
      font-size: 0.85rem;
      color: #aab2af;
      line-height: 1.55;
      flex: 1;
    }}

    .open {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      margin-top: 14px;
      padding: 5px 12px;
      border: 1px solid #3b403e;
      border-radius: 4px;
      color: #aab2af;
      font-size: 0.82rem;
      align-self: flex-start;
      transition: border-color 0.15s, color 0.15s;
    }}
    .card:hover .open {{
      border-color: #ffc53d;
      color: #ffc53d;
    }}
  </style>
</head>
<body>
  <header>
    <a class="logo" href="https://marimo.io">marimo</a>
    <span class="sep">/</span>
    <span class="repo">ccp-ml</span>
  </header>
  <main>
    <h1>Notebooks</h1>
    <div class="grid">
{cards}
    </div>
  </main>
</body>
</html>
"""

CARD_WITH_THUMB = """\
      <a class="card" href="{html}">
        <img class="thumb" src="{thumb}" alt="{title}" loading="lazy">
        <div class="body">
          <div class="title">{title}</div>
          <div class="desc">{desc}</div>
          <span class="open">View notebook →</span>
        </div>
      </a>"""

CARD_NO_THUMB = """\
      <a class="card" href="{html}">
        <div class="no-thumb">◈</div>
        <div class="body">
          <div class="title">{title}</div>
          <div class="desc">{desc}</div>
          <span class="open">View notebook →</span>
        </div>
      </a>"""


def parse_opengraph(py_file: Path) -> dict:
    text = py_file.read_text()
    m = re.search(r"# \[tool\.marimo\.opengraph\](.*?)# ///", text, re.DOTALL)
    if not m:
        return {}
    block = m.group(1)
    title_m = re.search(r'# title = "([^"]+)"', block)
    desc_m = re.search(r'# description = "([^"]+)"', block)
    return {
        "title": title_m.group(1) if title_m else "",
        "description": desc_m.group(1) if desc_m else "",
    }


def escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")


def main() -> None:
    html_files = sorted(MARIMO_DIR.glob("*.html"))
    cards = []
    for html_file in html_files:
        stem = html_file.stem
        py_file = NOTEBOOKS_DIR / f"{stem}.py"
        meta = parse_opengraph(py_file) if py_file.exists() else {}

        title = escape(meta.get("title") or stem.replace("_", " ").title())
        desc = escape(meta.get("description", ""))
        thumb_path = MARIMO_DIR / "assets" / stem / "opengraph.png"

        if thumb_path.exists():
            cards.append(
                CARD_WITH_THUMB.format(
                    html=html_file.name,
                    thumb=f"assets/{stem}/opengraph.png",
                    title=title,
                    desc=desc,
                )
            )
        else:
            cards.append(
                CARD_NO_THUMB.format(
                    html=html_file.name,
                    title=title,
                    desc=desc,
                )
            )

    print(HTML_TEMPLATE.format(cdn=CDN, cards="\n".join(cards)), end="")


if __name__ == "__main__":
    main()
