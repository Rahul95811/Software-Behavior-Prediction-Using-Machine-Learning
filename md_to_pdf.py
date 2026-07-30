"""
Convert Project_Report.md into a print-ready HTML, then PDF via Chrome/Edge.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import markdown

BASE = pathlib.Path(__file__).resolve().parent
MD_PATH = BASE / "Project_Report.md"
HTML_PATH = BASE / "Project_Report.html"
PDF_PATH = BASE / "Project_Report.pdf"


CSS = """
@page {
  size: A4;
  margin: 18mm 16mm 18mm 16mm;
}
:root {
  --text: #0f172a;
  --muted: #475569;
  --blue: #1d4ed8;
  --border: #e2e8f0;
}
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "Calibri", Arial, sans-serif;
  color: var(--text);
  line-height: 1.55;
  font-size: 11pt;
  max-width: 900px;
  margin: 0 auto;
  padding: 12px 8px 40px;
}
h1, h2, h3, h4 {
  font-family: "Segoe UI Semibold", "Calibri", Arial, sans-serif;
  color: #0f172a;
  page-break-after: avoid;
}
h1 {
  font-size: 22pt;
  border-bottom: 3px solid var(--blue);
  padding-bottom: 8px;
  margin-top: 0;
}
h2 {
  font-size: 15pt;
  margin-top: 1.6em;
  color: #1e3a8a;
  border-bottom: 1px solid var(--border);
  padding-bottom: 4px;
}
h3 { font-size: 12.5pt; margin-top: 1.2em; color: #1e40af; }
h4 { font-size: 11.5pt; margin-top: 1em; }
p, li { orphans: 3; widows: 3; }
p { margin: 0.55em 0; }
ul, ol { margin: 0.4em 0 0.8em 1.2em; }
blockquote {
  margin: 1em 0;
  padding: 0.6em 1em;
  background: #f8fafc;
  border-left: 4px solid var(--blue);
  color: var(--muted);
}
code, pre {
  font-family: Consolas, "Courier New", monospace;
  font-size: 9.5pt;
}
code {
  background: #f1f5f9;
  padding: 0.1em 0.35em;
  border-radius: 4px;
}
pre {
  background: #0f172a;
  color: #e2e8f0;
  padding: 12px 14px;
  border-radius: 8px;
  overflow-x: auto;
  page-break-inside: avoid;
}
pre code { background: transparent; color: inherit; padding: 0; }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 0.9em 0 1.1em;
  font-size: 10pt;
  page-break-inside: avoid;
}
th, td {
  border: 1px solid #cbd5e1;
  padding: 7px 9px;
  text-align: left;
  vertical-align: top;
}
th {
  background: #1d4ed8;
  color: white;
}
tr:nth-child(even) td { background: #f8fafc; }
img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 10px auto 6px;
  border: 1px solid var(--border);
  border-radius: 6px;
  page-break-inside: avoid;
}
hr {
  border: none;
  border-top: 1px solid var(--border);
  margin: 1.6em 0;
}
strong { color: #0f172a; }
a { color: #1d4ed8; text-decoration: none; }
.cover-meta {
  color: var(--muted);
  font-size: 11pt;
  margin-bottom: 1.5em;
}
.figure-note {
  text-align: center;
  color: var(--muted);
  font-size: 9.5pt;
  margin-top: 0;
  margin-bottom: 1.2em;
}
"""


def md_to_html(md_text: str) -> str:
    return markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists", "toc"],
    )


def absolutize_images(html: str, base: pathlib.Path) -> str:
    """Rewrite relative image src to absolute file URIs for Chrome printing."""
    import re

    def repl(match: re.Match) -> str:
        src = match.group(1)
        if src.startswith(("http://", "https://", "file:", "data:")):
            return match.group(0)
        path = (base / src).resolve()
        uri = path.as_uri()
        return f'src="{uri}"'

    return re.sub(r'src="([^"]+)"', repl, html)


def find_browser() -> str | None:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def main() -> int:
    if not MD_PATH.exists():
        print(f"Missing {MD_PATH}")
        return 1

    md_text = MD_PATH.read_text(encoding="utf-8")
    body = md_to_html(md_text)
    body = absolutize_images(body, BASE)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Software Behavior Prediction — Project Report</title>
  <style>{CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""
    HTML_PATH.write_text(html, encoding="utf-8")
    print(f"[OK] Wrote {HTML_PATH}")

    browser = find_browser()
    if not browser:
        print("No Chrome/Edge found. Open Project_Report.html and print to PDF manually.")
        return 2

    # Chrome needs absolute file URI
    html_uri = HTML_PATH.resolve().as_uri()
    if PDF_PATH.exists():
        PDF_PATH.unlink()

    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        html_uri,
    ]
    print("Generating PDF via browser...")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 and not PDF_PATH.exists():
        print(proc.stdout)
        print(proc.stderr)
        print("Chrome print failed.")
        return 3

    if not PDF_PATH.exists():
        print("PDF was not created.")
        return 4

    size_kb = PDF_PATH.stat().st_size / 1024
    print(f"[OK] Wrote {PDF_PATH} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
